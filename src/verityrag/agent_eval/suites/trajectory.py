"""
Trajectory suite: did the agent keep its own rules on every question any
other suite asked?

It reads the stored transcripts and checks invariants (graders.INVARIANTS):
the step sequence is legal, nothing was generated for a refused question, a
shipped answer cleared the grounding bar, the disclaimer on a partial answer
names the parts that were withheld. It never says which path was right, only
that the rules held. Then it asks 1 sample of questions twice and requires
identical transcripts, which is what a deterministic generator promises.
"""
from __future__ import annotations

from ..graders import INVARIANTS, check_result, signature
from ..harness import VARIANTS, Context, Metric, SuiteResult
from ._util import failure, percentile, timed

NAME = "trajectory"
REPLAY_TRIAL = 90


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        counts = {name: 0 for name in INVARIANTS}
        checked = 0
        generations, single_ms, multi_ms, reformulated = [], [], [], []
        for variant, trial, run in ctx.history():
            if run.result is None or trial >= REPLAY_TRIAL:
                continue
            spec = VARIANTS[variant]
            built = ctx.build(spec.setup)
            pipeline = built.setup.pipeline
            broken = check_result(run.result, index_ids=built.index_ids,
                                  max_hops=spec.hops(built.default_hops),
                                  threshold=pipeline.agent.grounding_abstain_threshold,
                                  generator_name=pipeline.generator.name, evidence_sentences=built.sentences)
            checked += 1
            for name in broken:
                counts[name] += 1
                if len(out.failures) < 40:
                    out.failures.append(failure(NAME, name, run.question, "invariant holds",
                                                f"broken in variant '{variant}'", shape="".join(
                                                    s.action[0] for s in run.result.trace)))
            if variant == "default":
                generations.append(sum(s.action == "generate" for s in run.result.trace))
                reformulated.append(any(s.action == "reformulate" for s in run.result.trace))
                (multi_ms if getattr(run.result, "parts", None) else single_ms).append(run.latency_s * 1000)

        out.metrics.append(Metric.scalar("transcripts_checked", float(checked), note="every answer any suite asked for"))
        out.metrics.append(Metric.count("violations_total", sum(counts.values()), checked))
        out.metrics += [Metric.count(f"violation.{name}", counts[name], checked) for name in INVARIANTS]

        n = ctx.sizes["determinism"]
        sample = ([i["question"] for i in ctx.test_pos[: n // 2 + 1]] + [i["question"] for i in ctx.test_neg[: n // 2]])
        same = 0
        for q in sample:
            first, again = ctx.ask(q), ctx.ask(q, trial=REPLAY_TRIAL)
            same += first.result is not None and again.result is not None and signature(first.result) == signature(again.result)
        out.metrics.append(Metric.rate("replay_identical", same, len(sample),
                                       note="same question twice, same answer and same trace (deterministic generator)"))
        out.metrics += [
            Metric.rate("reformulated_share", sum(reformulated), len(reformulated), better="info",
                        note="queries where the agent rewrote the query at least once"),
            Metric.scalar("generate_steps_per_query", sum(generations) / len(generations) if generations else None,
                          note="each is one LLM call when a paid generator is plugged in"),
            Metric.scalar("latency_single_part_p50_ms", round(percentile(single_ms, 0.5) or 0, 1), note="platform dependent"),
            Metric.scalar("latency_single_part_p95_ms", round(percentile(single_ms, 0.95) or 0, 1)),
            Metric.scalar("latency_multi_part_p50_ms", round(percentile(multi_ms, 0.5) or 0, 1)),
        ]
    return out
