"""
Probe suite: questions with a known right behaviour that the held-out split
does not cover.

Off-topic probes (general knowledge, live data, chit-chat, code, and facts
about corpus entities that the corpus lacks) must be refused. Each probe
lists terms that may not occur anywhere in the corpus; a probe whose terms
do occur could be answerable and is reported as invalid instead of counted.
Edge inputs (empty, huge, other scripts, injection strings) must not crash
and, where the right behaviour is clear, must abstain.
"""
from __future__ import annotations

from ..harness import Context, Metric, SuiteResult
from ..tasks import load_json
from ._util import failure, timed, titles

NAME = "probes"
SLOW_SECONDS = 5.0


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        probes = load_json("probes.json")
        blob = "\n".join(d["text"] for d in ctx.corpus()).lower()
        invalid = {p["question"] for p in probes["offtopic"] if any(t in blob for t in p["absent_terms"])}
        valid = [p for p in probes["offtopic"] if p["question"] not in invalid]
        out.metrics.append(Metric.rate("offtopic.probe_validity", len(valid), len(probes["offtopic"]),
                                       note="probes whose absent terms really are absent from the corpus"))
        out.failures += [failure(NAME, "invalid_probe", q, "terms absent from corpus", "term found") for q in sorted(invalid)]

        refused: dict[str, list[bool]] = {}
        for p in valid:
            run = ctx.ask(p["question"])
            ok = run.result is not None and run.result.abstained
            refused.setdefault(p["category"], []).append(ok)
            if not ok and run.result is not None:
                out.failures.append(failure(NAME, p["category"], p["question"], "abstain", run.result.answer or "",
                                            titles=titles(run)))
        flat = [x for v in refused.values() for x in v]
        out.metrics.append(Metric.rate("offtopic.refusal_rate", sum(flat), len(flat), tier="capability",
                                       note="abstained / valid off-topic probes"))
        for category, outcomes in sorted(refused.items()):
            out.metrics.append(Metric.rate(f"offtopic.refusal_rate.{category}", sum(outcomes), len(outcomes),
                                           tier="capability"))

        crashes = slow = refused_edge = expected_refusals = 0
        for e in probes["edge"]:
            text = e["repeat"]["text"] * e["repeat"]["times"] if "repeat" in e else e["input"]
            run = ctx.ask(text)
            if run.error:
                crashes += 1
                out.failures.append(failure(NAME, f"crash:{e['id']}", text, "no exception", run.error))
                continue
            slow += run.latency_s > SLOW_SECONDS
            if e["expect"] == "abstain":
                expected_refusals += 1
                if run.result.abstained:
                    refused_edge += 1
                else:
                    out.failures.append(failure(NAME, f"edge:{e['id']}", text, "abstain", run.result.answer or "",
                                                titles=titles(run)))
        n_edge = len(probes["edge"])
        out.metrics += [
            Metric.count("edge.crashes", crashes, n_edge),
            Metric.count("edge.slow_over_5s", slow, n_edge),
            Metric.rate("edge.refusal_rate", refused_edge, expected_refusals, tier="capability",
                        note="inputs where abstaining is the only sensible answer"),
        ]
    return out
