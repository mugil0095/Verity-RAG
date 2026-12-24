"""
Outcome suite: the held-out single questions, graded on what the user sees.

Answerable questions pass when the agent answers and the gold text is in the
answer. Unanswerable questions pass when the agent abstains. Coverage and
guard rate are the same numbers eval.py prints; this suite adds intervals,
a combined decision score, the share of answers that were wrong, and, with
more than one trial, pass@1, pass@k and pass^k.
"""
from __future__ import annotations

from ..graders import contains_gold, contains_gold_raw
from ..harness import Context, Metric, SuiteResult
from ..stats import trial_metrics
from ._util import clip, failure, percentile, timed, titles

NAME = "outcome"


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        pos, neg = ctx.test_pos, ctx.test_neg
        attempted = hit = hit_raw = crashes = retrieved = hit_given_retrieved = wrong_with_gold = 0
        pos_success: list[list[bool]] = []
        neg_success: list[list[bool]] = []
        latencies: list[float] = []
        reasons: dict[str, int] = {}
        wrong_answers = answered_unanswerable = 0

        for item in pos:
            row = []
            for t in range(ctx.trials):
                run = ctx.ask(item["question"], trial=t)
                r = run.result
                row.append(r is not None and not r.abstained and contains_gold(item["gold_answer"], r.answer))
                if t == 0:
                    latencies.append(run.latency_s)
                    crashes += r is None
                    found = bool(run.retrievals) and any(contains_gold(item["gold_answer"], c.text)
                                                         for c in run.retrievals[0][1].candidates)
                    retrieved += found
                    hit_given_retrieved += found and row[0]
                    if r is not None and not r.abstained:
                        attempted += 1
                        hit += contains_gold(item["gold_answer"], r.answer)
                        hit_raw += contains_gold_raw(item["gold_answer"], r.answer)
                        if not row[0]:
                            wrong_answers += 1
                            wrong_with_gold += found
                            kind = "wrong_answer:gold_in_evidence" if found else "wrong_answer:gold_not_retrieved"
                            out.failures.append(failure(NAME, kind, item["question"], item["gold_answer"],
                                                        r.answer, titles=titles(run)))
                    elif r is not None:
                        reasons[r.abstain_reason] = reasons.get(r.abstain_reason, 0) + 1
                        out.failures.append(failure(NAME, f"wrongly_abstained:{r.abstain_reason}", item["question"],
                                                    item["gold_answer"], "(abstained)"))
            pos_success.append(row)

        guarded = 0
        for item in neg:
            row = []
            for t in range(ctx.trials):
                run = ctx.ask(item["question"], trial=t)
                r = run.result
                row.append(r is not None and r.abstained)
                if t == 0:
                    latencies.append(run.latency_s)
                    crashes += r is None
                    if r is not None and r.abstained:
                        guarded += 1
                    elif r is not None:
                        answered_unanswerable += 1
                        out.failures.append(failure(NAME, "answered_unanswerable", item["question"],
                                                    "abstain", r.answer, titles=titles(run)))
            neg_success.append(row)

        n_pos, n_neg = len(pos), len(neg)
        out.metrics += [
            Metric.rate("coverage", attempted, n_pos, note="answered / answerable; eval.py coverage_rate"),
            Metric.rate("gold_hit_rate_on_attempted", hit, attempted),
            Metric.rate("gold_hit_rate_on_attempted_raw", hit_raw, attempted,
                        note="substring rule eval.py uses, kept to match the README"),
            Metric.rate("end_to_end_success", hit, n_pos, note="answered with gold text / answerable"),
            Metric.rate("retrieval_recall", retrieved, n_pos, note="gold text is in the evidence the agent kept"),
            Metric.rate("success_given_retrieved", hit_given_retrieved, retrieved,
                        note="answered with gold text, when the evidence held it"),
            Metric.rate("wrong_answers_with_gold_in_evidence", wrong_with_gold, wrong_answers, better="info",
                        note="wrong answers where the evidence held the gold text, so the sentence picker missed it"),
            Metric.rate("guard_rate", guarded, n_neg, note="abstained / unanswerable; eval.py hallucination_guard_rate"),
            Metric.rate("decision_accuracy", hit + guarded, n_pos + n_neg,
                        note="answerable answered right plus unanswerable withheld, over all"),
            Metric.rate("answer_error_rate", wrong_answers + answered_unanswerable, attempted + answered_unanswerable,
                        better="lower", note="of everything the agent answered, the share that was wrong"),
            Metric.count("crashes", crashes, n_pos + n_neg),
            Metric.scalar("latency_p50_ms", round(1000 * (percentile(latencies, 0.5) or 0), 1), note="platform dependent, never gated"),
            Metric.scalar("latency_p95_ms", round(1000 * (percentile(latencies, 0.95) or 0), 1)),
        ]
        out.notes.append("abstain reasons on answerable questions: " + (", ".join(f"{k}={v}" for k, v in sorted(reasons.items())) or "none"))
        if ctx.trials > 1:
            tm = trial_metrics(pos_success + neg_success)
            out.metrics += [
                Metric.scalar("pass_at_1", tm["pass_at_1"], note=f"mean success over {tm['k']} trials"),
                Metric.scalar("pass_at_k", tm["pass_at_k"], note="solved at least once"),
                Metric.scalar("pass_hat_k", tm["pass_hat_k"], better="higher", note="solved on every trial"),
            ]
    return out
