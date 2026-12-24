"""
Calibration suite: does the gate's confidence rank questions by whether the
retrieved evidence can answer them?

Each held-out question gets the confidence the sufficiency gate assigned to
the evidence it retrieved. The label is whether that evidence holds the gold
answer (always false for unanswerable questions). That separates the gate
from the generator: a gate can be good while the answer text is poor.

Reported: AUROC, with the default single-threshold rule scored on the same
evidence for comparison; a risk-coverage curve (accept the most confident
questions first, track how often accepted evidence lacks the answer); and
Brier score and expected calibration error for the calibrated gate's
probabilities. With 150 questions the interval on every one of these is wide.
"""
from __future__ import annotations

from ...sufficiency import SufficiencyGate
from ..graders import contains_gold
from ..harness import Context, Metric, SuiteResult
from ..stats import (aurc, auroc, bootstrap_paired, brier_score, coverage_at_risk, expected_calibration_error,
                     oracle_aurc, risk_at_coverage, risk_coverage)
from ._util import timed

NAME = "calibration"


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        built = ctx.default
        agent = built.setup.pipeline.agent
        gate, default_rule = agent.sufficiency_gate, SufficiencyGate()

        conf, rule, dense, has_gold, answerable, sufficient = [], [], [], [], [], []
        for items, positive in ((ctx.test_pos, True), (ctx.test_neg, False)):
            for item in items:
                run = ctx.ask(item["question"])
                if run.result is None or not run.retrievals:
                    continue
                retrieval = run.retrievals[0][1]
                cands = retrieval.candidates
                conf.append(gate.score(cands) if cands else 0.0)
                rule.append(default_rule.score(cands))
                dense.append(cands[0].dense_score if cands else 0.0)
                has_gold.append(int(positive and any(contains_gold(item["gold_answer"], c.text) for c in cands)))
                answerable.append(int(positive))
                sufficient.append(int(retrieval.sufficient))

        n = len(conf)
        errors = [1 - g for g in has_gold]
        ci = bootstrap_paired(conf, has_gold, auroc, n_boot=500)
        out.metrics += [
            Metric.scalar("gate_auroc", auroc(conf, has_gold), better="higher", n=n, ci=ci,
                          note="confidence vs 'evidence holds the gold answer'"),
            Metric.scalar("default_rule_auroc", auroc(rule, has_gold), n=n,
                          note="the uncalibrated single-threshold rule on the same evidence"),
            Metric.scalar("top1_dense_auroc", auroc(dense, has_gold), n=n, note="one feature alone"),
            Metric.scalar("gate_auroc_answerable_vs_not", auroc(conf, answerable), n=n),
        ]

        cov, risk = risk_coverage(conf, errors)
        base = sum(errors) / n if n else float("nan")
        out.metrics += [
            Metric.scalar("risk_if_answering_everything", base, n=n, note="share of questions whose evidence lacks the answer"),
            Metric.scalar("aurc", aurc(cov, risk), better="lower", n=n, note="area under risk-coverage; lower is better"),
            Metric.scalar("aurc_oracle", oracle_aurc(errors), n=n, note="a perfect ranking"),
            Metric.scalar("risk_at_80pct_coverage", risk_at_coverage(cov, risk, 0.8), better="lower", n=n),
            Metric.scalar("coverage_at_10pct_risk", coverage_at_risk(cov, risk, 0.10), better="higher", n=n),
        ]
        accepted = [e for e, s in zip(errors, sufficient) if s]
        out.metrics += [
            Metric.scalar("operating_point_coverage", sum(sufficient) / n if n else None, n=n,
                          note="share of questions the gate lets through"),
            Metric.scalar("operating_point_risk", sum(accepted) / len(accepted) if accepted else None, n=len(accepted),
                          note="of those, the share whose evidence lacks the answer"),
        ]

        if getattr(gate, "is_calibrated", False):
            out.metrics += [
                Metric.scalar("gate_brier", brier_score(conf, has_gold), n=n, note="lower is better"),
                Metric.scalar("gate_ece", expected_calibration_error(conf, has_gold), n=n,
                              note="10 equal-width bins; noisy at this n"),
            ]
        answered = [r.result.grounding.overall_score for _v, t, r in ctx.history()
                    if t == 0 and r.result is not None and not r.result.abstained and r.result.grounding is not None]
        out.metrics.append(Metric.rate("grounding_score_is_one", sum(s >= 0.999 for s in answered), len(answered), better="info",
                                       note="when this is near 1.0 the grounding score cannot rank answers"))
        out.extra = {
            "risk_coverage": {"coverage": [float(x) for x in cov], "risk": [float(x) for x in risk]},
            "base_risk": base,
            "reliability": _reliability(conf, has_gold) if getattr(gate, "is_calibrated", False) else None,
        }
    return out


def _reliability(conf, labels, bins: int = 10) -> list[dict]:
    rows = []
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if min(int(c * bins), bins - 1) == b]
        if idx:
            rows.append({"bin": b, "n": len(idx), "mean_confidence": sum(conf[i] for i in idx) / len(idx),
                         "observed": sum(labels[i] for i in idx) / len(idx)})
    return rows
