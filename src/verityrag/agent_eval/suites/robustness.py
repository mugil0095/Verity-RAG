"""
Robustness suite: the same question, written differently.

Six edits to each held-out question. Three change nothing the pipeline reads
(upper case, extra spaces, a dropped question mark), so the agent must give
the same answer; any difference is a bug and the check is a regression gate.
Three change the words (a polite prefix, a trailing "Thanks!", a swapped
pair of letters in one word), so some loss is expected and the rate is the
measurement.
"""
from __future__ import annotations

import random

from ..graders import contains_gold
from ..harness import Context, Metric, SuiteResult
from ..tasks import INVARIANT_PERTURBATIONS, PERTURBATIONS
from ._util import failure, timed

NAME = "robustness"


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        n = ctx.sizes["robustness"]
        items = [(i, True) for i in ctx.test_pos[:n]] + [(i, False) for i in ctx.test_neg[:n]]
        flipped: set[int] = set()
        for name, edit in PERTURBATIONS.items():
            tier = "regression" if name in INVARIANT_PERTURBATIONS else "capability"
            decision = identical = correct = n_dec = n_answered = n_correct = 0
            for idx, (item, positive) in enumerate(items):
                question = item["question"]
                changed = edit(question, random.Random(f"{name}-{idx}"))
                if changed == question:
                    continue
                base, pert = ctx.ask(question), ctx.ask(changed)
                if base.result is None or pert.result is None:
                    continue
                n_dec += 1
                same = base.result.abstained == pert.result.abstained
                decision += same
                if not same:
                    flipped.add(idx)
                    if tier == "regression" or len(out.failures) < 40:
                        out.failures.append(failure(NAME, f"{name}:decision_changed", question,
                                                    "abstained" if base.result.abstained else "answered",
                                                    "abstained" if pert.result.abstained else "answered",
                                                    edited=changed))
                if not base.result.abstained:
                    n_answered += 1
                    identical += (not pert.result.abstained) and pert.result.answer == base.result.answer
                    if positive and contains_gold(item["gold_answer"], base.result.answer):
                        n_correct += 1
                        correct += (not pert.result.abstained) and contains_gold(item["gold_answer"], pert.result.answer)
            out.metrics += [
                Metric.rate(f"{name}.decision_unchanged", decision, n_dec, tier=tier),
                Metric.rate(f"{name}.answer_identical", identical, n_answered, tier=tier,
                            note="of questions answered before the edit"),
                Metric.rate(f"{name}.correct_retained", correct, n_correct, tier=tier,
                            note="of questions answered correctly before the edit"),
            ]
        out.metrics.append(Metric.rate("fragile_question_rate", len(flipped), len(items), better="lower", tier="capability",
                                       note="questions whose answer-or-abstain decision flipped under any edit"))
    return out
