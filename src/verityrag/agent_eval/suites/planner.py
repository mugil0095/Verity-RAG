"""
Planner suite: does the planner split what should be split and leave the
rest whole? No pipeline is needed, so it runs in milliseconds.

Four sets. Hand-written cases come in two tiers: "regression" cases are
behaviour the planner documents and must keep, "capability" cases are natural
phrasing nobody promised, where misses are expected and measured. Then the
300 real questions in the eval files (a split there is always a bug), and
the templated pairs and triples that the multi-agent evals are built from.
"""
from __future__ import annotations

from ...eval import _load
from ...planner import Planner
from ..harness import Context, Metric, SuiteResult
from ..tasks import build_pairs, build_triples, load_json
from ._util import failure, timed

NAME = "planner"


def _norm(question: str) -> str:
    return question.strip().rstrip("?").strip().lower()


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    planner = Planner()
    with timed(out):
        decisions: list[tuple[int, int]] = []  # (expected parts, planned parts) over every labelled question

        cases = load_json("planner_cases.json")
        for tier in ("regression", "capability"):
            rows = [(c, planner.plan(c["question"]).sub_questions) for c in cases if c["tier"] == tier]
            right = sum(len(got) == c["expected_parts"] for c, got in rows)
            out.metrics.append(Metric.rate(f"curated_{tier}.part_count_accuracy", right, len(rows), tier=tier))
            decisions += [(c["expected_parts"], len(got)) for c, got in rows]
            out.failures += [failure(NAME, c["category"], c["question"], f"{c['expected_parts']} part(s)",
                                     f"{len(got)} part(s): {got}", tier=tier)
                             for c, got in rows if len(got) != c["expected_parts"]]
            if tier == "regression":
                exact = [(c, got) for c, got in rows if "expected" in c]
                out.metrics.append(Metric.rate("curated_regression.exact_decomposition",
                                               sum(got == c["expected"] for c, got in exact), len(exact)))
            else:
                pos = [(c, got) for c, got in rows if c["expected_parts"] > 1]
                neg = [(c, got) for c, got in rows if c["expected_parts"] == 1]
                out.metrics.append(Metric.rate("curated_capability.split_recall",
                                               sum(len(got) > 1 for _, got in pos), len(pos), tier="capability"))
                out.metrics.append(Metric.rate("curated_capability.false_split_rate",
                                               sum(len(got) > 1 for _, got in neg), len(neg),
                                               better="lower", tier="capability"))

        singles = [q["question"] for name in ("eval_answerable.json", "eval_unanswerable.json") for q in _load(name)]
        split = [q for q in singles if len(planner.plan(q).sub_questions) > 1]
        out.metrics.append(Metric.rate("natural_singles.false_split_rate", len(split), len(singles), better="lower"))
        decisions += [(1, 2 if q in split else 1) for q in singles]
        out.failures += [failure(NAME, "natural_single", q, "1 part", str(planner.plan(q).sub_questions)) for q in split]

        pairs = build_pairs(ctx.test_pos)
        planned = [planner.plan(p["question"]).sub_questions for p in pairs]
        out.metrics.append(Metric.rate("templated_pairs.split_rate", sum(len(s) == 2 for s in planned), len(pairs)))
        exact = [[_norm(x) for x in s] == [_norm(p["a"]["question"]), _norm(p["b"]["question"])]
                 for p, s in zip(pairs, planned)]
        out.metrics.append(Metric.rate("templated_pairs.exact_decomposition", sum(exact), len(pairs)))
        decisions += [(2, len(s)) for s in planned]
        out.failures += [failure(NAME, "templated_pair", p["question"], "2 parts", str(s))
                         for p, s, ok in zip(pairs, planned, exact) if not ok]

        triples = build_triples(ctx.test_pos, ctx.sizes["triples"])
        three = [len(planner.plan(t["question"]).sub_questions) == 3 for t in triples]
        out.metrics.append(Metric.rate("templated_triples.three_part_rate", sum(three), len(triples)))
        decisions += [(3, 3 if ok else 1) for ok in three]

        tp = sum(1 for e, g in decisions if e > 1 and g > 1)
        fp = sum(1 for e, g in decisions if e == 1 and g > 1)
        fn = sum(1 for e, g in decisions if e > 1 and g == 1)
        out.metrics.append(Metric.rate("split_precision", tp, tp + fp, note="over every labelled question above"))
        out.metrics.append(Metric.rate("split_recall", tp, tp + fn))
    return out
