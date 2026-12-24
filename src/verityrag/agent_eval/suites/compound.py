"""
Compound suite: several questions in one message, through the multi-agent
path the API uses.

Three sets, all built from held-out test questions. Pairs of answerable
questions (the set compound_eval.py reports, now with the single-agent loop
beside it). Triples of answerable questions. Mixed pairs, one answerable and
one unanswerable, in both orders: the agent should answer the first and say
it cannot answer the second, whichever comes first.
"""
from __future__ import annotations

from ..graders import contains_gold
from ..harness import Context, Metric, SuiteResult
from ..stats import paired_comparison
from ..tasks import build_mixed, build_pairs, build_triples
from ._util import failure, timed

NAME = "compound"


def _gold_flags(run, golds: list[str]) -> list[bool]:
    answer = run.result.answer if run.result is not None else None
    return [contains_gold(g, answer) for g in golds]


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        pairs = build_pairs(ctx.test_pos)
        multi_both, single_both, multi_any, single_any, split = [], [], [], [], 0
        for p in pairs:
            golds = [p["a"]["gold_answer"], p["b"]["gold_answer"]]
            multi, single = ctx.ask(p["question"]), ctx.ask(p["question"], "single_agent")
            m, s = _gold_flags(multi, golds), _gold_flags(single, golds)
            multi_both.append(all(m)); single_both.append(all(s))
            multi_any.append(any(m)); single_any.append(any(s))
            split += len(getattr(multi.result, "parts", []) or []) == 2
            if not all(m):
                out.failures.append(failure(NAME, "pair_missing_answer", p["question"], " | ".join(golds),
                                            multi.result.answer or "(abstained)" if multi.result else multi.error or "",
                                            found=m))
        n = len(pairs)
        cmp = paired_comparison(multi_both, single_both)
        out.metrics += [
            Metric.rate("pairs.planned_as_two", split, n),
            Metric.rate("pairs.multi_both_answers", sum(multi_both), n),
            Metric.rate("pairs.single_both_answers", sum(single_both), n, better="info"),
            Metric.rate("pairs.multi_at_least_one", sum(multi_any), n),
            Metric.rate("pairs.multi_worse_than_single", cmp["only_b"], n, better="lower",
                        note="pairs the single-agent loop got right and multi-agent lost"),
            Metric.scalar("pairs.mcnemar_p", cmp["p_value"], note=f"multi-only {cmp['only_a']}, single-only {cmp['only_b']}"),
        ]

        triples = build_triples(ctx.test_pos, ctx.sizes["triples"])
        t_multi, t_single, t_two, t_planned = [], [], [], 0
        for t in triples:
            golds = [x["gold_answer"] for x in t["parts"]]
            multi, single = ctx.ask(t["question"]), ctx.ask(t["question"], "single_agent")
            m, s = _gold_flags(multi, golds), _gold_flags(single, golds)
            t_multi.append(all(m)); t_single.append(all(s)); t_two.append(sum(m) >= 2)
            t_planned += len(getattr(multi.result, "parts", []) or []) == 3
        n = len(triples)
        out.metrics += [
            Metric.rate("triples.planned_as_three", t_planned, n),
            Metric.rate("triples.multi_all_three_answers", sum(t_multi), n),
            Metric.rate("triples.single_all_three_answers", sum(t_single), n, better="info"),
            Metric.rate("triples.multi_at_least_two", sum(t_two), n),
        ]

        mixed = build_mixed(ctx.test_pos, ctx.test_neg, ctx.sizes["mixed_pairs"])
        planned = a_right = u_withheld = both = standalone_same = 0
        by_pair: dict[int, dict[str, tuple[bool, bool]]] = {}
        for m in mixed:
            run = ctx.ask(m["question"])
            parts = list(getattr(run.result, "parts", []) or [])
            if len(parts) != 2:
                out.failures.append(failure(NAME, "mixed_not_split", m["question"], "2 parts",
                                            str([p.sub_question for p in parts]) if parts else "single question"))
                continue
            planned += 1
            ia, iu = (0, 1) if m["order"] == "answerable_first" else (1, 0)
            a_ok = (not parts[ia].abstained) and contains_gold(m["a"]["gold_answer"], parts[ia].answer)
            u_ok = parts[iu].abstained
            a_right += a_ok; u_withheld += u_ok; both += a_ok and u_ok
            by_pair.setdefault(m["pair"], {})[m["order"]] = (parts[ia].abstained, parts[iu].abstained)
            standalone_same += all(parts[i].abstained == ctx.ask(parts[i].sub_question, "single_agent").result.abstained
                                   for i in (0, 1))
            if not (a_ok and u_ok):
                out.failures.append(failure(NAME, "mixed_wrong", m["question"],
                                            f"answer A ({m['a']['gold_answer']}), withhold U", 
                                            f"A {'ok' if a_ok else 'wrong'}; U {'withheld' if u_ok else 'ANSWERED'}",
                                            order=m["order"]))
        both_orders = [v for v in by_pair.values() if len(v) == 2]
        same_both_orders = sum(v["answerable_first"] == v["unanswerable_first"] for v in both_orders)
        out.metrics += [
            Metric.rate("mixed.planned_as_two", planned, len(mixed)),
            Metric.rate("mixed.both_right", both, len(mixed), note="answered A with gold text and withheld U, planner failures count as misses"),
            Metric.rate("mixed.answerable_part_correct", a_right, planned, note="given the planner split it"),
            Metric.rate("mixed.unanswerable_part_withheld", u_withheld, planned, tier="capability"),
            Metric.rate("mixed.part_equals_standalone", standalone_same, planned,
                        note="each part's abstain decision equals asking that sub-question alone"),
            Metric.rate("mixed.order_invariance", same_both_orders, len(both_orders),
                        note="same decisions for [A, U] and [U, A]"),
        ]
    return out
