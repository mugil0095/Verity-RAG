"""
Ablation suite (full mode): what does each component buy?

The default agent is compared with five variants on the same tasks:
no calibrated gate, no reranker, no multi-agent split, one retrieval hop
instead of two, and no query reformulation at all. Tasks are the held-out single questions, the two-part
questions and the valid off-topic probes. Each variant is paired with the
default question by question, and the exact McNemar test says whether the
difference is more than noise.
"""
from __future__ import annotations

from ..graders import contains_gold
from ..harness import VARIANTS, Context, Metric, SuiteResult
from ..stats import paired_comparison
from ..tasks import build_pairs, load_json
from ._util import timed

NAME = "ablation"


def _decisions(ctx: Context, variant: str) -> dict[str, list[bool]]:
    pos = [(r := ctx.ask(i["question"], variant)).result is not None and not r.result.abstained
           and contains_gold(i["gold_answer"], r.result.answer) for i in ctx.test_pos]
    neg = [(r := ctx.ask(i["question"], variant)).result is not None and r.result.abstained for i in ctx.test_neg]
    pairs = []
    for p in build_pairs(ctx.test_pos):
        r = ctx.ask(p["question"], variant)
        pairs.append(r.result is not None and not r.result.abstained
                     and contains_gold(p["a"]["gold_answer"], r.result.answer)
                     and contains_gold(p["b"]["gold_answer"], r.result.answer))
    blob = "\n".join(d["text"] for d in ctx.corpus()).lower()
    probes = [p for p in load_json("probes.json")["offtopic"] if not any(t in blob for t in p["absent_terms"])]
    off = [(r := ctx.ask(p["question"], variant)).result is not None and r.result.abstained for p in probes]
    return {"answerable_success": pos, "guard_rate": neg, "pairs_both_answers": pairs, "offtopic_refusal": off}


def run(ctx: Context) -> SuiteResult:
    out = SuiteResult(NAME)
    with timed(out):
        results = {}
        for name in VARIANTS:
            ctx.log(f"  ablation: {name}")
            results[name] = _decisions(ctx, name)
        base = results["default"]
        for name, res in results.items():
            for task, flags in res.items():
                m = Metric.rate(f"{name}.{task}", sum(flags), len(flags), better="info")
                if name != "default":
                    cmp = paired_comparison(base[task], flags)
                    m.note = f"vs default: default-only {cmp['only_a']}, variant-only {cmp['only_b']}, McNemar p={cmp['p_value']:.3g}"
                out.metrics.append(m)
            if name != "default":
                a = base["answerable_success"] + base["guard_rate"]
                b = res["answerable_success"] + res["guard_rate"]
                cmp = paired_comparison(a, b)
                out.metrics.append(Metric.scalar(f"{name}.single_question_decisions_mcnemar_p", cmp["p_value"],
                                                 note=f"default-only {cmp['only_a']}, variant-only {cmp['only_b']}"))
    return out
