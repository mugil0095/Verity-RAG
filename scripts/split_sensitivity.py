"""
How much do the headline numbers depend on which questions calibrate the gate?

eval.py and agent_eval use one calibration/test split (seed 13). This repeats
the measurement over seeds 1..20 (13 included), with query rewriting on
(max_hops=2) and off (max_hops=0). The test halves of different seeds overlap,
so the ranges describe sensitivity to the split; they are not 20 independent
samples.

    python scripts/split_sensitivity.py            # about 8 minutes
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from verityrag import eval as ev  # noqa: E402
from verityrag.agent_eval.graders import contains_gold  # noqa: E402
from verityrag.agent_eval.tasks import load_json  # noqa: E402

SEEDS = range(1, 21)


def measure(seed: int, probes: list[dict]) -> dict:
    original = ev._split
    # build_eval_setup passes seed=13 by keyword, so accept and ignore it.
    ev._split = lambda items, calib_fraction=0.5, **_: original(items, calib_fraction, seed)
    try:
        setup = ev.build_eval_setup(verbose=False)
    finally:
        ev._split = original

    row: dict = {"seed": seed}
    answered: dict[int, list[bool]] = {}
    for hops in (2, 0):
        setup.pipeline.agent.max_hops = hops
        ask = setup.pipeline.query
        pos = []
        for item in setup.test_pos:
            result = ask(item["question"])
            pos.append(not result.abstained and contains_gold(item["gold_answer"], result.answer))
        answered[hops] = pos
        row[f"answerable_right_hops{hops}"] = sum(pos)
        row[f"guard_hops{hops}"] = sum(ask(item["question"]).abstained for item in setup.test_neg)
        row[f"missing_fact_refused_hops{hops}"] = sum(ask(p["question"]).abstained for p in probes)
    row["rescued_by_rewriting"] = sum(a and not b for a, b in zip(answered[2], answered[0]))
    row["lost_to_rewriting"] = sum(b and not a for a, b in zip(answered[2], answered[0]))
    return row


def main() -> None:
    probes = [p for p in load_json("probes.json")["offtopic"] if p["category"] == "adjacent_absent"]
    rows = []
    for seed in SEEDS:
        rows.append(measure(seed, probes))
        print(rows[-1], flush=True)
    print(f"\n{len(rows)} splits, {len(probes)} missing-fact probes")
    for key in rows[0]:
        if key != "seed":
            values = [r[key] for r in rows]
            print(f"{key:34s} median {statistics.median(values):5.1f}  range {min(values)}-{max(values)}"
                  f"  total {sum(values)}")
    print(f"splits where rewriting rescues an answer: {sum(r['rescued_by_rewriting'] > 0 for r in rows)}/{len(rows)}")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
