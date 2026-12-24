"""
Regression gate: compare a run with the committed baseline.

The baseline stores, per mode, every gated metric with the value it had, the
direction that counts as better, and a tolerance. The harness is
deterministic, so a code change that moves a number is the likely reason it
moved; the tolerance (about two questions on a 75-question set) only has to
absorb small differences between machines. A metric outside its tolerance in
the wrong direction fails the gate. Counts that should be zero have no
tolerance. Metrics marked "info" are reported and never gated.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..eval import DATA_DIR

BASELINE_PATH = DATA_DIR / "agent_eval" / "baseline.json"
MIN_TOLERANCE = 0.03


def flatten(report: dict) -> dict[str, dict]:
    return {f"{suite}.{m['name']}": m for suite, body in report["suites"].items() for m in body["metrics"]}


def tolerance_for(metric: dict) -> float:
    if metric["k"] is not None and metric["lo"] is None:      # a count that should stay at zero
        return 0.0
    if metric["k"] is not None and metric["n"]:               # a rate: about one and a half questions
        return round(max(MIN_TOLERANCE, 1.5 / metric["n"]), 4)
    return MIN_TOLERANCE


def make_baseline(report: dict, previous: dict | None = None) -> dict:
    """The baseline with this run's section written in. Suites that were not
    part of the run keep the entries they had, so `--suite planner
    --update-baseline` cannot wipe the rest."""
    baseline = dict(previous or {"version": 1})
    mode = report["meta"]["mode"]
    ran = set(report["meta"]["suites"])
    entries = {k: v for k, v in (baseline.get(mode) or {}).items() if k.split(".")[0] not in ran}
    for key, m in flatten(report).items():
        if m["better"] == "info" or m["value"] is None:
            continue
        entries[key] = {"value": round(m["value"], 4), "better": m["better"],
                        "tolerance": tolerance_for(m), "tier": m["tier"]}
    baseline[mode] = dict(sorted(entries.items()))
    if report["meta"].get("versions"):
        baseline["environment"] = {**baseline.get("environment", {}), mode: report["meta"]["versions"]}
    return baseline


def version_drift(report: dict, baseline: dict) -> dict[str, tuple[str, str]]:
    """Packages whose version differs between the baseline's run and this one."""
    then = (baseline.get("environment") or {}).get(report["meta"]["mode"]) or {}
    now = report["meta"].get("versions") or {}
    return {k: (then[k], now.get(k, "missing")) for k in then if then[k] != now.get(k)}


def load_baseline(path: Path = BASELINE_PATH) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_baseline(baseline: dict, path: Path = BASELINE_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=1, sort_keys=True)
        f.write("\n")


@dataclass
class GateResult:
    regressions: list[dict] = field(default_factory=list)
    improvements: list[dict] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    drift: dict = field(default_factory=dict)       # package -> (baseline version, this run)
    checked: int = 0

    @property
    def passed(self) -> bool:
        return not self.regressions and not self.missing


def check(report: dict, baseline: dict, suites: set[str] | None = None) -> GateResult:
    """Compare a run with the baseline section for its mode. `suites` limits
    the comparison to suites that were actually run."""
    section = baseline.get(report["meta"]["mode"], {})
    current = flatten(report)
    result = GateResult()
    for key, entry in section.items():
        if suites is not None and key.split(".")[0] not in suites:
            continue
        m = current.get(key)
        if m is None or m["value"] is None:
            result.missing.append(key)
            continue
        result.checked += 1
        delta = m["value"] - entry["value"]
        worse = -delta if entry["better"] == "higher" else delta
        row = {"metric": key, "baseline": entry["value"], "now": round(m["value"], 4),
               "delta": round(delta, 4), "tolerance": entry["tolerance"], "better": entry["better"],
               "tier": entry.get("tier", "regression")}
        if worse > entry["tolerance"] + 1e-9:
            result.regressions.append(row)
        elif -worse > entry["tolerance"] + 1e-9:
            result.improvements.append(row)
    result.new = sorted(k for k, m in current.items()
                        if m["better"] != "info" and m["value"] is not None and k not in section
                        and (suites is None or k.split(".")[0] in suites))
    return result
