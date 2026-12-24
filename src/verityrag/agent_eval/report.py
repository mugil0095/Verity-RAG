"""Turn a run into a JSON report, a markdown report and a failures file."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .gate import GateResult, flatten
from .harness import SuiteResult


def build_report(results: list[SuiteResult], meta: dict) -> dict:
    return {"meta": meta,
            "suites": {r.name: {"seconds": r.seconds, "notes": r.notes, "extra": r.extra,
                                "metrics": [asdict(m) for m in r.metrics], "failures": r.failures}
                       for r in results}}


def _fmt(m: dict) -> str:
    v = m["value"]
    if v is None:
        return "n/a"
    if m["k"] is not None and m["lo"] is None:
        return str(int(v))
    if m["k"] is not None:
        return f"{100 * v:.1f}%"
    if m["name"].endswith("_p"):
        return f"{v:.1e}" if v < 0.001 else f"{v:.3f}"
    if float(v).is_integer() and abs(v) >= 10:
        return f"{int(v)}"
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def _ci(m: dict) -> str:
    if m["lo"] is None or m["hi"] is None:
        return ""
    if m["k"] is not None:
        return f"{100 * m['lo']:.0f}-{100 * m['hi']:.0f}%"
    return f"{m['lo']:.3f}-{m['hi']:.3f}"


def to_markdown(report: dict, gate: GateResult | None = None, baseline: dict | None = None) -> str:
    meta = report["meta"]
    section = (baseline or {}).get(meta["mode"], {})
    lines = [f"# Agent eval report ({meta['mode']})", "",
             f"Embedder {meta['embedder']}, generator {meta['generator']}, trials {meta['trials']}, "
             f"{meta['test_set']['answerable']} answerable and {meta['test_set']['unanswerable']} unanswerable held-out questions, "
             f"{meta['seconds']:.0f}s. Intervals are 95% Wilson for rates and bootstrap for scores."
             + (" Stack: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()) + "." if meta.get("versions") else ""),
             ""]
    if gate is not None:
        lines += [f"Gate: {'PASS' if gate.passed else 'FAIL'} ({gate.checked} metrics checked, "
                  f"{len(gate.regressions)} regressed, {len(gate.improvements)} improved, {len(gate.missing)} missing).", ""]
        if gate.drift and not gate.passed:
            lines += ["The baseline was made on a different stack, which can move a number by itself: "
                      + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in gate.drift.items()) + ".", ""]
        for row in gate.regressions:
            lines.append(f"- REGRESSED {row['metric']} [{row['tier']}]: {row['baseline']} -> {row['now']} (tolerance {row['tolerance']})")
        lines += [f"- MISSING {k}" for k in gate.missing]
        if gate.regressions or gate.missing:
            lines.append("")
    for name, body in report["suites"].items():
        lines += [f"## {name} ({body['seconds']:.1f}s)", ""]
        lines += [f"{n}" for n in body["notes"]] + ([""] if body["notes"] else [])
        lines += ["| metric | value | 95% interval | n | tier | baseline |", "|---|---|---|---|---|---|"]
        for m in body["metrics"]:
            base = section.get(f"{name}.{m['name']}")
            lines.append(f"| {m['name']} | {_fmt(m)} | {_ci(m)} | {m['n'] if m['n'] is not None else ''} | "
                         f"{m['tier'] if m['tier'] == 'capability' else ''} | "
                         f"{base['value'] if base else ''} |")
        shown = body["failures"][:6]
        if shown:
            lines += ["", f"{len(body['failures'])} failed or flagged task(s); first {len(shown)}:", ""]
            for f in shown:
                lines.append(f"- {f['task']}: {f['question']} (expected {f['expected']}; got {f['got']})")
        lines.append("")
    return "\n".join(lines)


def write_outputs(report: dict, out_dir: Path, markdown: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    with open(out_dir / "report.md", "w", encoding="utf-8") as f:
        f.write(markdown)
    with open(out_dir / "failures.jsonl", "w", encoding="utf-8") as f:
        for name, body in report["suites"].items():
            for fail in body["failures"]:
                f.write(json.dumps(fail, ensure_ascii=False) + "\n")


__all__ = ["build_report", "to_markdown", "write_outputs", "flatten"]
