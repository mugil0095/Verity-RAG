"""Run suites, assemble the report, apply the gate. Also the command line."""
from __future__ import annotations

import argparse
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

from . import gate as gate_mod
from .harness import SIZES, Context, SuiteResult
from .report import build_report, to_markdown, write_outputs
from .suites import BY_NAME, FULL_ONLY, ORDER, SUMMARY


def environment() -> dict[str, str]:
    """Interpreter and numeric library versions. A baseline made on one stack and
    checked on another can move for that reason alone, so the report names them."""
    out = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "scikit-learn", "lightgbm"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = "missing"
    return out


def run_suites(mode: str = "quick", trials: int = 1, only: list[str] | None = None,
               verbose: bool = True) -> tuple[dict, Context]:
    ctx = Context(mode=mode, trials=trials, verbose=verbose)
    names = [s.NAME for s in ORDER if (only is None or s.NAME in only) and (mode == "full" or s.NAME not in FULL_ONLY)]
    started = time.perf_counter()
    results: list[SuiteResult] = []
    for name in names:
        ctx.log(f"suite {name}")
        results.append(BY_NAME[name].run(ctx))
    built = ctx.default
    pipeline = built.setup.pipeline
    meta = {"mode": mode, "trials": trials, "suites": names,
            "embedder": type(pipeline.embedder).__name__, "generator": pipeline.generator.name,
            "corpus_chunks": pipeline.index.size(), "gate_calibrated": built.setup.calibrated,
            "test_set": {"answerable": len(built.setup.test_pos), "unanswerable": len(built.setup.test_neg)},
            "versions": environment(),
            "seconds": round(time.perf_counter() - started, 1)}
    return build_report(results, meta), ctx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m verityrag.agent_eval", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="the default: about a minute, subsampled where it is slow")
    mode.add_argument("--full", action="store_true", help="every question, plus the ablations (a few minutes)")
    parser.add_argument("--suite", nargs="+", choices=sorted(BY_NAME), help="run only these suites")
    parser.add_argument("--trials", type=int, default=1, help="repeat each outcome task; matters for a non-deterministic generator")
    parser.add_argument("--out", type=Path, default=Path("agent_eval_report"), help="where report.json, report.md, failures.jsonl go")
    parser.add_argument("--baseline", type=Path, default=gate_mod.BASELINE_PATH)
    parser.add_argument("--check", action="store_true", help="compare with the committed baseline; exit 1 on a regression")
    parser.add_argument("--update-baseline", action="store_true", help="write this run into the baseline file")
    parser.add_argument("--list", action="store_true", help="list the suites and exit")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.list:
        for name, text in SUMMARY.items():
            print(f"{name:12s} {text}")
        return 0

    mode_name = "full" if args.full else "quick"
    report, _ctx = run_suites(mode_name, args.trials, args.suite, verbose=not args.quiet)
    baseline = gate_mod.load_baseline(args.baseline)
    result = None
    if args.check:
        if baseline is None or mode_name not in baseline:
            print(f"no '{mode_name}' baseline in {args.baseline}; run with --update-baseline first", file=sys.stderr)
            return 2
        result = gate_mod.check(report, baseline, set(report["meta"]["suites"]))
        result.drift = gate_mod.version_drift(report, baseline)
    markdown = to_markdown(report, result, baseline)
    write_outputs(report, args.out, markdown)

    if args.update_baseline:
        gate_mod.save_baseline(gate_mod.make_baseline(report, baseline), args.baseline)
        print(f"baseline ({mode_name}) written to {args.baseline}")
    print(f"report written to {args.out}/ in {report['meta']['seconds']:.0f}s")
    if result is not None:
        print(markdown.split("\n## ")[0].split("\n\n", 2)[-1].strip())
        return 0 if result.passed else 1
    return 0


__all__ = ["run_suites", "main", "SIZES"]
