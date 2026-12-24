"""The regression gate decides whether CI passes, so its edges are pinned here."""
import json

import pytest

from verityrag.agent_eval import gate
from verityrag.agent_eval.harness import Metric, SuiteResult
from verityrag.agent_eval.report import build_report, to_markdown, write_outputs

META = {"mode": "quick", "trials": 1, "suites": ["s"], "embedder": "HashingEmbedder", "generator": "extractive",
        "test_set": {"answerable": 75, "unanswerable": 75}, "seconds": 1.0}


def report(*metrics, mode="quick", suite="s"):
    return build_report([SuiteResult(suite, list(metrics))], {**META, "mode": mode})


def baseline_of(*metrics, **kw):
    return gate.make_baseline(report(*metrics, **kw))


# --- what goes into a baseline ----------------------------------------------

def test_tolerances_follow_the_sample_size():
    rows = gate.make_baseline(report(
        Metric.rate("big", 60, 75),                 # 1.5 / 75 = 0.02, below the 0.03 floor
        Metric.rate("small", 10, 20),               # 1.5 / 20 = 0.075
        Metric.count("crashes", 0, 150),
        Metric.scalar("auroc", 0.84, better="higher"),
    ))["quick"]
    assert rows["s.big"]["tolerance"] == 0.03
    assert rows["s.small"]["tolerance"] == 0.075
    assert rows["s.crashes"]["tolerance"] == 0.0
    assert rows["s.auroc"]["tolerance"] == 0.03


def test_info_metrics_and_empty_values_stay_out_of_the_baseline():
    rows = gate.make_baseline(report(
        Metric.scalar("latency_p50_ms", 51.0),          # scalars default to info
        Metric.rate("empty", 0, 0),                     # no value at all
        Metric.rate("kept", 3, 4, better="info"),
        Metric.rate("gated", 3, 4),
    ))["quick"]
    assert list(rows) == ["s.gated"]


def test_a_baseline_records_direction_and_tier():
    rows = baseline_of(Metric.rate("a", 5, 10, tier="capability"),
                       Metric.rate("b", 5, 10, better="lower"))["quick"]
    assert rows["s.a"]["tier"] == "capability" and rows["s.a"]["better"] == "higher"
    assert rows["s.b"]["tier"] == "regression" and rows["s.b"]["better"] == "lower"


def test_updating_one_mode_keeps_the_other():
    quick = baseline_of(Metric.rate("a", 5, 10))
    both = gate.make_baseline(report(Metric.rate("a", 6, 10), mode="full"), quick)
    assert set(both) == {"version", "quick", "full"}
    assert both["quick"]["s.a"]["value"] == 0.5 and both["full"]["s.a"]["value"] == 0.6


def test_a_partial_run_keeps_the_entries_of_suites_it_did_not_run():
    both = gate.make_baseline(build_report(
        [SuiteResult("x", [Metric.rate("a", 5, 10)]), SuiteResult("y", [Metric.rate("b", 5, 10)])],
        {**META, "suites": ["x", "y"]}))
    only_x = build_report([SuiteResult("x", [Metric.rate("a", 9, 10)])], {**META, "suites": ["x"]})
    updated = gate.make_baseline(only_x, both)["quick"]
    assert updated["x.a"]["value"] == 0.9 and updated["y.b"]["value"] == 0.5


def test_a_metric_dropped_from_a_suite_that_ran_leaves_the_baseline():
    first = gate.make_baseline(report(Metric.rate("a", 5, 10), Metric.rate("b", 5, 10)))
    second = gate.make_baseline(report(Metric.rate("a", 5, 10)), first)["quick"]
    assert list(second) == ["s.a"]


# --- what the gate lets through ---------------------------------------------

def test_an_identical_run_passes():
    r = report(Metric.rate("a", 60, 75), Metric.count("crashes", 0, 10))
    result = gate.check(r, gate.make_baseline(r))
    assert result.passed and result.checked == 2 and not result.improvements


def test_a_drop_inside_the_tolerance_passes_and_one_outside_fails():
    base = baseline_of(Metric.rate("a", 60, 75))                       # 0.80, tolerance 0.03
    assert gate.check(report(Metric.rate("a", 58, 75)), base).passed    # 0.7733, two questions down
    result = gate.check(report(Metric.rate("a", 57, 75)), base)         # 0.76, three questions down
    assert not result.passed
    assert result.regressions[0]["metric"] == "s.a" and result.regressions[0]["delta"] == pytest.approx(-0.04)


def test_for_a_lower_is_better_metric_a_rise_fails():
    base = baseline_of(Metric.rate("error", 20, 100, better="lower"))   # tolerance 0.03
    assert not gate.check(report(Metric.rate("error", 30, 100, better="lower")), base).passed
    better = gate.check(report(Metric.rate("error", 10, 100, better="lower")), base)
    assert better.passed and better.improvements[0]["metric"] == "s.error"


def test_a_count_that_leaves_zero_fails_with_no_tolerance():
    base = baseline_of(Metric.count("violations", 0, 860))
    assert gate.check(report(Metric.count("violations", 0, 860)), base).passed
    assert not gate.check(report(Metric.count("violations", 1, 860)), base).passed


def test_an_improvement_is_reported_and_does_not_fail():
    base = baseline_of(Metric.rate("a", 50, 100))
    result = gate.check(report(Metric.rate("a", 70, 100)), base)
    assert result.passed and len(result.improvements) == 1


def test_a_metric_that_disappears_fails_the_gate():
    base = baseline_of(Metric.rate("a", 5, 10), Metric.rate("b", 5, 10))
    result = gate.check(report(Metric.rate("a", 5, 10)), base)
    assert result.missing == ["s.b"] and not result.passed


def test_a_metric_with_no_value_counts_as_missing():
    base = baseline_of(Metric.rate("a", 5, 10))
    assert gate.check(report(Metric.rate("a", 0, 0)), base).missing == ["s.a"]


def test_a_new_metric_is_listed_and_does_not_fail():
    base = baseline_of(Metric.rate("a", 5, 10))
    result = gate.check(report(Metric.rate("a", 5, 10), Metric.rate("fresh", 1, 2)), base)
    assert result.passed and result.new == ["s.fresh"]


def test_checking_a_subset_of_suites_ignores_the_rest():
    both = gate.make_baseline(build_report(
        [SuiteResult("x", [Metric.rate("a", 5, 10)]), SuiteResult("y", [Metric.rate("b", 5, 10)])], META))
    only_x = build_report([SuiteResult("x", [Metric.rate("a", 5, 10)])], META)
    assert not gate.check(only_x, both).passed                          # y.b is missing
    assert gate.check(only_x, both, suites={"x"}).passed


def test_a_baseline_for_another_mode_does_not_apply():
    quick = baseline_of(Metric.rate("a", 10, 10))
    full_run = report(Metric.rate("a", 0, 10), mode="full")
    result = gate.check(full_run, quick)
    assert result.passed and result.checked == 0                        # nothing recorded for "full"


def test_capability_metrics_are_gated_too_and_say_so():
    base = baseline_of(Metric.rate("refusal", 80, 100, tier="capability"))
    result = gate.check(report(Metric.rate("refusal", 60, 100, tier="capability")), base)
    assert not result.passed and result.regressions[0]["tier"] == "capability"
    assert "[capability]" in to_markdown(report(Metric.rate("refusal", 60, 100, tier="capability")), result, base)


# --- the stack a baseline was made on ---------------------------------------

STACK_A = {"python": "3.11.9", "numpy": "2.0.1", "lightgbm": "4.5.0"}
STACK_B = {"python": "3.11.9", "numpy": "2.0.1", "lightgbm": "4.6.0"}


def test_a_baseline_remembers_the_stack_it_was_made_on():
    r = build_report([SuiteResult("s", [Metric.rate("a", 5, 10)])], {**META, "versions": STACK_A})
    base = gate.make_baseline(r)
    assert base["environment"] == {"quick": STACK_A}
    assert gate.version_drift(r, base) == {}


def test_version_drift_names_the_package_that_changed():
    base = gate.make_baseline(build_report([SuiteResult("s", [Metric.rate("a", 5, 10)])], {**META, "versions": STACK_A}))
    later = build_report([SuiteResult("s", [Metric.rate("a", 2, 10)])], {**META, "versions": STACK_B})
    assert gate.version_drift(later, base) == {"lightgbm": ("4.5.0", "4.6.0")}
    result = gate.check(later, base)
    result.drift = gate.version_drift(later, base)
    md = to_markdown(later, result, base)
    assert "different stack" in md and "lightgbm 4.5.0 -> 4.6.0" in md
    assert "Stack: python 3.11.9" in md


def test_a_baseline_without_an_environment_reports_no_drift():
    later = build_report([SuiteResult("s", [Metric.rate("a", 5, 10)])], {**META, "versions": STACK_B})
    assert gate.version_drift(later, baseline_of(Metric.rate("a", 5, 10))) == {}


# --- files -------------------------------------------------------------------

def test_baseline_file_round_trip(tmp_path):
    path = tmp_path / "baseline.json"
    assert gate.load_baseline(path) is None
    base = baseline_of(Metric.rate("a", 5, 10))
    gate.save_baseline(base, path)
    assert gate.load_baseline(path) == base
    assert path.read_text().endswith("\n")


def test_the_markdown_report_states_the_gate_verdict():
    r = report(Metric.rate("a", 57, 75))
    base = baseline_of(Metric.rate("a", 60, 75))
    md = to_markdown(r, gate.check(r, base), base)
    assert "Gate: FAIL" in md and "REGRESSED s.a" in md
    assert "Gate: PASS" in to_markdown(r, gate.check(r, gate.make_baseline(r)), gate.make_baseline(r))


def test_write_outputs_makes_three_files(tmp_path):
    r = report(Metric.rate("a", 5, 10))
    r["suites"]["s"]["failures"] = [{"suite": "s", "task": "t", "question": "q", "expected": "e", "got": "g", "tier": "regression"}]
    write_outputs(r, tmp_path / "out", to_markdown(r))
    assert {p.name for p in (tmp_path / "out").iterdir()} == {"report.json", "report.md", "failures.jsonl"}
    lines = (tmp_path / "out" / "failures.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["question"] == "q"


# --- the committed baseline --------------------------------------------------

def test_the_committed_baseline_is_well_formed():
    base = gate.load_baseline()
    if base is None:
        pytest.skip("no baseline committed yet")
    assert base["version"] == 1 and {"quick", "full"} <= set(base)
    for mode in ("quick", "full"):
        assert base[mode], f"empty {mode} baseline"
        for key, entry in base[mode].items():
            assert set(entry) == {"value", "better", "tolerance", "tier"}, key
            assert entry["better"] in {"higher", "lower"} and entry["tier"] in {"regression", "capability"}, key
            assert entry["tolerance"] >= 0, key
            assert key.split(".")[0] in {"planner", "outcome", "compound", "probes", "robustness", "calibration",
                                         "verifier", "ablation", "trajectory"}, key
    quick_only = set(base["full"]) - set(base["quick"])
    assert all(k.startswith("ablation.") for k in quick_only)           # full adds the ablation suite and nothing else
