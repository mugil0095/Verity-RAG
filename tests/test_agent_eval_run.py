"""One real pass over the live pipeline, then the command line around it.

Three suites run for real (planner, probes, trajectory: about 15 seconds,
78 questions through the production entry point). The command-line tests reuse
that report, so they do not build the pipeline again.
"""
import copy
import json

import pytest

from verityrag.agent_eval import runner
from verityrag.agent_eval.suites import BY_NAME, FULL_ONLY, ORDER, SUMMARY


@pytest.fixture(scope="module")
def run():
    return runner.run_suites("quick", only=["planner", "probes", "trajectory"], verbose=False)


def metric(report, suite, name):
    return next(m for m in report["suites"][suite]["metrics"] if m["name"] == name)


def test_the_report_describes_the_run(run):
    report, _ = run
    meta = report["meta"]
    assert meta["mode"] == "quick" and meta["generator"] == "extractive" and meta["embedder"] == "HashingEmbedder"
    assert meta["gate_calibrated"] is True
    assert meta["test_set"] == {"answerable": 75, "unanswerable": 75}
    assert list(report["suites"]) == ["planner", "probes", "trajectory"]


def test_every_transcript_the_probes_produced_keeps_the_trace_rules(run):
    report, _ = run
    assert metric(report, "trajectory", "transcripts_checked")["value"] >= 70
    broken = {m["name"]: m["value"] for m in report["suites"]["trajectory"]["metrics"] if m["name"].startswith("violation")}
    assert broken and not any(broken.values()), broken
    assert report["suites"]["trajectory"]["failures"] == []


def test_edge_inputs_do_not_crash_or_stall(run):
    report, _ = run
    assert metric(report, "probes", "edge.crashes")["value"] == 0
    assert metric(report, "probes", "edge.slow_over_5s")["value"] == 0


def test_every_off_topic_probe_is_valid_against_the_corpus(run):
    report, _ = run
    assert metric(report, "probes", "offtopic.probe_validity")["value"] == 1.0


def test_the_same_question_twice_gives_the_same_transcript(run):
    report, _ = run
    assert metric(report, "trajectory", "replay_identical")["value"] == 1.0


def test_the_documented_planner_behaviour_holds(run):
    report, _ = run
    assert metric(report, "planner", "curated_regression.part_count_accuracy")["value"] == 1.0
    assert metric(report, "planner", "natural_singles.false_split_rate")["value"] == 0.0


def test_the_recorder_kept_the_retrievals_the_production_result_does_not_expose(run):
    _, ctx = run
    probed = ctx.ask("What time is it in Tokyo?")
    assert probed.error is None and probed.result is not None
    assert probed.retrievals and probed.retrievals[0][1].candidates
    assert [s.action for s in probed.retrievals[0][1].trace][0] == "retrieve"


def test_a_crash_is_recorded_and_not_raised(run, monkeypatch):
    _, ctx = run
    built = ctx.default

    def boom(question):
        raise RuntimeError("index offline")

    monkeypatch.setattr(built.setup.pipeline, "query", boom)
    result = ctx.ask("a question nobody asked before the crash test")
    assert result.result is None and result.error == "RuntimeError: index offline"


# --- the command line --------------------------------------------------------

def test_suite_registry_is_consistent():
    assert set(SUMMARY) == set(BY_NAME) == {s.NAME for s in ORDER}
    assert len(ORDER) == 9 and FULL_ONLY == {"ablation"}


def test_list_prints_every_suite(capsys):
    assert runner.main(["--list"]) == 0
    printed = capsys.readouterr().out
    assert all(name in printed for name in BY_NAME)


def test_exit_codes_for_check_and_update(run, tmp_path, monkeypatch):
    report, _ = run
    monkeypatch.setattr(runner, "run_suites", lambda *a, **k: (copy.deepcopy(report), None))
    path, out = tmp_path / "baseline.json", tmp_path / "out"
    args = ["--quick", "--out", str(out), "--baseline", str(path), "--quiet"]

    assert runner.main(args + ["--check"]) == 2                     # nothing to compare with
    assert runner.main(args + ["--update-baseline"]) == 0 and path.exists()
    assert runner.main(args + ["--check"]) == 0                     # a run matches its own baseline

    tampered = json.loads(path.read_text())
    tampered["quick"]["planner.split_recall"].update(value=1.0, tolerance=0.0)
    path.write_text(json.dumps(tampered))
    assert runner.main(args + ["--check"]) == 1
    assert "REGRESSED planner.split_recall" in (out / "report.md").read_text()
    assert {p.name for p in out.iterdir()} == {"report.json", "report.md", "failures.jsonl"}


def test_a_baseline_for_the_other_mode_is_a_missing_baseline(run, tmp_path, monkeypatch):
    report, _ = run
    monkeypatch.setattr(runner, "run_suites", lambda *a, **k: (copy.deepcopy(report), None))
    path = tmp_path / "baseline.json"
    args = ["--quick", "--out", str(tmp_path / "out"), "--baseline", str(path), "--quiet"]
    runner.main(args + ["--update-baseline"])
    stored = json.loads(path.read_text())
    stored["full"] = stored.pop("quick")
    path.write_text(json.dumps(stored))
    assert runner.main(args + ["--check"]) == 2
