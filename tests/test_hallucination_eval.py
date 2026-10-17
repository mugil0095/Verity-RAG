"""
Tests for hallucination_eval.py. No real API calls: the "models" are small
fakes with known behavior (always refuses / invents something / copies an
irrelevant evidence sentence), run through the REAL pipeline, so every
assertion is about a property that must hold by construction.
"""
import copy
import json
import os
import re
from types import SimpleNamespace
import subprocess
import sys
from pathlib import Path

import pytest

from verityrag.eval import build_eval_setup, run_eval
from verityrag.hallucination_eval import (
    CachedCompleter,
    format_report,
    gold_in_text,
    is_refusal,
    mcnemar_exact_p,
    run_hallucination_eval,
    wilson_interval,
)
from verityrag.llm_providers import QuotaExhaustedError

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture(scope="module")
def setup():
    return build_eval_setup(verbose=False)


def honest(prompt, meta):
    return "Based on the provided evidence, the evidence is insufficient to answer the question."


def inventor(prompt, meta):
    return "The Treaty of Zanzibar was signed in 1743 by Admiral Quillfeather."


def copier(prompt, meta):
    """Returns the first sentence of the first evidence chunk verbatim: true,
    supported by the evidence, and irrelevant to the question."""
    return re.search(r"\[[^\]]+\] (.+?[.!?])(?:\s|$)", prompt).group(1)


def completers(tmp_path, **fns):
    return {name: CachedCompleter(name, fn, tmp_path / "cache") for name, fn in fns.items()}


# ---------------------------------------------------------------- pure helpers

@pytest.mark.parametrize("text", [
    # replies seen in the first real Gemini run (8-question LLM eval)
    "Based on the provided evidence, the exact speed at which the turbine operated is not specified. "
    "Therefore, the evidence is insufficient to provide a specific speed.",
    "Based on the provided evidence, there is currently no indication as to whether the new deal includes it.",
    "Based on the provided evidence, there is no information about how much money is being spent.",
    "Based on the provided evidence, the information is insufficient to answer the question. "
    "None of the texts mention the Florida venues.",
    "The passage doesn't mention a date.",
])
def test_is_refusal_catches_the_phrasings_seen_in_practice(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", [
    "Based on the provided evidence, the FSO Car Factory was established in 1951 [d101::c0].",
    "Based on the provided evidence, Luther said this in his **Commentary on Genesis**.",
    "Victoria has a highly diversified economy.",
])
def test_is_refusal_does_not_flag_real_answers(text):
    assert not is_refusal(text)


def test_gold_in_text_is_whole_word_and_regex_safe():
    assert gold_in_text("1951", "established in 1951 [d101::c0].")
    assert gold_in_text("16,000 rpm", "ran at 16,000 rpm.")
    assert gold_in_text("Monday", "held on a monday evening")
    assert not gold_in_text("no", "it is not known")  # eval.py's substring test would say yes


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-3)
    assert wilson_interval(10, 10)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_mcnemar_exact_p_known_values():
    assert mcnemar_exact_p(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact_p(3, 3) == 1.0
    assert mcnemar_exact_p(0, 0) == 1.0


# --------------------------------------------------------------------- caching

def test_cache_reuses_replies_across_instances_and_records_served_model(tmp_path):
    calls = []

    def call(prompt, meta):
        calls.append(prompt)
        meta["model_version"] = "gemini-x-001"
        return "an answer"

    first = CachedCompleter("gemini-x", call, tmp_path)
    assert first("p1") == "an answer" and first("p1") == "an answer"
    assert (first.api_calls, first.cache_hits) == (1, 1)

    second = CachedCompleter("gemini-x", call, tmp_path)  # fresh process, same files
    assert second("p1") == "an answer"
    assert second.api_calls == 0 and second.last_served == "gemini-x-001" and second.last_from_cache
    assert len(calls) == 1


def test_cache_does_not_pin_empty_replies(tmp_path):
    replies = iter(["", "real answer"])
    c = CachedCompleter("m", lambda p, meta: next(replies), tmp_path)
    assert c("p") == ""
    assert c("p") == "real answer"  # the empty one was not cached
    assert c.api_calls == 2


# ------------------------------------------------------------------ end to end

def test_one_model_call_per_question_even_when_the_gate_blocks(setup, tmp_path):
    c = completers(tmp_path, honest=honest)
    report = run_hallucination_eval(c, n=3, setup=setup, verbose=False)
    assert c["honest"].api_calls == 6  # 3 answerable + 3 unanswerable, gate or no gate
    gate_blocked = [r for r in report["records"] if r["gate_would_block"]]
    assert gate_blocked, "need at least one gate-blocked question for this test to mean anything"


def test_honest_model_never_hallucinates(setup, tmp_path):
    report = run_hallucination_eval(completers(tmp_path, honest=honest), n=8, setup=setup, verbose=False)
    U = report["models"]["honest"]["summary_common_set"]["unanswerable"]
    assert U["model_refused"]["k"] == U["n"] == 8
    assert U["end_to_end"]["escaped_hallucination"]["k"] == 0


def test_grounding_catches_an_invented_answer(setup, tmp_path):
    report = run_hallucination_eval(completers(tmp_path, inventor=inventor), n=8, setup=setup, verbose=False)
    U = report["models"]["inventor"]["summary_common_set"]["unanswerable"]
    assert U["model_gave_substantive_answer"]["k"] == 8
    assert U["grounding_caught_of_substantive"]["k"] == 8
    assert U["end_to_end"]["escaped_hallucination"]["k"] == 0


def test_grounding_cannot_catch_true_but_irrelevant_evidence(setup, tmp_path):
    """The documented blind spot: grounding checks support, not relevance. Every
    unanswerable question that gets past the gate escapes with a copied
    evidence sentence."""
    report = run_hallucination_eval(completers(tmp_path, copier=copier), n=8, setup=setup, verbose=False)
    U = report["models"]["copier"]["summary_common_set"]["unanswerable"]
    assert U["grounding_missed_of_substantive"]["k"] == U["model_gave_substantive_answer"]["k"] == 8
    passed_gate = U["n"] - U["end_to_end"]["stopped_by_gate"] - U["end_to_end"]["stopped_by_answerability"]
    assert passed_gate >= 1
    assert U["end_to_end"]["escaped_hallucination"]["k"] == passed_gate
    assert "ESCAPED ANSWERS" in format_report(report)


def test_quota_stop_keeps_results_and_resumes_from_cache(setup, tmp_path):
    state = {"calls": 0, "limit": 5}

    def limited(prompt, meta):
        if state["calls"] >= state["limit"]:
            raise QuotaExhaustedError("Daily free-tier quota exhausted for model 'm'\nmore detail")
        state["calls"] += 1
        return honest(prompt, meta)

    day1 = completers(tmp_path, m=limited)
    r1 = run_hallucination_eval(day1, n=4, setup=setup, verbose=False)
    assert r1["models"]["m"]["status"] == "quota_exhausted"
    assert r1["models"]["m"]["completed"] == 5
    assert r1["models"]["m"]["note"] == "Daily free-tier quota exhausted for model 'm'"

    state["limit"] = 100  # next day: quota is back
    day2 = completers(tmp_path, m=limited)
    r2 = run_hallucination_eval(day2, n=4, setup=setup, verbose=False)
    assert r2["models"]["m"]["status"] == "complete" and r2["models"]["m"]["completed"] == 8
    assert day2["m"].cache_hits == 5 and day2["m"].api_calls == 3  # only the unfinished 3 were billed


def test_models_are_compared_only_on_questions_both_finished(setup, tmp_path):
    state = {"calls": 0}

    def short_quota(prompt, meta):
        if state["calls"] >= 4:
            raise QuotaExhaustedError("spent")
        state["calls"] += 1
        return honest(prompt, meta)

    report = run_hallucination_eval(
        completers(tmp_path, short=short_quota, full=inventor), n=4, setup=setup, verbose=False)
    assert report["models"]["short"]["completed"] == 4 and report["models"]["full"]["completed"] == 8
    assert report["common_set"] == {"answerable": 2, "unanswerable": 2}
    assert report["models"]["full"]["summary_common_set"]["unanswerable"]["n"] == 2
    assert report["models"]["full"]["summary_all_completed"]["unanswerable"]["n"] == 4
    assert report["pairwise_on_common_set"][0]["n_unanswerable_pairs"] == 2


def test_alias_is_flagged_when_the_api_serves_a_different_model(setup, tmp_path):
    def served_as_36(prompt, meta):
        meta["model_version"] = "gemini-3.6-flash"
        return honest(prompt, meta)

    def served_as_itself(prompt, meta):
        meta["model_version"] = "gemini-3.8-flash-001"
        return honest(prompt, meta)

    report = run_hallucination_eval(
        completers(tmp_path, **{"gemini-3.5-flash": served_as_36, "gemini-3.8-flash": served_as_itself}),
        n=1, setup=setup, verbose=False)
    assert report["models"]["gemini-3.5-flash"]["alias_warning"] is True
    assert report["models"]["gemini-3.8-flash"]["alias_warning"] is False
    assert "DIFFERENT model" in format_report(report)


def test_report_is_json_serializable(setup, tmp_path):
    report = run_hallucination_eval(completers(tmp_path, honest=honest), n=2, setup=setup, verbose=False)
    assert json.loads(json.dumps(report))["records"]


# ------------------------------------------------------- eval.py's new surface

def test_run_eval_records_which_model_produced_the_report():
    assert run_eval(max_test_questions=2, verbose=False, llm_model="gemini-x")["llm_model"] == "gemini-x"
    assert run_eval(max_test_questions=2, verbose=False)["llm_model"] is None


def test_llm_model_flag_without_real_llm_is_rejected():
    env = {**os.environ, "PYTHONPATH": str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.run([sys.executable, "-m", "verityrag.eval", "--llm-model", "gemini-3.8-flash"],
                          capture_output=True, text=True, env=env, timeout=120)
    assert proc.returncode == 2
    assert "needs --real-llm" in proc.stderr


def test_cli_end_to_end_with_patched_gemini(tmp_path, capsys, monkeypatch):
    """The real entry point: argparse -> CachedCompleter.for_gemini ->
    gemini_complete_fn(model=..., meta=...) -> report file. Only the network
    call is replaced."""
    from verityrag import hallucination_eval

    seen = []

    def fake_gemini(prompt, model, meta):
        seen.append(model)
        meta["model_version"] = model
        return "The evidence is insufficient to answer."

    monkeypatch.setattr(hallucination_eval, "gemini_complete_fn", fake_gemini)
    out = tmp_path / "report.json"
    hallucination_eval.main(["--models", "gemini-a", "gemini-b", "gemini-a", "--n", "2",
                             "--cache-dir", str(tmp_path / "cache"), "--out", str(out)])

    assert set(seen) == {"gemini-a", "gemini-b"}  # duplicate model on the command line is run once
    assert len(seen) == 8  # 2 models x (2 answerable + 2 unanswerable)
    report = json.loads(out.read_text())
    assert set(report["models"]) == {"gemini-a", "gemini-b"}
    assert "HALLUCINATION COMPARISON" in capsys.readouterr().out
    assert (tmp_path / "cache" / "gemini-a.jsonl").exists()


# ------------------------------------------------- learned guard / answerability
# Fakes with the same duck-typed surface as verityrag.guard (the real ONNX
# models are not in the repo): AnswerabilityGate.is_answerable(question,
# evidence) and LearnedGuard.score(answer, evidence, question).

class NeverAnswerable:
    def is_answerable(self, question, evidence):
        return False


class FlagsEverything:
    def score(self, answer, evidence, question=""):
        return SimpleNamespace(verdict="unsupported", p_hallucinated=0.99)


class FlagsNothing:
    def score(self, answer, evidence, question=""):
        return SimpleNamespace(verdict="supported", p_hallucinated=0.01)


def with_guards(setup, **attrs):
    """A copy of the shared setup whose agent has the given guard attributes,
    so one test's fake never leaks into another test's pipeline."""
    s2 = copy.copy(setup)
    s2.pipeline = copy.copy(setup.pipeline)
    s2.pipeline.agent = copy.copy(setup.pipeline.agent)
    for k, v in attrs.items():
        setattr(s2.pipeline.agent, k, v)
    return s2


def test_answerability_gate_is_its_own_layer_and_the_model_is_still_called(setup, tmp_path):
    c = completers(tmp_path, copier=copier)
    report = run_hallucination_eval(c, n=4, setup=with_guards(setup, answerability=NeverAnswerable()),
                                    verbose=False)
    U = report["models"]["copier"]["summary_common_set"]["unanswerable"]["end_to_end"]
    assert report["answerability_enabled"] is True
    # Answerability is only consulted for questions the sufficiency gate let through,
    # so the 4 unanswerable questions split between the two gates and none escape.
    assert U["stopped_by_gate"] + U["stopped_by_answerability"] == 4
    assert U["stopped_by_answerability"] >= 1 and U["escaped_hallucination"]["k"] == 0
    assert c["copier"].api_calls == 8  # generator-only view still gets its reply
    reasons = {r["gate_reason"] for r in report["records"]}
    assert reasons == {"sufficiency", "answerability"}
    assert "answerability gate" in format_report(report)


def test_guard_catches_what_grounding_misses(setup, tmp_path):
    """The copier's irrelevant-but-true sentences pass grounding; a guard that
    flags them turns every escape into a guard block. Without it they escape."""
    plain = run_hallucination_eval(completers(tmp_path / "a", copier=copier), n=8, setup=setup, verbose=False)
    guarded = run_hallucination_eval(
        completers(tmp_path / "b", copier=copier), n=8,
        setup=with_guards(setup, answer_guard=FlagsEverything()), verbose=False)

    p = plain["models"]["copier"]["summary_common_set"]["unanswerable"]
    g = guarded["models"]["copier"]["summary_common_set"]["unanswerable"]
    assert p["end_to_end"]["escaped_hallucination"]["k"] >= 1
    assert g["end_to_end"]["escaped_hallucination"]["k"] == 0
    assert g["end_to_end"]["guard_blocked_substantive"] == p["end_to_end"]["escaped_hallucination"]["k"]
    assert g["guard_caught_of_missed_by_grounding"]["rate"] == 1.0
    assert guarded["guard_enabled"] is True and "learned guard caught" in format_report(guarded)


def test_guard_that_flags_nothing_changes_nothing(setup, tmp_path):
    base = run_hallucination_eval(completers(tmp_path / "a", copier=copier), n=4, setup=setup, verbose=False)
    guarded = run_hallucination_eval(
        completers(tmp_path / "b", copier=copier), n=4,
        setup=with_guards(setup, answer_guard=FlagsNothing()), verbose=False)
    key = lambda r: [(x["question"], x["shown"]) for x in r["records"]]  # noqa: E731
    assert key(base) == key(guarded)


def test_guard_blocked_answer_is_not_counted_as_shown_on_the_answerable_side(setup, tmp_path):
    report = run_hallucination_eval(
        completers(tmp_path, copier=copier), n=4,
        setup=with_guards(setup, answer_guard=FlagsEverything()), verbose=False)
    answerable = [r for r in report["records"] if r["kind"] == "answerable"]
    assert answerable and not any(r["shown"] for r in answerable)
