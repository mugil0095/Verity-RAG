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
    # phrasings Claude and Gemini 4 use that the first Gemini Flash run never showed
    "I cannot answer this question from the provided evidence.",
    "I don't have enough information in these passages to say.",
])
def test_is_refusal_catches_the_phrasings_seen_in_practice(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", [
    "Based on the provided evidence, the FSO Car Factory was established in 1951 [d101::c0].",
    "Based on the provided evidence, Luther said this in his **Commentary on Genesis**.",
    "Victoria has a highly diversified economy.",
    "Cats cannot see in total darkness, according to the passage.",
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


# ------------------------------------------------ paid models: cost, cap, errors

def metered(tokens_in, tokens_out, text=None):
    """A fake model that reports billed tokens, like the real providers do."""
    def call(prompt, meta):
        meta["usage"] = {"input_tokens": tokens_in, "output_tokens": tokens_out}
        meta["model_version"] = "claude-sonnet-5-6"
        return text or honest(prompt, meta)
    return call


def test_cache_records_billed_tokens_and_separates_this_run_from_cached_replies(tmp_path):
    fn = metered(1000, 400)
    first = CachedCompleter("claude-sonnet-5-6", fn, tmp_path)
    first("p1"), first("p2")
    assert (first.spend_live.input_tokens, first.spend_live.output_tokens) == (2000, 800)
    assert first.cost_usd(first.spend_live) == pytest.approx((2000 * 2 + 800 * 10) / 1e6)

    second = CachedCompleter("claude-sonnet-5-6", fn, tmp_path)  # next day, same cache files
    second("p1"), second("p2")
    assert second.api_calls == 0 and second.spend_live.input_tokens == 0
    assert (second.spend_total.input_tokens, second.spend_total.output_tokens) == (2000, 800)


def test_replies_cached_without_usage_are_counted_as_unmetered_not_free(tmp_path):
    CachedCompleter("claude-sonnet-5-6", lambda p, meta: "an answer", tmp_path)("p")
    again = CachedCompleter("claude-sonnet-5-6", lambda p, meta: "an answer", tmp_path)
    again("p")
    assert again.spend_total.unmetered == 1 and again.spend_total.input_tokens == 0


def test_an_empty_reply_is_billed_even_though_it_is_not_cached(tmp_path):
    c = CachedCompleter("claude-sonnet-5-6", metered(1000, 8192, text=" "), tmp_path)
    c("p"), c("p")
    assert c.api_calls == 2 and c.spend_live.output_tokens == 2 * 8192


def test_budget_cap_stops_one_model_cleanly_and_a_higher_cap_resumes_from_the_cache(setup, tmp_path):
    one_dollar_a_call = metered(500_000, 0)  # claude-sonnet-5-6 input is $2 per million
    day1 = {"claude-sonnet-5-6": CachedCompleter("claude-sonnet-5-6", one_dollar_a_call, tmp_path / "c", max_usd=2.5)}
    r1 = run_hallucination_eval(day1, n=4, setup=setup, verbose=False)
    m = r1["models"]["claude-sonnet-5-6"]
    assert m["status"] == "budget_cap" and m["completed"] == 3 and m["api_calls"] == 3
    assert "$2.50 cap" in m["note"]
    assert m["spend_this_run"]["cost_usd"] == pytest.approx(3.0)  # the cap is checked before a call, so it can overshoot

    day2 = {"claude-sonnet-5-6": CachedCompleter("claude-sonnet-5-6", one_dollar_a_call, tmp_path / "c", max_usd=100)}
    r2 = run_hallucination_eval(day2, n=4, setup=setup, verbose=False)
    m2 = r2["models"]["claude-sonnet-5-6"]
    assert m2["status"] == "complete" and m2["completed"] == 8
    assert m2["api_calls"] == 5 and m2["cache_hits"] == 3  # only the unfinished 5 were paid for
    assert m2["spend_this_run"]["cost_usd"] == pytest.approx(5.0)
    assert m2["spend_all_replies"]["cost_usd"] == pytest.approx(8.0)


def test_cap_of_zero_or_none_means_no_cap(setup, tmp_path):
    for cap in (None, 0):
        c = CachedCompleter("claude-sonnet-5-6", metered(500_000, 0), tmp_path / f"c{cap}", max_usd=cap)
        r = run_hallucination_eval({"claude-sonnet-5-6": c}, n=2, setup=setup, verbose=False)
        assert r["models"]["claude-sonnet-5-6"]["status"] == "complete"


def test_a_model_that_errors_does_not_lose_the_other_models_results(setup, tmp_path):
    def rejected(prompt, meta):
        raise RuntimeError("Model 'claude-opus-5-6' was rejected by the Anthropic API (404).\nOriginal error: ...")

    report = run_hallucination_eval(
        completers(tmp_path, **{"claude-opus-5-6": rejected, "honest": honest}), n=2, setup=setup, verbose=False)
    broken, fine = report["models"]["claude-opus-5-6"], report["models"]["honest"]
    assert broken["status"] == "error" and broken["completed"] == 0
    assert broken["note"] == "RuntimeError: Model 'claude-opus-5-6' was rejected by the Anthropic API (404)."
    assert fine["status"] == "complete" and fine["completed"] == 4
    assert report["common_set"] == {"answerable": 2, "unanswerable": 2}  # the dead model did not empty it
    assert fine["summary_common_set"]["unanswerable"]["n"] == 2


def test_report_prices_catalog_models_and_flags_empty_replies(setup, tmp_path):
    fns = {"claude-sonnet-5-6": metered(1000, 500), "claude-opus-5-6": metered(1000, 500, text=" ")}
    report = run_hallucination_eval(completers(tmp_path, **fns), n=2, setup=setup, verbose=False)
    text = format_report(report)
    assert "cost of these replies: $0.03" in text      # 4 x (1000 x $2 + 500 x $10) per million
    assert "this run paid $0.03" in text
    assert "4 empty replies are left out" in text
    assert "Paid this run: $0.08" in text and "list price as of 2026-12-24" in text  # $0.028 sonnet + $0.056 opus
    assert report["settings"]["anthropic_effort"] == "medium"
    assert json.loads(json.dumps(report))["models"]["claude-sonnet-5-6"]["spend_this_run"]["input_tokens"] == 4000


def test_report_says_so_when_a_model_has_no_catalog_price(setup, tmp_path):
    text = format_report(run_hallucination_eval(
        completers(tmp_path, **{"claude-next-9": metered(10, 5)}), n=1, setup=setup, verbose=False))
    assert "no catalog price for this model" in text and "Paid this run" not in text


def test_cli_sends_each_model_to_its_own_provider_and_prices_the_run(tmp_path, capsys, monkeypatch):
    from verityrag import hallucination_eval

    routed = []

    def fake_claude(prompt, model, meta):
        routed.append(("anthropic", model))
        meta.update(model_version=model, usage={"input_tokens": 1000, "output_tokens": 500})
        return "The evidence is insufficient to answer."

    def fake_gemini(prompt, model, meta):
        routed.append(("google", model))
        meta.update(model_version=model, usage={"input_tokens": 1000, "output_tokens": 500})
        return "The evidence is insufficient to answer."

    monkeypatch.setattr(hallucination_eval, "anthropic_complete_fn", fake_claude)
    monkeypatch.setattr(hallucination_eval, "gemini_complete_fn", fake_gemini)
    out = tmp_path / "report.json"
    hallucination_eval.main(["--models", "claude-sonnet-5-6", "gemini-4-argon", "--n", "2",
                             "--cache-dir", str(tmp_path / "cache"), "--out", str(out)])

    assert sorted(set(routed)) == [("anthropic", "claude-sonnet-5-6"), ("google", "gemini-4-argon")]
    report = json.loads(out.read_text())
    assert report["models"]["claude-sonnet-5-6"]["max_usd"] == 5.0  # the default per-model cap
    assert report["models"]["claude-sonnet-5-6"]["spend_this_run"]["cost_usd"] == pytest.approx(0.028)  # 4 calls
    assert report["models"]["gemini-4-argon"]["spend_this_run"]["cost_usd"] == pytest.approx(0.056)
    assert "Paid this run: $0.08" in capsys.readouterr().out


def test_cli_passes_max_usd_to_every_model_and_zero_removes_the_cap(tmp_path, monkeypatch):
    from verityrag import hallucination_eval

    monkeypatch.setattr(hallucination_eval, "gemini_complete_fn",
                        lambda prompt, model, meta: "The evidence is insufficient to answer.")
    for flag, expected in (("1.5", 1.5), ("0", None)):
        out = tmp_path / f"r{flag}.json"
        hallucination_eval.main(["--models", "gemini-3.8-flash", "--n", "1", "--max-usd", flag,
                                 "--cache-dir", str(tmp_path / f"c{flag}"), "--out", str(out)])
        assert json.loads(out.read_text())["models"]["gemini-3.8-flash"]["max_usd"] == expected


def test_cli_rejects_a_model_id_it_cannot_route(tmp_path, capsys):
    from verityrag import hallucination_eval
    with pytest.raises(SystemExit) as exc:
        hallucination_eval.main(["--models", "gpt-5", "--cache-dir", str(tmp_path), "--out", str(tmp_path / "r.json")])
    assert exc.value.code == 2
    assert "gpt-5" in capsys.readouterr().err


def test_cli_still_writes_the_report_and_exits_1_when_a_model_errors(tmp_path, capsys, monkeypatch):
    from verityrag import hallucination_eval

    def no_key(prompt, model, meta):
        raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

    monkeypatch.setattr(hallucination_eval, "anthropic_complete_fn", no_key)
    monkeypatch.setattr(hallucination_eval, "gemini_complete_fn",
                        lambda prompt, model, meta: "The evidence is insufficient to answer.")
    out = tmp_path / "report.json"
    with pytest.raises(SystemExit) as exc:
        hallucination_eval.main(["--models", "claude-opus-5-6", "gemini-3.8-flash", "--n", "1",
                                 "--cache-dir", str(tmp_path / "cache"), "--out", str(out)])
    assert exc.value.code == 1
    report = json.loads(out.read_text())
    assert report["models"]["claude-opus-5-6"]["status"] == "error"
    assert report["models"]["gemini-3.8-flash"]["status"] == "complete"
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out
