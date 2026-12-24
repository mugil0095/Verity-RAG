"""
Tests for llm_demo.py: which models the app offers, and the spend limits on
the paid ones. No API calls: the providers are replaced with fakes that
report token counts the way the real ones do.
"""
import threading
from datetime import datetime, timedelta, timezone

import pytest

from verityrag import llm_demo
from verityrag.llm_demo import SESSION_KEY, SpendGuard, available_models, guarded_complete_fn
from verityrag.llm_providers import BudgetExceededError, QuotaExhaustedError


def ids(environ):
    return [m.id for m in available_models(environ)]


# ------------------------------------------------------------ which models

def test_no_key_means_no_comparison():
    assert ids({}) == []


def test_a_gemini_key_alone_offers_only_the_free_model():
    assert ids({"GEMINI_API_KEY": "k"}) == ["gemini-3.8-flash"]
    assert ids({"GOOGLE_API_KEY": "k"}) == ["gemini-3.8-flash"]


def test_keys_alone_do_not_expose_a_paid_model():
    assert ids({"GEMINI_API_KEY": "g", "ANTHROPIC_API_KEY": "a"}) == ["gemini-3.8-flash"]


def test_paid_models_need_the_operator_to_name_them_and_the_vendor_key_to_exist():
    env = {"GEMINI_API_KEY": "g", "ANTHROPIC_API_KEY": "a",
           "VERITYRAG_PAID_MODELS": "claude-opus-5-6, gemini-4-argon ,claude-sonnet-5-6,claude-opus-5-6"}
    assert ids(env) == ["gemini-3.8-flash", "claude-opus-5-6", "gemini-4-argon", "claude-sonnet-5-6"]
    # Claude key only: the Claude model is offered, the Gemini ones are not
    assert ids({"ANTHROPIC_API_KEY": "a", "VERITYRAG_PAID_MODELS": "claude-opus-5-6,gemini-4-argon"}) == ["claude-opus-5-6"]


def test_ids_outside_the_catalog_are_ignored_not_guessed_at():
    env = {"GEMINI_API_KEY": "g", "ANTHROPIC_API_KEY": "a", "VERITYRAG_PAID_MODELS": "gpt-5,claude-next-9,"}
    assert ids(env) == ["gemini-3.8-flash"]


# ------------------------------------------------------------- the guard

class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 24, 23, 59, tzinfo=timezone.utc)

    def __call__(self):
        return self.now


def test_daily_limit_blocks_everyone_and_resets_at_utc_midnight():
    clock = Clock()
    guard = SpendGuard(daily_usd=1.0, session_usd=10.0, clock=clock)
    guard.check(0.0)
    guard.record(0.6)
    guard.check(0.0)  # still under
    guard.record(0.5)
    with pytest.raises(BudgetExceededError, match=r"today \(\$1.00\)") as exc:
        guard.check(0.0)
    assert isinstance(exc.value, QuotaExhaustedError)  # what the eval and the app already stop on
    clock.now += timedelta(minutes=2)  # 00:01 UTC the next day
    guard.check(0.0)
    assert guard.spent_today == 0.0


def test_session_allowance_is_separate_from_the_daily_total():
    guard = SpendGuard(daily_usd=100.0, session_usd=0.15)
    guard.check(0.14)
    with pytest.raises(BudgetExceededError, match=r"allowance"):
        guard.check(0.15)


def test_a_limit_of_zero_turns_paid_calls_off():
    with pytest.raises(BudgetExceededError):
        SpendGuard(daily_usd=0.0).check(0.0)
    with pytest.raises(BudgetExceededError):
        SpendGuard(session_usd=0.0).check(0.0)


def test_limits_come_from_the_environment_and_bad_values_fall_back_to_the_defaults():
    g = SpendGuard.from_env({"VERITYRAG_DAILY_USD": "2.5", "VERITYRAG_SESSION_USD": "0.4"})
    assert (g.daily_usd, g.session_usd) == (2.5, 0.4)
    g = SpendGuard.from_env({"VERITYRAG_DAILY_USD": "lots", "VERITYRAG_SESSION_USD": "-1"})
    assert (g.daily_usd, g.session_usd) == (llm_demo.DEFAULT_DAILY_USD, llm_demo.DEFAULT_SESSION_USD)
    g = SpendGuard.from_env({})
    assert (g.daily_usd, g.session_usd) == (1.00, 0.15)


def test_the_shared_total_survives_concurrent_sessions():
    guard = SpendGuard(daily_usd=1e9)
    threads = [threading.Thread(target=lambda: [guard.record(0.001) for _ in range(500)]) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert guard.spent_today == pytest.approx(4.0)


# ------------------------------------------------------ guarded complete_fn

def fake_provider(tokens_in=10_000, tokens_out=5_000, text="an answer", calls=None, error=None):
    def call(prompt, meta=None):
        if calls is not None:
            calls.append(prompt)
        if error is not None:
            raise error
        if meta is not None and tokens_in is not None:
            meta["usage"] = {"input_tokens": tokens_in, "output_tokens": tokens_out}
        return text
    return call


def test_a_paid_call_is_checked_first_then_booked_from_the_billed_tokens(monkeypatch):
    monkeypatch.setattr(llm_demo, "complete_fn_for", lambda model: fake_provider())
    guard, session = SpendGuard(daily_usd=1.0, session_usd=0.5), {}
    assert guarded_complete_fn("claude-sonnet-5-6", guard, session)("q") == "an answer"
    cost = (10_000 * 2 + 5_000 * 10) / 1e6  # Sonnet 5.6: $2 in, $10 out per million
    assert guard.spent_today == pytest.approx(cost)
    assert session[SESSION_KEY] == pytest.approx(cost)


def test_the_session_allowance_stops_the_next_call_before_it_reaches_the_api(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_demo, "complete_fn_for", lambda model: fake_provider(calls=calls))
    guard, session = SpendGuard(daily_usd=100.0, session_usd=0.05), {}
    complete = guarded_complete_fn("claude-sonnet-5-6", guard, session)
    complete("first")  # costs $0.07, over the $0.05 allowance, but the check came first
    with pytest.raises(BudgetExceededError):
        complete("second")
    assert calls == ["first"]


def test_the_free_model_is_neither_checked_nor_counted(monkeypatch):
    monkeypatch.setattr(llm_demo, "complete_fn_for", lambda model: fake_provider())
    guard, session = SpendGuard(daily_usd=0.0, session_usd=0.0), {}  # paid calls are off
    assert guarded_complete_fn("gemini-3.8-flash", guard, session)("q") == "an answer"
    assert guard.spent_today == 0.0 and SESSION_KEY not in session


def test_a_missing_token_count_is_booked_high_not_as_free(monkeypatch):
    monkeypatch.setattr(llm_demo, "complete_fn_for", lambda model: fake_provider(tokens_in=None))
    guard, session = SpendGuard(), {}
    guarded_complete_fn("claude-sonnet-5-6", guard, session)("q")
    assert guard.spent_today == pytest.approx((2_000 * 2 + 4_000 * 10) / 1e6)


def test_a_call_that_raised_books_nothing(monkeypatch):
    monkeypatch.setattr(llm_demo, "complete_fn_for", lambda model: fake_provider(error=RuntimeError("503")))
    guard, session = SpendGuard(), {}
    with pytest.raises(RuntimeError, match="503"):
        guarded_complete_fn("claude-opus-5-6", guard, session)("q")
    assert guard.spent_today == 0.0 and SESSION_KEY not in session
