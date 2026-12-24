"""
The app's real-LLM comparison: which models a visitor can pick, and what
they can spend.

gemini-3.8-flash is offered whenever a Gemini key is configured (with a
free-tier key it costs nothing, so it is never counted against a limit). A
paid model is offered only when the operator names it in
VERITYRAG_PAID_MODELS (comma-separated MODEL_CATALOG IDs) AND the matching
key is set (GEMINI_API_KEY, ANTHROPIC_API_KEY). A visitor can never reach a
model that is not on that list; with the variable unset, the app behaves as
it did before paid tiers existed.

Paid calls are limited twice:
  * a daily total shared by every visitor, reset at 00:00 UTC
    (VERITYRAG_DAILY_USD, default $1.00) -- the limit that matters;
  * a per-session allowance (VERITYRAG_SESSION_USD, default $0.15) -- a
    courtesy, since a page refresh starts a new session.
Both are checked before a call and booked after it from the provider's own
token counts (thinking included), so a call can overshoot by its own cost,
and N visitors calling at once by N calls. The daily total lives in this
process's memory and starts over when the host restarts the app, so also
set a spend limit in the vendor's console (console.anthropic.com, Google
AI Studio): that one cannot be bypassed from here.
"""
from __future__ import annotations

import os
import threading
from datetime import datetime, timezone
from typing import Callable, Mapping, MutableMapping

from .llm_providers import (
    DEFAULT_GEMINI_MODEL,
    MODEL_CATALOG,
    BudgetExceededError,
    ModelInfo,
    complete_fn_for,
    estimate_cost_usd,
)

DEFAULT_DAILY_USD = 1.00
DEFAULT_SESSION_USD = 0.15
SESSION_KEY = "paid_spent"
# What a call is booked at when the API reports no token counts: set high on
# purpose, so a missing count can never read as a free call.
_FALLBACK_TOKENS = (2_000, 4_000)


def available_models(environ: Mapping[str, str] = os.environ) -> list[ModelInfo]:
    """The models a visitor may pick, free one first. Empty when no key is set."""
    has_key = {
        "google": bool(environ.get("GEMINI_API_KEY") or environ.get("GOOGLE_API_KEY")),
        "anthropic": bool(environ.get("ANTHROPIC_API_KEY")),
    }
    named = [m.strip() for m in environ.get("VERITYRAG_PAID_MODELS", "").split(",") if m.strip()]
    models = []
    for model_id in dict.fromkeys([DEFAULT_GEMINI_MODEL, *named]):
        info = MODEL_CATALOG.get(model_id)  # an ID that is not in the catalog is ignored, never guessed at
        if info is not None and has_key[info.vendor]:
            models.append(info)
    return models


def _positive_float(raw: str | None, default: float) -> float:
    try:
        value = float(raw) if raw not in (None, "") else default
    except ValueError:
        return default
    return value if value >= 0 else default


class SpendGuard:
    """Daily and per-session dollar limits for paid models. Thread-safe: every
    visitor's session runs in its own thread against one shared guard.
    `clock` returns the current datetime (UTC); tests pass a fake."""

    def __init__(self, daily_usd: float = DEFAULT_DAILY_USD, session_usd: float = DEFAULT_SESSION_USD,
                 clock: Callable[[], datetime] | None = None):
        self.daily_usd = daily_usd
        self.session_usd = session_usd
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._day = self._clock().date()
        self._spent_today = 0.0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ,
                 clock: Callable[[], datetime] | None = None) -> "SpendGuard":
        return cls(_positive_float(environ.get("VERITYRAG_DAILY_USD"), DEFAULT_DAILY_USD),
                   _positive_float(environ.get("VERITYRAG_SESSION_USD"), DEFAULT_SESSION_USD), clock)

    def _roll_day(self) -> None:  # callers hold the lock
        today = self._clock().date()
        if today != self._day:
            self._day, self._spent_today = today, 0.0

    @property
    def spent_today(self) -> float:
        with self._lock:
            self._roll_day()
            return self._spent_today

    def check(self, session_spent: float = 0.0) -> None:
        """Raises BudgetExceededError (its message is written for a visitor)
        when today's total or this session's allowance is used up. A limit
        of 0 turns paid calls off."""
        with self._lock:
            self._roll_day()
            if self._spent_today >= self.daily_usd:
                raise BudgetExceededError(
                    f"The demo's budget for paid models today (${self.daily_usd:.2f}) is used up. "
                    f"It resets at 00:00 UTC; the free model is still available.")
            if session_spent >= self.session_usd:
                raise BudgetExceededError(
                    f"This session has used its ${self.session_usd:.2f} allowance for paid models. "
                    f"Pick the free model, or come back tomorrow.")

    def record(self, usd: float) -> None:
        with self._lock:
            self._roll_day()
            self._spent_today += usd


def guarded_complete_fn(model: str, guard: SpendGuard, session: MutableMapping) -> Callable[[str], str]:
    """complete_fn(prompt) for a catalog model that checks `guard` before a
    paid call and books the call's cost after it. `session` is any mutable
    mapping that keeps this visitor's running total (st.session_state)."""
    info = MODEL_CATALOG[model]
    call = complete_fn_for(model)

    def complete(prompt: str) -> str:
        if info.free_tier:
            return call(prompt)
        guard.check(session.get(SESSION_KEY, 0.0))
        meta: dict = {}
        text = call(prompt, meta=meta)  # a call that raised was not billed
        usage = meta.get("usage") or {}
        cost = estimate_cost_usd(model, usage.get("input_tokens", _FALLBACK_TOKENS[0]),
                                 usage.get("output_tokens", _FALLBACK_TOKENS[1]))
        guard.record(cost)
        session[SESSION_KEY] = session.get(SESSION_KEY, 0.0) + cost
        return text

    return complete
