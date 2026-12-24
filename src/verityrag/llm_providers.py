"""
Concrete complete_fn implementations for LLMGenerator (generation.py) --
this is the "swap in a real model" step. LLMGenerator's interface is
already provider-agnostic (any Callable[[str], str]); this module supplies
concrete, ready-to-use implementations rather than leaving that as an
exercise. Two are provided:

  anthropic_complete_fn -- calls the real Anthropic API. No free tier
    (a small starter credit only) -- see README "Swapping in a real LLM".

  gemini_complete_fn -- calls Google's Gemini API, which DOES have a real,
    ongoing, no-credit-card-required free tier (confirmed against current
    docs/reporting as of this writing, not assumed -- Google has changed
    these limits multiple times through 2026, so if you hit persistent
    429s, check https://ai.google.dev/gemini-api/docs/rate-limits for the
    current numbers rather than trusting a hardcoded figure here). This is
    the one to reach for if you don't want to spend anything to try real
    LLM generation. Model IDs in this API also go stale fast -- observed
    directly, not hypothetically: the original default here
    (gemini-2.5-flash) returned a 404 "no longer available to new users"
    within days. gemini_complete_fn surfaces the API's own error message on
    a 404, which in practice named the correct replacement directly.

Why this matters for the project's actual thesis: ExtractiveGenerator is
grounded by construction (it can only copy evidence text verbatim), which
is a safe default but means the grounding checker (grounding.py) has never
actually been tested against a REAL hallucination -- only synthetic ones in
unit tests. A real LLM can say something plausible-sounding that isn't in
the evidence even when the evidence is right there in its context window.
Wiring this in is what makes the hallucination-detection story real instead
of structurally guaranteed to pass.

Both are optional dependencies -- not force-imported at module load,
matching how sentence-transformers is handled in embedding.py: only
imported when the specific function you're using is actually called, so
neither adds a hard dependency for users who need only the other (or
neither). Both read their API key from an environment variable -- NEVER
hardcode a key in source or pass one as a literal string anywhere.

MODEL_CATALOG lists the models this project has priced and tested (IDs and
list prices read from the vendors' docs on 2026-12-24 -- both change often,
so treat the numbers as a snapshot and re-check before quoting a cost).
The newest Claude models (Fable 5.2, Opus 5.6, Sonnet 5.6) always think:
thinking cannot be switched off, its tokens are billed as output and count
toward max_tokens, and a response can begin with a thinking block. That is
why anthropic_complete_fn joins the text blocks instead of reading
content[0], and why its default max_tokens is large.
"""
from __future__ import annotations

import functools
import os
import re
import time
from dataclasses import dataclass
from typing import Callable

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-6"
# Thinking tokens count toward max_tokens. A cap this size leaves room for
# medium-effort thinking on a short question; it limits runaway cost, and
# unused headroom is not billed.
DEFAULT_ANTHROPIC_MAX_TOKENS = 8192
DEFAULT_ANTHROPIC_EFFORT = "medium"


class QuotaExhaustedError(RuntimeError):
    """The account cannot pay for more calls to this model: a spent daily
    free-tier quota, no billing, an empty credit balance, or a budget cap.
    Subclasses RuntimeError so existing `except RuntimeError` handlers
    (app.py's LLM comparison) keep working, but lets a batch run
    (hallucination_eval.py) stop one model cleanly and keep the results it
    already has, instead of treating a spent quota like a crash."""


class BudgetExceededError(QuotaExhaustedError):
    """A spend cap set by this project (hallucination_eval's --max-usd, the
    app's SpendGuard) was reached. Not an API error: nothing was refused."""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    vendor: str                  # "anthropic" | "google"
    label: str
    input_usd_per_mtok: float    # list price, USD per million tokens
    output_usd_per_mtok: float   # thinking tokens bill at this rate
    free_tier: bool = False
    price_note: str = ""


PRICES_AS_OF = "2026-12-24"

MODEL_CATALOG: dict[str, ModelInfo] = {m.id: m for m in (
    ModelInfo("claude-fable-5-2", "anthropic", "Claude Fable 5.2", 8.0, 40.0),
    ModelInfo("claude-opus-5-6", "anthropic", "Claude Opus 5.6", 4.0, 20.0,
              price_note="API returns 400 unless 30-day data retention is allowed or the org has ZDR"),
    ModelInfo("claude-sonnet-5-6", "anthropic", "Claude Sonnet 5.6", 2.0, 10.0),
    ModelInfo("gemini-4-argon", "google", "Gemini 4 Argon", 4.0, 20.0,
              price_note="no free tier: needs a billing-enabled key"),
    ModelInfo("gemini-3.8-flash", "google", "Gemini 3.8 Flash", 0.75, 3.75, free_tier=True,
              price_note="intro price, doubles 2027-01-01"),
)}


def vendor_of(model: str) -> str:
    """"anthropic" or "google" for a model ID: from the catalog, else by prefix."""
    info = MODEL_CATALOG.get(model)
    if info is not None:
        return info.vendor
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gemini-"):
        return "google"
    raise ValueError(f"Cannot tell which provider serves {model!r}: expected an ID "
                     f"starting with 'claude-' or 'gemini-'.")


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """List-price cost of a call, or None when the model is not in the catalog.
    `output_tokens` must include thinking tokens (they bill as output)."""
    info = MODEL_CATALOG.get(model)
    if info is None:
        return None
    return (input_tokens * info.input_usd_per_mtok + output_tokens * info.output_usd_per_mtok) / 1_000_000


def complete_fn_for(model: str) -> Callable[..., str]:
    """`complete_fn(prompt, *, meta=None)` bound to `model` and routed to the
    right provider by vendor_of()."""
    fn = anthropic_complete_fn if vendor_of(model) == "anthropic" else gemini_complete_fn
    return functools.partial(fn, model=model)


_SPEND_STOP_PHRASES = ("credit balance", "usage limit", "spend limit")


def _is_spend_stop(message: str) -> bool:
    lowered = message.lower()
    return any(p in lowered for p in _SPEND_STOP_PHRASES)


def anthropic_complete_fn(prompt: str, model: str = DEFAULT_ANTHROPIC_MODEL,
                          max_tokens: int = DEFAULT_ANTHROPIC_MAX_TOKENS,
                          *, effort: str | None = DEFAULT_ANTHROPIC_EFFORT,
                          meta: dict | None = None) -> str:
    """A complete_fn for LLMGenerator that calls the real Anthropic API.

    Usage:
        from verityrag.generation import LLMGenerator
        from verityrag.llm_providers import anthropic_complete_fn
        pipeline = VerityRAGPipeline(generator=LLMGenerator(complete_fn=anthropic_complete_fn))

    Requires `pip install anthropic` and an ANTHROPIC_API_KEY environment
    variable set (get a key at https://console.anthropic.com/). Raises a
    clear, actionable error immediately if either is missing, rather than
    failing confusingly deep inside a query with a generic exception.

    No ongoing free tier -- new accounts get a small starter credit, after
    that it's pay-per-token, billed separately from a claude.ai plan. If
    that's not workable for you right now, see gemini_complete_fn below
    instead, which has a genuine free tier.

    model defaults to claude-sonnet-5-6, the mid tier. Opus 5.6 and Fable
    5.2 are the higher tiers (MODEL_CATALOG has their prices); see
    https://docs.claude.com/en/docs/about-claude/models/overview for the
    current lineup, since IDs change.

    These models always think, and thinking tokens count toward
    `max_tokens`. If thinking uses the whole budget the reply has no text
    block: this returns "" (meta["stop_reason"] == "max_tokens"), and the
    agent abstains, which is the same treatment gemini_complete_fn gives an
    empty reply. `effort` ("low" | "medium" | "high" | "xhigh" | "max", sent
    as output_config.effort) is the knob that controls how much they think;
    pass effort=None for a model that predates the parameter. temperature,
    top_p and top_k are deliberately not sent: the 5.6 models answer 400 to
    them.

    `meta`: pass an empty dict to learn what the API served and what it
    billed -- meta["model_version"] (the response's model ID),
    meta["usage"] ({"input_tokens", "output_tokens"}, thinking included)
    and meta["stop_reason"].

    A spent credit balance or workspace limit raises QuotaExhaustedError
    (waiting will not help); a 404 raises a RuntimeError naming the model.
    """
    try:
        import anthropic
    except ImportError as e:
        raise ImportError(
            "anthropic_complete_fn requires the anthropic package, which "
            "isn't installed. Install it with: pip install anthropic"
        ) from e

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY environment variable is not set. Get a key "
            "at https://console.anthropic.com/ and set it before using "
            "anthropic_complete_fn -- e.g. on macOS/Linux: "
            "`export ANTHROPIC_API_KEY=sk-ant-...`; on Windows PowerShell: "
            '`$env:ANTHROPIC_API_KEY="sk-ant-..."`. Never hardcode the key '
            "in source or commit it -- environment variable only."
        )

    # The SDK retries 429, 5xx and connection errors with backoff (and honours
    # retry-after); its default of 2 is thin for a 150-call run on a new account.
    client = anthropic.Anthropic(max_retries=5)
    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if effort is not None:
        kwargs["output_config"] = {"effort": effort}
    try:
        response = client.messages.create(**kwargs)
    except anthropic.APIStatusError as e:
        status = getattr(e, "status_code", None)
        if status in (400, 402, 403, 429) and _is_spend_stop(str(e)):
            raise QuotaExhaustedError(
                f"The Anthropic account cannot pay for model '{model}' right now "
                f"(credit balance or workspace limit). Add credit or raise the "
                f"limit at https://console.anthropic.com/ -- waiting will not "
                f"help.\n\nOriginal error: {e}"
            ) from e
        if status == 404:
            raise RuntimeError(
                f"Model '{model}' was rejected by the Anthropic API (404). Check "
                f"the ID against https://docs.claude.com/en/docs/about-claude/models/overview"
                f".\n\nOriginal error: {e}"
            ) from e
        raise

    if meta is not None:
        served = getattr(response, "model", None)
        meta["model_version"] = served if isinstance(served, str) else None
        meta["stop_reason"] = getattr(response, "stop_reason", None)
        usage = getattr(response, "usage", None)
        tokens_in = getattr(usage, "input_tokens", None)
        tokens_out = getattr(usage, "output_tokens", None)
        if isinstance(tokens_in, int) and isinstance(tokens_out, int):
            meta["usage"] = {"input_tokens": tokens_in, "output_tokens": tokens_out}
    # Thinking blocks can come first, and a reply can have no text block at all.
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


def gemini_complete_fn(prompt: str, model: str = DEFAULT_GEMINI_MODEL, max_retries: int = 5,
                       *, meta: dict | None = None) -> str:
    """A complete_fn for LLMGenerator that calls the real Google Gemini API
    -- the free option. No credit card required to get started (verified
    against current docs, not assumed).

    Usage:
        from verityrag.generation import LLMGenerator
        from verityrag.llm_providers import gemini_complete_fn
        pipeline = VerityRAGPipeline(generator=LLMGenerator(complete_fn=gemini_complete_fn))

    Requires `pip install google-genai` and a GEMINI_API_KEY environment
    variable set (get a free key at https://aistudio.google.com/apikey --
    no card needed). Raises a clear, actionable error immediately if either
    is missing.

    Free-tier rate limits are real and modest (roughly 10-15 requests/min
    depending on model and date -- Google has revised these multiple times
    through 2026, check https://ai.google.dev/gemini-api/docs/rate-limits
    for the current numbers rather than trusting any specific figure here).
    A full eval.py run makes ~150 sequential calls, which WILL likely hit
    the rate limit partway through -- this function retries with
    exponential backoff on a 429 AND on any 5xx server error (up to
    max_retries times) specifically so a full run doesn't just crash the
    first time that happens. The 5xx case is not hypothetical -- a live
    eval run hit a genuine 503 ("high demand, try again later") on its
    very first query, and crashed immediately, because the retry logic at
    the time only caught ClientError (4xx) and ServerError (5xx) are
    sibling classes in this SDK, neither a subclass of the other. Fixed by
    catching the shared APIError base class instead. If you hit
    max_retries, the run genuinely needs to wait longer between requests
    than backoff alone provides -- that's real free-tier friction, not a
    bug in this function.

    `meta`: pass an empty dict to learn which model the API ACTUALLY served
    (`meta["model_version"]`, copied from the response) and what it billed
    (`meta["usage"]`: input tokens, output tokens with thinking included,
    and `thinking_tokens` on its own). The served model matters because an
    ID can be an alias: Google's pages list gemini-3.6-flash as deprecated
    and auto-routed to gemini-3.8-flash (read 2026-12-24 -- confirm with
    this field rather than trusting it), in which case "comparing 3.6 to
    3.8" would compare a model with itself.

    model defaults to gemini-3.8-flash, the stable Flash model as of this
    writing, and the only one in MODEL_CATALOG with a free tier -- but
    model names in this API genuinely do go stale fast: an earlier default
    (gemini-2.5-flash) stopped being available to new accounts within the
    same week it was set, discovered via a real 404 from the live API, not
    predicted in advance. If you hit a 404 "model no longer available"
    error, see the note on that below -- the API's own error message
    usually names the current replacement directly. gemini-4-argon, the top
    tier, has no free tier: with a free key it raises QuotaExhaustedError.
    These are thinking models (thinking_level defaults to medium and
    cannot be switched off); this function leaves that default alone.
    """
    try:
        from google import genai
        from google.genai import errors as genai_errors
    except ImportError as e:
        raise ImportError(
            "gemini_complete_fn requires the google-genai package, which "
            "isn't installed. Install it with: pip install google-genai"
        ) from e

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. Get a FREE "
            "key (no credit card required) at https://aistudio.google.com/apikey "
            "and set it before using gemini_complete_fn -- e.g. on "
            "macOS/Linux: `export GEMINI_API_KEY=...`; on Windows "
            'PowerShell: `$env:GEMINI_API_KEY="..."`. Never hardcode the '
            "key in source or commit it -- environment variable only."
        )

    client = genai.Client()  # auto-reads GEMINI_API_KEY/GOOGLE_API_KEY from the environment

    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            if meta is not None:
                meta["model_version"] = getattr(response, "model_version", None)
                usage = getattr(response, "usage_metadata", None)
                tokens_in = getattr(usage, "prompt_token_count", None)
                if isinstance(tokens_in, int):
                    visible = getattr(usage, "candidates_token_count", None)
                    thinking = getattr(usage, "thoughts_token_count", None)
                    visible = visible if isinstance(visible, int) else 0
                    thinking = thinking if isinstance(thinking, int) else 0
                    meta["usage"] = {"input_tokens": tokens_in, "output_tokens": visible + thinking,
                                     "thinking_tokens": thinking}
            # `.text` is None when the reply has no answer text: a thinking
            # model that spent its output on thoughts, or a safety block
            # (verified against the SDK's real response type). None would
            # crash the grounding checker downstream; "" scores 0.0 and the
            # agent abstains, which is the right outcome for "no answer".
            return response.text or ""
        except genai_errors.APIError as e:
            # Catch the SHARED base class, not ClientError specifically --
            # a real 503 ("high demand") from a live run showed this gap
            # directly: ServerError (5xx) and ClientError (4xx) are SIBLING
            # classes in this SDK, neither a subclass of the other, so
            # catching only ClientError meant a 503 sailed straight through
            # uncaught and crashed an entire eval run on the very first
            # query. Catching APIError here covers both and any other
            # subclass this SDK adds later, so this category of gap
            # shouldn't repeat for a different error type next time.
            code = getattr(e, "code", None)
            if code == 404:
                # This API deprecates model IDs often enough that this is a
                # real, expected failure mode, not an edge case -- observed
                # directly: gemini-2.5-flash returned exactly this 404 within
                # days of being set as the default here. Google's error text
                # usually names the current replacement model directly (it
                # did in that case), so surface the FULL original message
                # rather than a bare traceback or a generic wrapper that
                # would hide the one detail that actually tells you what to
                # do next.
                raise RuntimeError(
                    f"Model '{model}' was rejected by the Gemini API (404) -- "
                    f"likely deprecated for new accounts. The API's error "
                    f"message below often names the current replacement "
                    f"directly; pass that as model= next time, or check "
                    f"https://ai.google.dev/gemini-api/docs/models for the "
                    f"current lineup.\n\nOriginal error: {e}"
                ) from e
            if code == 429 and "PerDay" in str(e) and re.search(r"quotaValue['\"]?:\s*['\"]?0(?!\d)", str(e)):
                # A free-tier limit of ZERO is a different problem from a
                # spent daily quota: waiting until midnight changes nothing.
                raise QuotaExhaustedError(
                    f"Model '{model}' has a free-tier quota of 0 for this "
                    f"project -- it is not available without a billing-"
                    f"enabled key. Waiting for the daily reset will not "
                    f"help.\n\nOriginal error: {e}"
                ) from e
            if code == 429 and "PerDay" in str(e):
                # A DAILY quota, not a per-minute rate limit -- confirmed
                # directly from a real 429 in practice: quotaId
                # 'GenerateRequestsPerDayPerProjectPerModel-FreeTier',
                # quotaValue 20. This distinction matters enormously:
                # retrying with backoff (seconds) inside one script run
                # cannot fix a limit that only resets at midnight Pacific
                # time. The original code treated this as a retryable 429
                # and burned all 5 attempts (~62s of backoff) before
                # finally failing anyway -- pure wasted time against a
                # limit no amount of waiting-within-this-run clears. Fail
                # immediately instead, with the actual constraint named.
                raise QuotaExhaustedError(
                    f"Daily free-tier quota exhausted for model '{model}' -- "
                    f"this is a PER-DAY limit (resets at midnight Pacific "
                    f"time), not a per-minute one, so retrying within this "
                    f"run cannot help. Third-party sources report wildly "
                    f"different daily caps for different Gemini models (from "
                    f"~20 to 1,500+), and a brand-new model like this one may "
                    f"start with a much tighter quota than an established one "
                    f"-- check your actual current limit at "
                    f"https://aistudio.google.com/ rather than trusting any "
                    f"number found elsewhere, since it varies by account, "
                    f"region, and model. A '-lite' variant, if one exists for "
                    f"the current model generation, has historically had a "
                    f"materially higher free daily quota than the full model "
                    f"-- worth trying, but verify it against your own account "
                    f"rather than assuming.\n\nOriginal error: {e}"
                ) from e
            # 429 (rate limit) and any 5xx (transient server-side issue,
            # e.g. the 503 "high demand" seen in practice) are both worth
            # retrying with backoff. Any OTHER 4xx (400 bad request, 401/403
            # auth failure, etc.) is typically permanent -- retrying one
            # just burns the whole backoff budget arriving at the same
            # failure, so those still fail immediately, same as 404.
            is_retryable = code == 429 or (isinstance(code, int) and 500 <= code < 600)
            if not is_retryable or attempt == max_retries:
                raise
            time.sleep(delay)
            delay *= 2  # exponential backoff: 2s, 4s, 8s, 16s, 32s

    raise RuntimeError("unreachable")  # loop always returns or raises above