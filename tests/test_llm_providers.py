"""
Tests for llm_providers.py: anthropic_complete_fn and gemini_complete_fn.
Mocked throughout -- never makes a real API call or requires a real API
key, same principle as test_sentence_embedder.py mocking the
sentence-transformers model instead of downloading a real one for
fast/offline/deterministic tests. test_sentence_embedder_live.py is the
pattern for a SEPARATE, explicitly-opt-in live test if one is ever wanted
here too -- not added in this pass: Anthropic's would need a real paid
call every run (a real cost this project's existing live tests don't
have), and Gemini's free tier, while real, is rate-limited enough that a
live test could flake in CI for reasons unrelated to code correctness.
"""
from unittest.mock import MagicMock, patch

import pytest

from verityrag import llm_providers
from verityrag.llm_providers import (
    DEFAULT_ANTHROPIC_MAX_TOKENS,
    MODEL_CATALOG,
    QuotaExhaustedError,
    anthropic_complete_fn,
    complete_fn_for,
    estimate_cost_usd,
    gemini_complete_fn,
    vendor_of,
)


# ---- anthropic_complete_fn ----
# Responses are built from the SDK's REAL types (not MagicMocks, which would
# happily invent a .text): the always-on-thinking models put a thinking block
# before the text, and that shape is what this code has to survive.

def _text(text):
    from anthropic.types import TextBlock
    return TextBlock(type="text", text=text, citations=None)


def _thinking():
    from anthropic.types import ThinkingBlock
    return ThinkingBlock(type="thinking", thinking="", signature="sig")


def _message(*blocks, model="claude-sonnet-5-6", stop_reason="end_turn", tokens=(100, 20)):
    from anthropic.types import Message, Usage
    return Message(id="msg_test", type="message", role="assistant", model=model, content=list(blocks),
                   stop_reason=stop_reason, stop_sequence=None,
                   usage=Usage(input_tokens=tokens[0], output_tokens=tokens[1]))


def _client(response=None, error=None):
    client = MagicMock()
    if error is not None:
        client.messages.create.side_effect = error
    else:
        client.messages.create.return_value = response
    return client


def _api_error(error_cls, status, message):
    import httpx
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request, json={"type": "error", "error": {"message": message}})
    return error_cls(message, response=response, body={"error": {"message": message}})


@pytest.fixture
def anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-test-key")


def test_raises_clear_error_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        anthropic_complete_fn("What is the capital of France?")


def test_calls_sdk_with_expected_arguments_and_returns_text(anthropic_key):
    client = _client(_message(_text("Paris is the capital of France.")))

    with patch("anthropic.Anthropic", return_value=client) as anthropic_cls:
        result = anthropic_complete_fn("What is the capital of France?", model="claude-opus-5-6", max_tokens=256)

    anthropic_cls.assert_called_once_with(max_retries=5)  # no key passed: the SDK reads the env var itself
    # No temperature/top_p/top_k: the 5.6 models answer 400 to them.
    client.messages.create.assert_called_once_with(
        model="claude-opus-5-6",
        max_tokens=256,
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        output_config={"effort": "medium"},
    )
    assert result == "Paris is the capital of France."


def test_default_model_is_sonnet_5_6_with_room_for_thinking(anthropic_key):
    client = _client(_message(_text("answer")))
    with patch("anthropic.Anthropic", return_value=client):
        anthropic_complete_fn("a prompt")  # no model= passed -- should use the default

    called = client.messages.create.call_args.kwargs
    assert called["model"] == "claude-sonnet-5-6"
    assert called["max_tokens"] == DEFAULT_ANTHROPIC_MAX_TOKENS >= 4096


def test_effort_is_passed_through_and_none_omits_it(anthropic_key):
    client = _client(_message(_text("answer")))
    with patch("anthropic.Anthropic", return_value=client):
        anthropic_complete_fn("p", effort="high")
        assert client.messages.create.call_args.kwargs["output_config"] == {"effort": "high"}
        anthropic_complete_fn("p", effort=None)
        assert "output_config" not in client.messages.create.call_args.kwargs


def test_reply_that_starts_with_a_thinking_block_still_returns_the_text(anthropic_key):
    """content[0].text -- what this function used to read -- raises
    AttributeError on a thinking block."""
    client = _client(_message(_thinking(), _text("Smiljan."), _text(" In 1856.")))
    with patch("anthropic.Anthropic", return_value=client):
        assert anthropic_complete_fn("Where was Tesla born?") == "Smiljan. In 1856."


def test_thinking_that_uses_the_whole_budget_returns_empty_and_says_why(anthropic_key):
    client = _client(_message(_thinking(), stop_reason="max_tokens", tokens=(900, 256)))
    meta: dict = {}
    with patch("anthropic.Anthropic", return_value=client):
        assert anthropic_complete_fn("p", max_tokens=256, meta=meta) == ""
    assert meta["stop_reason"] == "max_tokens"
    assert meta["usage"] == {"input_tokens": 900, "output_tokens": 256}  # still billed


def test_meta_reports_the_served_model_and_billed_tokens(anthropic_key):
    client = _client(_message(_text("ok"), model="claude-opus-5-6", tokens=(1200, 340)))
    meta: dict = {}
    with patch("anthropic.Anthropic", return_value=client):
        anthropic_complete_fn("p", model="claude-opus-5-6", meta=meta)
    assert meta == {"model_version": "claude-opus-5-6", "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1200, "output_tokens": 340}}


def test_empty_credit_balance_is_a_quota_stop_not_a_crash(anthropic_key):
    import anthropic
    error = _api_error(anthropic.BadRequestError, 400,
                       "Your credit balance is too low to access the Anthropic API.")
    with patch("anthropic.Anthropic", return_value=_client(error=error)):
        with pytest.raises(QuotaExhaustedError, match="console.anthropic.com") as exc:
            anthropic_complete_fn("p", model="claude-opus-5-6")
    assert isinstance(exc.value, RuntimeError)


def test_404_names_the_model_that_was_rejected(anthropic_key):
    import anthropic
    error = _api_error(anthropic.NotFoundError, 404, "model: claude-sonnet-9")
    with patch("anthropic.Anthropic", return_value=_client(error=error)):
        with pytest.raises(RuntimeError, match="claude-sonnet-9") as exc:
            anthropic_complete_fn("p", model="claude-sonnet-9")
    assert not isinstance(exc.value, QuotaExhaustedError)


def test_other_api_errors_pass_through_unchanged(anthropic_key):
    """A 400 about data retention (Opus 5.6) is neither a spent balance nor a
    missing model; hiding it behind a guess would send the user the wrong way."""
    import anthropic
    error = _api_error(anthropic.BadRequestError, 400, "This model requires 30-day data retention")
    with patch("anthropic.Anthropic", return_value=_client(error=error)):
        with pytest.raises(anthropic.BadRequestError, match="data retention"):
            anthropic_complete_fn("p", model="claude-opus-5-6")


def test_integrates_with_llm_generator_end_to_end(anthropic_key):
    """The actual integration point: LLMGenerator (generation.py) calling
    this as its complete_fn, exactly as a real pipeline would use it."""
    from verityrag.generation import LLMGenerator

    client = _client(_message(_thinking(), _text("Nikola Tesla was born in Smiljan.")))

    class FakeEvidence:
        def __init__(self, chunk_id, text):
            self.chunk_id = chunk_id
            self.text = text

    with patch("anthropic.Anthropic", return_value=client):
        generator = LLMGenerator(complete_fn=anthropic_complete_fn)
        result = generator.generate(
            "Where was Tesla born?",
            [FakeEvidence("c1", "Nikola Tesla was born in Smiljan in 1856.")],
            embedder=None,  # LLMGenerator doesn't use the embedder directly
        )

    assert result.text == "Nikola Tesla was born in Smiljan."
    assert result.generator == "llm"
    assert result.used_chunk_ids == ["c1"]
    # Confirm the evidence actually made it into the prompt sent to the model
    sent_prompt = client.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "Smiljan" in sent_prompt
    assert "Where was Tesla born?" in sent_prompt


# ---- model catalog ----

def test_catalog_vendors_match_id_prefixes_and_only_flash_is_free():
    assert {"claude-fable-5-2", "claude-opus-5-6", "claude-sonnet-5-6",
            "gemini-4-argon", "gemini-3.8-flash"} <= set(MODEL_CATALOG)
    for model_id, info in MODEL_CATALOG.items():
        assert info.id == model_id
        assert info.vendor == ("anthropic" if model_id.startswith("claude-") else "google")
        assert 0 < info.input_usd_per_mtok < info.output_usd_per_mtok
    assert {m for m, info in MODEL_CATALOG.items() if info.free_tier} == {"gemini-3.8-flash"}
    assert llm_providers.DEFAULT_ANTHROPIC_MODEL in MODEL_CATALOG
    assert llm_providers.DEFAULT_GEMINI_MODEL in MODEL_CATALOG


def test_vendor_of_uses_the_catalog_then_the_prefix_and_rejects_the_rest():
    assert vendor_of("claude-opus-5-6") == "anthropic"
    assert vendor_of("claude-some-future-model") == "anthropic"
    assert vendor_of("gemini-9-pro") == "google"
    with pytest.raises(ValueError, match="gpt-5"):
        vendor_of("gpt-5")


def test_estimate_cost_is_list_price_per_million_tokens():
    # Sonnet 5.6: $2 in / $10 out per million
    assert estimate_cost_usd("claude-sonnet-5-6", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert estimate_cost_usd("claude-fable-5-2", 1_000, 2_000) == pytest.approx(0.088)
    assert estimate_cost_usd("gemini-4-argon", 0, 0) == 0.0
    assert estimate_cost_usd("claude-unlisted-1", 1_000, 1_000) is None


def test_complete_fn_for_routes_by_vendor(monkeypatch):
    seen = []
    monkeypatch.setattr(llm_providers, "anthropic_complete_fn",
                        lambda prompt, model, **kw: seen.append(("anthropic", model)) or "a")
    monkeypatch.setattr(llm_providers, "gemini_complete_fn",
                        lambda prompt, model, **kw: seen.append(("google", model)) or "g")
    assert complete_fn_for("claude-opus-5-6")("p") == "a"
    assert complete_fn_for("gemini-4-argon")("p", meta={}) == "g"
    assert seen == [("anthropic", "claude-opus-5-6"), ("google", "gemini-4-argon")]


# ---- gemini_complete_fn ----

def _make_client_error(code):
    """Builds a real google.genai.errors.ClientError with a given HTTP
    code, the same way the real SDK does, rather than a loosely-shaped
    mock -- so the test exercises the actual exception type
    gemini_complete_fn's except clause matches against."""
    from google.genai import errors as genai_errors
    return genai_errors.ClientError(code=code, response_json={"error": {"message": "mocked error"}})


def _make_server_error(code):
    """Same idea, but ServerError -- a REAL, distinct sibling class of
    ClientError (confirmed directly: neither is a subclass of the other,
    both are direct children of APIError). A real 503 from a live eval run
    showed that catching only ClientError meant a ServerError sailed
    straight through uncaught -- this helper exists so that gap has an
    actual regression test, not just a fixed except clause."""
    from google.genai import errors as genai_errors
    return genai_errors.ServerError(code=code, response_json={"error": {"message": "mocked server error"}})


def _make_daily_quota_error():
    """Reconstructs the EXACT structure of a real 429 hit in practice --
    same quotaId/quotaValue shape as the actual API response, not a
    simplified stand-in -- so the test verifies gemini_complete_fn's
    string-matching against the real field name, not an approximation of
    it. quotaValue=20 was the real daily cap observed for a brand-new
    model on a real account -- a genuinely restrictive, not hypothetical,
    number."""
    from google.genai import errors as genai_errors
    response_json = {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota...",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{
                        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                        "quotaValue": "20",
                    }],
                },
            ],
        },
    }
    return genai_errors.ClientError(code=429, response_json=response_json)


def test_gemini_raises_clear_error_when_api_key_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        gemini_complete_fn("What is the capital of France?")


def test_gemini_calls_sdk_and_returns_text(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")

    mock_response = MagicMock()
    mock_response.text = "Paris is the capital of France."
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("google.genai.Client", return_value=mock_client):
        result = gemini_complete_fn("What is the capital of France?", model="gemini-2.5-flash")

    mock_client.models.generate_content.assert_called_once_with(
        model="gemini-2.5-flash", contents="What is the capital of France?"
    )
    assert result == "Paris is the capital of France."


def test_gemini_accepts_google_api_key_as_fallback(monkeypatch):
    """GOOGLE_API_KEY is accepted as an alternative to GEMINI_API_KEY --
    the SDK itself prefers GOOGLE_API_KEY when both are set (see
    llm_providers.py docstring); this only tests that gemini_complete_fn's
    OWN key-presence check doesn't reject GOOGLE_API_KEY-only setups."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-test-key")

    mock_response = MagicMock()
    mock_response.text = "answer"
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    with patch("google.genai.Client", return_value=mock_client):
        result = gemini_complete_fn("a prompt")

    assert result == "answer"


def test_gemini_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)  # skip real waiting in the test

    mock_response = MagicMock()
    mock_response.text = "answer after retry"
    mock_client = MagicMock()
    # Fails with 429 twice, then succeeds on the third attempt
    mock_client.models.generate_content.side_effect = [
        _make_client_error(429),
        _make_client_error(429),
        mock_response,
    ]

    with patch("google.genai.Client", return_value=mock_client):
        result = gemini_complete_fn("a prompt", max_retries=5)

    assert result == "answer after retry"
    assert mock_client.models.generate_content.call_count == 3


def test_gemini_daily_quota_fails_fast_without_wasting_retries(monkeypatch):
    """Regression test for a real failure hit in practice: a full eval run
    hit a genuine 429 whose quotaId was
    'GenerateRequestsPerDayPerProjectPerModel-FreeTier' (quotaValue 20) --
    a DAILY cap, not a per-minute rate limit. The original code treated
    ANY 429 as retryable and burned all 5 attempts (~62s of backoff)
    before finally failing anyway, which is pure wasted time against a
    limit that can't clear within one script run (resets at midnight
    Pacific, not in seconds). This must fail on the FIRST attempt, not
    after exhausting the retry budget, and the resulting error must name
    the actual constraint (daily quota) rather than looking identical to
    an ordinary rate-limit failure."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _make_daily_quota_error()

    with patch("google.genai.Client", return_value=mock_client):
        with pytest.raises(RuntimeError, match="[Dd]aily"):
            gemini_complete_fn("a prompt", max_retries=5)

    assert mock_client.models.generate_content.call_count == 1  # no retries wasted on an unclearable limit


def test_gemini_ordinary_429_without_daily_quota_text_still_retries(monkeypatch):
    """Confirms the daily-quota detection is specific to that case and
    doesn't accidentally swallow the ordinary, genuinely-retryable 429
    path -- a plain 429 with no 'PerDay' in its text (e.g. a per-minute
    rate limit) must still go through the normal retry-with-backoff flow,
    not the fail-fast path."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    mock_response = MagicMock()
    mock_response.text = "answer after ordinary rate limit cleared"
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_client_error(429),  # generic 429, no quota details -- no "PerDay" text
        mock_response,
    ]

    with patch("google.genai.Client", return_value=mock_client):
        result = gemini_complete_fn("a prompt", max_retries=5)

    assert result == "answer after ordinary rate limit cleared"
    assert mock_client.models.generate_content.call_count == 2


def test_gemini_retries_on_503_server_error_then_succeeds(monkeypatch):
    """Regression test for a real failure hit in practice: a live eval run
    got a genuine 503 ('high demand') and crashed on the very first
    query, because ServerError (5xx) was never being caught at all -- only
    ClientError was. This uses a real ServerError instance, not
    ClientError, specifically to make sure the fix actually catches the
    right exception class and doesn't just look right by inspection."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    mock_response = MagicMock()
    mock_response.text = "answer after server recovered"
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_server_error(503),
        _make_server_error(503),
        mock_response,
    ]

    with patch("google.genai.Client", return_value=mock_client):
        result = gemini_complete_fn("a prompt", max_retries=5)

    assert result == "answer after server recovered"
    assert mock_client.models.generate_content.call_count == 3


def test_gemini_gives_up_after_max_retries_on_persistent_503(monkeypatch):
    """A 503 that never clears should still eventually give up, not retry
    forever -- same bounded-retry guarantee as the 429 case, checked
    against ServerError specifically since it's now handled by the same
    code path as ClientError's 429."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _make_server_error(503)  # always 503

    with patch("google.genai.Client", return_value=mock_client):
        with pytest.raises(Exception):
            gemini_complete_fn("a prompt", max_retries=2)

    assert mock_client.models.generate_content.call_count == 3  # initial attempt + 2 retries


def test_gemini_404_raises_clear_error_without_retrying(monkeypatch):
    """Regression test for a real failure hit in practice: a deprecated
    model name returns 404, not 429 -- this must NOT be treated as a
    transient rate limit worth retrying (retrying a 404 just wastes 5
    rounds of exponential backoff arriving at the exact same permanent
    failure), and the resulting error must surface the API's original
    message, since in practice that message named the correct replacement
    model directly."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _make_client_error(404)

    with patch("google.genai.Client", return_value=mock_client):
        with pytest.raises(RuntimeError, match="no longer available|404"):
            gemini_complete_fn("a prompt", model="gemini-2.5-flash", max_retries=5)

    assert mock_client.models.generate_content.call_count == 1  # no retries wasted on a permanent failure


def test_gemini_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr("time.sleep", lambda seconds: None)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _make_client_error(429)  # always 429

    with patch("google.genai.Client", return_value=mock_client):
        with pytest.raises(Exception):  # google.genai.errors.ClientError, re-raised after exhausting retries
            gemini_complete_fn("a prompt", max_retries=2)

    assert mock_client.models.generate_content.call_count == 3  # initial attempt + 2 retries


def test_gemini_does_not_retry_on_non_rate_limit_errors():
    """A 400 (bad request) or similar should fail immediately, not burn
    through retries waiting for a rate limit to clear that was never the
    actual problem."""
    import os
    os.environ["GEMINI_API_KEY"] = "fake-test-key"
    try:
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = _make_client_error(400)

        with patch("google.genai.Client", return_value=mock_client):
            with pytest.raises(Exception):
                gemini_complete_fn("a prompt", max_retries=5)

        assert mock_client.models.generate_content.call_count == 1  # no retries attempted
    finally:
        del os.environ["GEMINI_API_KEY"]


def test_gemini_integrates_with_llm_generator_end_to_end(monkeypatch):
    from verityrag.generation import LLMGenerator

    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    mock_response = MagicMock()
    mock_response.text = "Nikola Tesla was born in Smiljan."
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    class FakeEvidence:
        def __init__(self, chunk_id, text):
            self.chunk_id = chunk_id
            self.text = text

    with patch("google.genai.Client", return_value=mock_client):
        generator = LLMGenerator(complete_fn=gemini_complete_fn)
        result = generator.generate(
            "Where was Tesla born?",
            [FakeEvidence("c1", "Nikola Tesla was born in Smiljan in 1856.")],
            embedder=None,
        )

    assert result.text == "Nikola Tesla was born in Smiljan."
    assert result.generator == "llm"
    sent_prompt = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert "Smiljan" in sent_prompt

# ---- model selection / served-model capture / quota error types ----

def test_gemini_daily_quota_raises_the_specific_exception_type(monkeypatch):
    """hallucination_eval.py stops one model cleanly on this type and keeps
    its results. It must still be a RuntimeError so app.py's existing
    `except Exception` / RuntimeError handling is unchanged."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = _make_daily_quota_error()
    with patch("google.genai.Client", return_value=mock_client):
        with pytest.raises(QuotaExhaustedError) as exc:
            gemini_complete_fn("a prompt")
    assert isinstance(exc.value, RuntimeError)
    assert "midnight" in str(exc.value)  # the spent-until-reset message, not the zero-quota one


def test_gemini_zero_free_tier_quota_says_so_instead_of_waiting_for_reset(monkeypatch):
    """A model with a free-tier limit of 0 (not on the free tier at all) comes
    back as the same PerDay quota 429 with quotaValue 0. Telling the user to
    wait for the daily reset would be wrong; it needs a billing-enabled key."""
    from google.genai import errors as genai_errors
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    response_json = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [{
        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
        "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "0"}],
    }]}}
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ClientError(code=429, response_json=response_json)
    with patch("google.genai.Client", return_value=mock_client):
        with pytest.raises(QuotaExhaustedError, match="quota of 0"):
            gemini_complete_fn("a prompt", model="gemini-9-flash")
    assert mock_client.models.generate_content.call_count == 1


def test_gemini_meta_reports_the_model_the_api_actually_served(monkeypatch):
    """gemini-3.5-flash is documented as an alias for gemini-3.6-flash. Without
    this, comparing the two would silently compare a model with itself."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    mock_response = MagicMock()
    mock_response.text = "ok"
    mock_response.model_version = "gemini-3.6-flash"
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response

    meta: dict = {}
    with patch("google.genai.Client", return_value=mock_client):
        gemini_complete_fn("a prompt", model="gemini-3.5-flash", meta=meta)

    mock_client.models.generate_content.assert_called_once_with(model="gemini-3.5-flash", contents="a prompt")
    assert meta == {"model_version": "gemini-3.6-flash"}


def test_gemini_without_meta_behaves_exactly_as_before(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    mock_response = MagicMock()
    mock_response.text = "ok"
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = mock_response
    with patch("google.genai.Client", return_value=mock_client):
        assert gemini_complete_fn("a prompt") == "ok"


def test_gemini_reply_with_no_answer_text_returns_empty_string(monkeypatch):
    """Built from the SDK's REAL response type, not a MagicMock (a mock
    would happily invent a .text). A thinking model whose reply is only
    thought parts has .text == None; returning that would crash
    check_grounding. Empty string abstains cleanly instead."""
    from google.genai import types
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    thought_only = types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text="reasoning...", thought=True)]),
        finish_reason="MAX_TOKENS")])
    assert thought_only.text is None  # the SDK behavior this test depends on

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = thought_only
    with patch("google.genai.Client", return_value=mock_client):
        assert gemini_complete_fn("a prompt") == ""


def test_gemini_thought_parts_are_excluded_from_the_answer_text(monkeypatch):
    from google.genai import types
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    resp = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[
            types.Part(text="let me think about this", thought=True), types.Part(text="Paris.")]))],
        model_version="gemini-3.8-flash")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = resp
    meta: dict = {}
    with patch("google.genai.Client", return_value=mock_client):
        assert gemini_complete_fn("a prompt", model="gemini-3.8-flash", meta=meta) == "Paris."
    assert meta == {"model_version": "gemini-3.8-flash"}


def test_gemini_meta_reports_billed_tokens_with_thinking_counted_as_output(monkeypatch):
    """Thinking tokens bill at the output rate, so the cost report needs them
    inside output_tokens; thinking_tokens keeps them visible on their own."""
    from google.genai import types
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    resp = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[types.Part(text="Paris.")]))],
        model_version="gemini-4-argon",
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=1000, candidates_token_count=40, thoughts_token_count=700))
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = resp
    meta: dict = {}
    with patch("google.genai.Client", return_value=mock_client):
        assert gemini_complete_fn("a prompt", model="gemini-4-argon", meta=meta) == "Paris."
    assert meta["usage"] == {"input_tokens": 1000, "output_tokens": 740, "thinking_tokens": 700}
    assert meta["model_version"] == "gemini-4-argon"
