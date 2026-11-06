import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal

import httpx
import pytest

from app.budget import BudgetLedger
from app.domain import Decision
from app.providers import (
    BudgetExceeded,
    OpenAIProvider,
    ProviderConfig,
    ProviderError,
    ProviderQuotaExceeded,
)


def config(**changes):
    return replace(
        ProviderConfig(
            model="explicit-test-model",
            input_rate=Decimal("0.10"),
            cached_rate=Decimal("0.01"),
            output_rate=Decimal("0.50"),
            daily_limit=Decimal(1),
            monthly_limit=Decimal(5),
        ),
        **changes,
    )


def completed(text=None, **changes):
    return {
        "status": "completed",
        "output": [
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": text
                        or Decision(
                            kind="write", reason="Continue", text="Artifact", project_id="notes"
                        ).model_dump_json(),
                    }
                ],
            }
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "input_tokens_details": {"cached_tokens": 40},
        },
        **changes,
    }


def provider(tmp_path, handler, settings=None):
    return OpenAIProvider(
        tmp_path,
        settings or config(),
        "never-print-this-test-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_success_strict_schema_privacy_and_cost(tmp_path):
    def handler(request):
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["authorization"] == "Bearer never-print-this-test-key"
        payload = json.loads(request.content)
        assert payload["model"] == "explicit-test-model"
        assert payload["store"] is False
        assert payload["service_tier"] == "default"
        assert payload["reasoning"] == {"effort": "none"}
        fmt = payload["text"]["format"]
        assert fmt["strict"] is True
        assert fmt["schema"]["additionalProperties"] is False
        assert set(fmt["schema"]["required"]) == set(Decision.model_fields)
        assert all("default" not in field for field in fmt["schema"]["properties"].values())
        return httpx.Response(200, json=completed())

    p = provider(tmp_path, handler)
    assert p.decide({"step": 0}).text == "Artifact"
    usage = p.usage()
    assert usage["requests"] == usage["settled_requests"] == 1
    assert usage["tokens"] == 120
    assert usage["cached_input_tokens"] == 40
    assert Decimal(usage["cost_usd"]) == Decimal("0.0000179")
    assert Decimal(usage["reserved_usd"]) == 0
    assert "never-print" not in json.dumps(usage)


@pytest.mark.parametrize("code", ["credit_balance_exhausted", "insufficient_quota"])
def test_exhausted_api_credit_has_safe_actionable_error_without_retry(tmp_path, code):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            429,
            json={
                "error": {
                    "type": "insufficient_quota",
                    "code": code,
                    "message": "Private server body never-print-this-test-key",
                }
            },
        )

    p = provider(tmp_path, handler)
    with pytest.raises(ProviderQuotaExceeded) as error:
        p.decide({})
    assert error.value.failure_code == "provider_quota_exhausted"
    assert "кредиты" in error.value.public_message
    assert "Private" not in str(error.value)
    assert "never-print" not in str(error.value)
    assert len(calls) == 1
    assert p.usage()["unresolved_requests"] == 1


@pytest.mark.parametrize(
    "response",
    [
        completed('{"kind":"shell","reason":"bad"}'),
        completed("not JSON"),
        completed(
            output=[{"type": "message", "content": [{"type": "refusal", "refusal": "private"}]}]
        ),
        completed(status="incomplete"),
        completed(output=[{"type": "reasoning", "summary": [{"text": "private reasoning"}]}]),
    ],
)
def test_failed_content_is_billed_without_exposing_response(tmp_path, response):
    p = provider(tmp_path, lambda request: httpx.Response(200, json=response))
    with pytest.raises(ProviderError) as error:
        p.decide({})
    assert "private" not in str(error.value)
    assert p.usage()["settled_requests"] == 1
    assert Decimal(p.usage()["cost_usd"]) > 0


def test_timeout_reservation_durable_and_next_call_denied(tmp_path):
    calls = []

    def timeout(request):
        calls.append(request)
        raise httpx.ReadTimeout("private transport contents", request=request)

    settings = config(daily_limit=Decimal(1))
    p = provider(tmp_path, timeout, settings)
    with pytest.raises(ProviderError, match="reservation retained"):
        p.decide({})
    held = Decimal(p.usage()["reserved_usd"])
    assert held > 0
    # Use the actual request reservation: changing the prompt/action schema
    # must not invalidate this transport/durable-budget test's numeric fixture.
    settings = replace(settings, daily_limit=held * Decimal("1.5"))
    # A new process/instance sees the same unresolved reservation.
    restarted = provider(tmp_path, timeout, settings)
    assert Decimal(restarted.usage()["reserved_usd"]) == held
    with pytest.raises(BudgetExceeded):
        restarted.decide({})
    assert len(calls) == 1  # Neither retries nor a second outbound call.


@pytest.mark.parametrize(
    "status,body",
    [
        (429, b"private upstream error"),
        (302, b""),
        (200, b"not-json"),
        (200, b"[]"),
    ],
)
def test_uncertain_response_keeps_worst_case_reservation(tmp_path, status, body):
    p = provider(tmp_path, lambda request: httpx.Response(status, content=body))
    with pytest.raises(ProviderError):
        p.decide({})
    assert p.usage()["unresolved_requests"] == 1
    assert Decimal(p.usage()["reserved_usd"]) > 0


def test_missing_or_invalid_usage_retains_reservation_even_with_valid_answer(tmp_path):
    p = provider(tmp_path, lambda request: httpx.Response(200, json=completed(usage=None)))
    assert p.decide({}).kind == "write"
    assert p.usage()["unresolved_requests"] == 1


def test_oversized_context_never_calls_api_or_reserves(tmp_path):
    p = provider(tmp_path, lambda request: pytest.fail("network must not be called"))
    with pytest.raises(ProviderError, match="size"):
        p.decide({"source": "я" * 30000})
    assert p.usage()["requests"] == 0


def test_reply_only_uses_public_message_text(tmp_path):
    response = completed("Привет")
    response["output"].insert(0, {"type": "reasoning", "text": "secret reasoning"})

    def handler(request):
        payload = json.loads(request.content)
        assert "text" not in payload  # No decision JSON schema for conversation.
        return httpx.Response(200, json=response)

    p = provider(tmp_path, handler)
    assert p.reply("hello", {}) == "Привет"


def test_atomic_budget_cannot_be_oversubscribed(tmp_path):
    ledger = BudgetLedger(tmp_path / "budget.sqlite3", Decimal(1), Decimal(1))

    def reserve(_):
        try:
            ledger.reserve(Decimal("0.6"))
            return True
        except BudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(reserve, range(4)))
    assert results.count(True) == 1
    assert ledger.usage()["unresolved_requests"] == 1


def test_pending_request_ids_track_settlement_and_survive_restart(tmp_path):
    path = tmp_path / "budget.sqlite3"
    ledger = BudgetLedger(path, Decimal(1), Decimal(5))
    assert ledger.pending_request_ids() == []
    first = ledger.reserve(Decimal("0.1"))
    second = ledger.reserve(Decimal("0.2"))
    assert set(ledger.pending_request_ids()) == {first, second}
    ledger.settle(first, Decimal("0.04"), 10, 0, 10)
    assert ledger.pending_request_ids() == [second]
    assert BudgetLedger(path, Decimal(1), Decimal(5)).pending_request_ids() == [second]
    held = ledger.usage()["reserved_usd"]
    ledger.pending_request_ids()
    assert ledger.usage()["reserved_usd"] == held


def test_provider_proxies_pending_request_ids(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json=completed())

    adapter = provider(tmp_path, handler)
    pending = adapter.ledger.reserve(Decimal("0.1"))
    assert adapter.pending_request_ids() == [pending]
    adapter.ledger.settle(pending, Decimal("0.02"), 3, 0, 2)
    assert adapter.pending_request_ids() == []
    assert not calls


def test_calendar_rollover_keeps_unresolved_reservations(tmp_path):
    path = tmp_path / "budget.sqlite3"
    ledger = BudgetLedger(path, Decimal(1), Decimal(1))
    ledger.reserve(Decimal("0.6"))
    settled = ledger.reserve(Decimal("0.3"))
    ledger.settle(settled, Decimal("0.2"), 20, 0, 10)
    with sqlite3.connect(path) as db:
        db.execute("UPDATE requests SET created='2000-01-01T00:00:00+00:00'")
    restarted = BudgetLedger(path, Decimal(1), Decimal(1))
    usage = restarted.usage()
    assert Decimal(usage["cost_usd"]) == Decimal("0.2")
    assert Decimal(usage["daily_cost_usd"]) == 0
    assert Decimal(usage["monthly_cost_usd"]) == 0
    assert Decimal(usage["reserved_usd"]) == Decimal("0.6")
    with pytest.raises(BudgetExceeded):
        restarted.reserve(Decimal("0.5"))


def test_close_releases_http_client(tmp_path):
    p = provider(tmp_path, lambda request: httpx.Response(200, json=completed()))
    p.close()
    assert p._client.is_closed


@pytest.mark.parametrize(
    "changes",
    [
        {"model": ""},
        {"input_rate": Decimal("NaN")},
        {"daily_limit": Decimal(0)},
        {"max_output_tokens": 32001},
        {"timeout_seconds": float("nan")},
        {"reasoning_effort": "extreme"},
    ],
)
def test_invalid_configuration_fails_before_network(changes):
    with pytest.raises(ValueError):
        config(**changes)


def test_from_env_key_file_and_mandatory_limits(tmp_path, monkeypatch):
    secret = tmp_path / "secret.txt"
    secret.write_text("test-file-key\n", encoding="utf-8")
    for name, value in {
        "OPENAI_API_KEY_FILE": str(secret),
        "OPENAI_MODEL": "configured-model",
        "OPENAI_INPUT_USD_PER_MILLION": ".1",
        "OPENAI_CACHED_INPUT_USD_PER_MILLION": ".01",
        "OPENAI_OUTPUT_USD_PER_MILLION": ".5",
        "DAILY_BUDGET_USD": "1",
        "MONTHLY_BUDGET_USD": "5",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    p = OpenAIProvider.from_env(tmp_path / "data")
    assert p.config.model == "configured-model"
    assert "test-file-key" not in json.dumps(p.usage())
    monkeypatch.delenv("DAILY_BUDGET_USD")
    with pytest.raises(ValueError, match="DAILY_BUDGET_USD"):
        OpenAIProvider.from_env(tmp_path)
