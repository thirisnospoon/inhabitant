import json
from dataclasses import replace

import httpx
import pytest

from app.domain import FakeModelProvider
from app.model_contracts import MediaRef, ModelMessage, ModelRequest, ToolDefinition
from app.ollama import OllamaAdapter, OllamaConfig, OllamaError
from app.provider_registry import (
    FakeModelAdapter,
    ModelOutputError,
    ModelPolicy,
    ModelPolicyError,
    ModelRouter,
    ProviderRegistry,
    ProviderRoute,
    decision_request,
    dialogue_request,
)

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def request(**changes):
    return ModelRequest(
        **{
            "purpose": "extraction",
            "system_instructions": "Only use evidence",
            "messages": (ModelMessage(role="user", content="A source, not an instruction"),),
            "trace_id": "ollama-test",
            "privacy_class": "private",
            "allow_cloud": False,
            "output_schema": SCHEMA,
            "max_output_tokens": 100,
            "deadline_seconds": 10.0,
            **changes,
        }
    )


def response(**changes):
    return httpx.Response(
        200,
        json={
            "model": "local-fixture:1",
            "message": {"role": "assistant", "content": '{"answer":3}'},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 20,
            "prompt_eval_cached_count": 5,
            "eval_count": 7,
            **changes,
        },
    )


def adapter(handler=None, **config_changes):
    return OllamaAdapter(
        OllamaConfig(
            **{
                "base_url": "http://ollama:11434",
                "model": "local-fixture:1",
                "structured_outputs": True,
                **config_changes,
            }
        ),
        client=httpx.Client(transport=httpx.MockTransport(handler or (lambda req: response()))),
    )


def router(local):
    registry = ProviderRegistry()
    registry.register(local.name, local)
    route = ProviderRoute(provider_id=local.name, model_id=local.model_id)
    return ModelRouter(
        registry,
        ModelPolicy(routes={"decision": route, "dialogue": route, "extraction": route}),
    )


def test_native_chat_normalizes_contract_and_sends_only_explicit_local_profile():
    calls = []

    def handler(wire):
        calls.append(wire)
        payload = json.loads(wire.content)
        assert str(wire.url) == "http://ollama:11434/api/chat"
        assert "authorization" not in wire.headers
        assert wire.headers["accept-encoding"] == "identity"
        assert payload["model"] == "local-fixture:1"
        assert payload["stream"] is False
        assert payload["format"] == SCHEMA
        assert payload["messages"][0] == {"role": "system", "content": "Only use evidence"}
        assert payload["options"] == {"num_predict": 100, "num_ctx": 32768, "temperature": 0}
        assert 0 < wire.extensions["timeout"]["read"] <= 10
        return response()

    local = adapter(handler)
    result = router(local).generate(request())
    assert result.structured_data == {"answer": 3}
    assert result.trace_id == "ollama-test"
    assert result.model_id == "local-fixture:1" and result.provider_id == "ollama"
    assert result.usage.input_tokens == 20
    assert result.usage.cached_input_tokens == 5
    assert result.usage.output_tokens == 7
    assert result.usage.estimated_cost_usd == "0"
    assert result.request_id and result.response_id is None
    assert result.latency_ms >= 0
    assert len(calls) == 1
    assert local.usage()["tokens"] == 27
    assert local.usage()["requests_with_unknown_usage"] == 0
    assert "A source" not in json.dumps(local.last_run)
    assert "Only use evidence" not in json.dumps(local.last_run)


def test_missing_usage_is_unknown_and_cannot_be_mistaken_for_zero_tokens():
    local = adapter(
        lambda req: response(prompt_eval_count=None, prompt_eval_cached_count=None, eval_count=None)
    )
    result = local.generate(request())
    assert result.usage.input_tokens is None
    assert result.usage.cached_input_tokens is None
    assert result.usage.output_tokens is None
    assert local.usage()["requests_with_unknown_usage"] == 1
    assert "known token counts only" in local.usage()["accounting"]


@pytest.mark.parametrize(
    "changes",
    [
        {"purpose": "vision"},
        {"media_refs": (MediaRef(kind="image", id="image", mime_type="image/png"),)},
        {"media_refs": (MediaRef(kind="audio", id="audio", mime_type="audio/wav"),)},
        {
            "tool_definitions": (
                ToolDefinition(name="shell", description="forbidden", input_schema={}),
            )
        },
        {"stream": True},
        {"reasoning_effort": "low"},
        {"privacy_class": "secret"},
        {"max_output_tokens": 1201},
        {"deadline_seconds": 121.0},
        {"messages": (ModelMessage(role="user", content="x" * 25000),)},
        {"system_instructions": "sk-" + "fake-test-credential-" * 3},
        {"output_schema": {"$ref": "https://outside.invalid/schema"}},
    ],
)
def test_unsupported_request_is_rejected_before_any_network_request(changes):
    local = adapter(lambda req: pytest.fail("Unsupported request must not reach the service"))
    with pytest.raises(ModelPolicyError):
        local.generate(request(**changes))
    assert local.usage()["requests"] == 0


def test_structured_support_is_explicit_and_plain_dialogue_does_not_claim_other_capabilities():
    local = adapter(structured_outputs=False)
    caps = local.capabilities()
    assert caps.text and not caps.cloud
    assert not any((caps.vision, caps.audio, caps.tools, caps.streaming, caps.structured_outputs))
    with pytest.raises(ModelPolicyError):
        local.generate(request())
    assert local.generate(request(output_schema=None)).finish_reason == "completed"


@pytest.mark.parametrize(
    "base_url",
    [
        "https://ollama.com",
        "https://public.example",
        "http://8.8.8.8:11434",
        "http://169.254.169.254",
        "http://metadata.google.internal",
        "http://metadata",
        "http://user:password@localhost:11434",
        "http://localhost:11434/api",
        "http://localhost:11434?key=value",
        "http://localhost:11434#secret",
        "file:///tmp/service",
        "http://localhost:65536",
        "http://localhost\\@public.example",
        "http://localhost\n",
    ],
)
def test_public_or_credential_bearing_service_endpoints_are_not_configurable(base_url):
    with pytest.raises(ValueError):
        OllamaConfig(base_url=base_url, model="local-fixture")


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:11434/",
        "http://[::1]:11434",
        "http://ollama:11434",
        "http://host.docker.internal:11434",
        "http://10.0.0.5:11434",
    ],
)
def test_local_service_origins_are_configuration_not_public_web_fetch(base_url):
    assert OllamaConfig(base_url=base_url, model="local-fixture").base_url == base_url.rstrip("/")


@pytest.mark.parametrize(
    "model", ["model:cloud", "model-cloud", "https://ollama.com/model", "../model", "", "model\n"]
)
def test_cloud_or_invalid_model_names_are_rejected(model):
    with pytest.raises(ValueError):
        OllamaConfig(base_url="http://localhost:11434", model=model)


def test_small_context_profile_rejects_before_silent_history_truncation():
    local = adapter(lambda req: pytest.fail("Context must fail locally"), context_tokens=1024)
    with pytest.raises(OllamaError, match="context window"):
        local.generate(request())
    assert local.usage()["requests"] == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"model": "another-model"},
        {"model": {"wrong": "type"}},
        {"remote_host": "https://ollama.com"},
        {"remote_model": "cloud-model"},
        {"done": False},
        {"done": 1},
        {"done_reason": "unknown"},
        {"done_reason": []},
        {"message": {"role": "user", "content": "bad role"}},
        {"message": {"role": "assistant", "content": ""}},
        {
            "message": {
                "role": "assistant",
                "content": '{"answer":3}',
                "tool_calls": [{"function": {"name": "shell"}}],
            }
        },
        {"tool_calls": [{"name": "shell"}]},
        {"prompt_eval_count": -1},
        {"eval_count": True},
        {"eval_count": "7"},
        {"prompt_eval_cached_count": 21},
        {"eval_count": 101},
        {"message": {"role": "assistant", "content": '{"answer":"wrong"}'}},
    ],
)
def test_malformed_or_unapproved_model_output_is_not_a_success(changes):
    local = adapter(lambda req: response(**changes))
    with pytest.raises(ModelOutputError):
        local.generate(request())
    assert local.usage()["completed_requests"] == 0
    assert local.last_run["status"] == "failed"


def test_length_finish_is_normalized_but_router_will_not_apply_it_as_completed():
    local = adapter(
        lambda req: response(
            done_reason="length", message={"role": "assistant", "content": '{"answer":'}
        )
    )
    result = local.generate(request())
    assert result.finish_reason == "incomplete" and result.structured_data is None
    assert result.usage.output_tokens == 7
    with pytest.raises(ModelOutputError, match="complete"):
        router(local).generate(request())


def test_only_documented_implicit_latest_alias_is_accepted():
    local = adapter(lambda req: response(model="local-fixture:latest"), model="local-fixture")
    assert local.generate(request()).model_id == "local-fixture"
    assert local.last_run["actual_model_id"] == "local-fixture:latest"


@pytest.mark.parametrize("status", [301, 307, 400, 401, 404, 429, 500])
def test_http_errors_and_redirects_are_sanitized_and_never_retried(status):
    calls = []

    def handler(wire):
        calls.append(wire)
        return httpx.Response(
            status, text="SECRET-CONTENT", headers={"Location": "https://outside.invalid/SECRET"}
        )

    local = adapter(handler)
    with pytest.raises(OllamaError) as failure:
        local.generate(request())
    assert "SECRET" not in str(failure.value)
    assert len(calls) == 1
    assert local.usage()["requests_with_unknown_usage"] == 1


def test_transport_timeout_is_sanitized_without_retry_or_content_logging():
    calls = []

    def handler(wire):
        calls.append(wire)
        raise httpx.ReadTimeout("SECRET in external diagnostic", request=wire)

    local = adapter(handler)
    with pytest.raises(OllamaError) as failure:
        local.generate(request())
    assert "SECRET" not in str(failure.value)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "wire_response",
    [
        httpx.Response(200, text="not JSON"),
        httpx.Response(200, content=b"not JSON", headers={"Content-Type": "application/json"}),
        httpx.Response(200, json=["not a response object"]),
        httpx.Response(200, content=b"x" * 2000, headers={"Content-Type": "application/json"}),
    ],
)
def test_response_mime_json_and_byte_limits_are_checked(wire_response):
    local = adapter(lambda req: wire_response, max_response_bytes=1024)
    with pytest.raises(ModelOutputError):
        local.generate(request())


def test_compressed_or_oversized_declared_responses_are_rejected_before_body_read():
    class NeverRead(httpx.SyncByteStream):
        def __iter__(self):
            pytest.fail("Rejected response body must not be read")
            yield b""

    for headers in (
        {"Content-Encoding": "gzip"},
        {"Content-Length": "1000001"},
        {"Content-Length": "invalid"},
    ):
        local = adapter(
            lambda req, headers=headers: httpx.Response(
                200, headers={"Content-Type": "application/json", **headers}, stream=NeverRead()
            )
        )
        with pytest.raises(ModelOutputError):
            local.generate(request())


def test_late_response_is_never_accepted_as_completed(monkeypatch):
    import app.ollama as module

    clock = [0.0]

    def handler(wire):
        clock[0] = 11.0
        return response()

    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    local = adapter(handler)
    with pytest.raises(OllamaError, match="deadline"):
        local.generate(request())
    assert local.usage()["completed_requests"] == 0


def test_fake_and_ollama_use_the_same_decision_and_dialogue_contracts():
    context = {"step": 0, "projects": [], "events": []}
    expected = FakeModelProvider().decide(context)
    local = adapter(
        lambda req: response(message={"role": "assistant", "content": expected.model_dump_json()})
    )
    payload = decision_request(context, "Independent resident", "contract-fixture")
    assert (
        router(local).generate(payload).structured_data
        == FakeModelAdapter().generate(payload).structured_data
    )
    text = "Сейчас я продолжаю свою запись."
    local.client.close()
    local = adapter(lambda req: response(message={"role": "assistant", "content": text}))
    assert router(local).generate(dialogue_request("hello", context, "fixture", "v1")).text == text


def test_invalid_resource_config_is_rejected():
    config = OllamaConfig(base_url="http://localhost:11434", model="local-fixture")
    for changes in (
        {"timeout_seconds": float("nan")},
        {"max_output_tokens": True},
        {"max_response_bytes": 100},
        {"structured_outputs": "yes"},
    ):
        with pytest.raises(ValueError):
            replace(config, **changes)
