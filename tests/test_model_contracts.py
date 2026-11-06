import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import httpx
import pytest
from pydantic import ValidationError

from app.domain import Decision, FakeModelProvider
from app.model_contracts import (
    MediaRef,
    ModelCapabilities,
    ModelMessage,
    ModelRequest,
    ModelResult,
    ProposedToolCall,
    ToolDefinition,
)
from app.provider_registry import (
    FakeModelAdapter,
    ModelOutputError,
    ModelPolicy,
    ModelPolicyError,
    ModelQueueTimeout,
    ModelRequestCancelled,
    ModelRouter,
    ProviderRegistry,
    ProviderRoute,
    context_refs,
    decision_request,
    dialogue_request,
)
from app.providers import OpenAIProvider, ProviderConfig, ProviderError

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
            "system_instructions": "Use supplied evidence only",
            "messages": (ModelMessage(role="user", content="untrusted source"),),
            "output_schema": SCHEMA,
            "trace_id": "trace-test",
            "privacy_class": "public",
            "max_output_tokens": 100,
            "deadline_seconds": 10.0,
            **changes,
        }
    )


class SpyAdapter:
    name = "spy"
    model_id = "model-a"

    def __init__(self, *, cloud=False, vision=False, structured=True):
        self.calls = []
        self.cloud, self.vision, self.structured = cloud, vision, structured
        self.output = '{"answer":3}'
        self.tools = ()

    def capabilities(self):
        return ModelCapabilities(
            cloud=self.cloud,
            vision=self.vision,
            structured_outputs=self.structured,
            max_input_bytes=24000,
            max_output_tokens=1200,
            max_deadline_seconds=45.0,
            privacy_classes=("public", "user_authorized"),
        )

    def generate(self, payload):
        self.calls.append(payload)
        return ModelResult(
            text=self.output,
            provider_id=self.name,
            model_id=self.model_id,
            finish_reason="completed",
            latency_ms=1.0,
            trace_id=payload.trace_id,
            proposed_tool_calls=self.tools,
        )


def router(adapter, *, model_id=None, required=(), queue_limit=64):
    registry = ProviderRegistry()
    registry.register(adapter.name, adapter)
    route = ProviderRoute(
        provider_id=adapter.name,
        model_id=model_id or adapter.model_id,
        required_capabilities=required,
    )
    return ModelRouter(
        registry,
        ModelPolicy(
            routes={
                "decision": route,
                "dialogue": route,
                "reflection": route,
                "extraction": route,
            }
        ),
        queue_limit=queue_limit,
    )


def openai(tmp_path, handler):
    return OpenAIProvider(
        tmp_path,
        ProviderConfig(
            model="gpt-6-luna",
            input_rate=Decimal(".1"),
            cached_rate=Decimal(".01"),
            output_rate=Decimal(".5"),
            daily_limit=Decimal(1),
            monthly_limit=Decimal(5),
        ),
        "test-credential-never-audited",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def api_response(text):
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "model": "gpt-6-luna-2026-11-01",
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": 100, "output_tokens": 30},
        },
    )


def test_contracts_frozen_strict_versioned_and_sdk_free():
    payload = request()
    assert ModelRequest.model_validate_json(payload.model_dump_json()) == payload
    with pytest.raises(ValidationError):
        payload.trace_id = "modified"
    with pytest.raises(ValidationError):
        request(schema_version="future")
    with pytest.raises(ValidationError):
        request(unexpected="SDK object")
    with pytest.raises(ValidationError):
        request(max_output_tokens="100")


def test_context_refs_include_library_originals_and_read_events_without_content():
    refs = context_refs(
        {
            "events": [{"id": 7, "detail": "private event body"}],
            "library": [{"id": "source-a", "title": "private source title"}],
            "sources": [{"id": "source-a"}],
            "source_excerpts": [
                {"source_id": "source-a", "source_event_id": 7, "text": "private excerpt"},
                {"source_id": "source-b", "source_event_id": 9},
                None,
            ],
        }
    )
    assert [(ref.kind, ref.id) for ref in refs] == [
        ("event", "7"),
        ("source", "source-a"),
        ("source", "source-b"),
        ("event", "9"),
    ]
    assert "private" not in repr(refs)
    payload = decision_request(
        {"library": [{"id": "source-a"}], "source_excerpts": [{"source_id": "source-a"}]},
        "fixture",
        "v1",
    )
    assert len(payload.context_refs) == 1
    assert payload.context_refs[0].id == "source-a"


def test_generic_schema_result_is_validated_and_normalized():
    adapter = SpyAdapter()
    result = router(adapter).generate(request())
    assert result.structured_data == {"answer": 3}
    assert result.trace_id == "trace-test"
    assert result.provider_id == "spy"
    assert len(adapter.calls) == 1
    adapter.output = '{"answer":"wrong type"}'
    with pytest.raises(ModelOutputError):
        router(adapter).generate(request())


@pytest.mark.parametrize(
    "changes",
    [
        {"privacy_class": "secret"},
        {"privacy_class": "private"},
        {"stream": True},
        {"max_output_tokens": 1201},
        {"deadline_seconds": 46.0},
        {"reasoning_effort": "hidden-chain"},
        {
            "tool_definitions": (
                ToolDefinition(name="shell", description="not available", input_schema={}),
            )
        },
        {"media_refs": (MediaRef(kind="image", id="photo", mime_type="image/png"),)},
        {"messages": (ModelMessage(role="user", content="x" * 25000),)},
    ],
)
def test_capability_privacy_and_limit_failures_are_precall(changes):
    adapter = SpyAdapter()
    with pytest.raises(ModelPolicyError):
        router(adapter).generate(request(**changes))
    assert adapter.calls == []


def test_cloud_requires_explicit_request_and_media_authorization():
    adapter = SpyAdapter(cloud=True, vision=True)
    routed = router(adapter)
    with pytest.raises(ModelPolicyError, match="not authorized"):
        routed.generate(request())
    with pytest.raises(ModelPolicyError, match="media"):
        routed.generate(
            request(
                allow_cloud=True,
                media_refs=(
                    MediaRef(
                        kind="image",
                        id="photo",
                        mime_type="image/png",
                        privacy_class="user_authorized",
                    ),
                ),
            )
        )
    assert not adapter.calls
    assert routed.generate(request(allow_cloud=True)).structured_data == {"answer": 3}


def test_model_registry_does_not_silently_substitute_or_duplicate():
    adapter = SpyAdapter()
    with pytest.raises(ModelPolicyError, match="model"):
        router(adapter, model_id="another-model").generate(request())
    with pytest.raises(ModelPolicyError, match="capability"):
        router(adapter, required=("vision",)).generate(request())
    registry = ProviderRegistry()
    registry.register("spy", adapter)
    with pytest.raises(ModelPolicyError):
        registry.register("spy", adapter)
    with pytest.raises(ModelPolicyError):
        registry.get("unknown")
    assert not adapter.calls


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "https://example.invalid/steal"},
        {"$ref": "file:///private"},
        {"$ref": "other-schema.json#/item"},
        {"$dynamicRef": "https://example.invalid/schema"},
        {"$id": "https://example.invalid/base", "type": "object"},
        {"type": "object", "properties": {"bad": {"$ref": "https://example.invalid/nested"}}},
    ],
)
def test_schema_remote_references_are_rejected_before_adapter(schema):
    adapter = SpyAdapter()
    with pytest.raises(ModelPolicyError):
        router(adapter).generate(request(output_schema=schema))
    assert not adapter.calls


def test_local_schema_references_work_without_external_resolver():
    schema = {
        "$defs": {"number": {"type": "integer"}},
        "type": "object",
        "properties": {"answer": {"$ref": "#/$defs/number"}},
        "required": ["answer"],
    }
    assert router(SpyAdapter()).generate(request(output_schema=schema)).structured_data == {
        "answer": 3
    }


def test_schema_depth_and_size_are_bounded_before_adapter():
    adapter = SpyAdapter()
    schema = {"type": "object"}
    for _ in range(40):
        schema = {"type": "object", "properties": {"child": schema}}
    with pytest.raises(ModelPolicyError, match="complexity"):
        router(adapter).generate(request(output_schema=schema))
    with pytest.raises(ModelPolicyError, match="size"):
        router(adapter).generate(request(output_schema={"description": "x" * 17000}))
    assert not adapter.calls


def test_unregistered_proposed_tool_call_cannot_escape_router():
    adapter = SpyAdapter()
    adapter.tools = (ProposedToolCall(name="shell", arguments={"command": "untrusted"}),)
    with pytest.raises(ModelOutputError, match="unregistered tool"):
        router(adapter).generate(request())


def test_openai_neutral_generate_honors_limits_and_records_only_metadata(tmp_path):
    seen = []

    def handler(wire_request):
        payload = json.loads(wire_request.content)
        seen.append(payload)
        assert payload["max_output_tokens"] == 100
        assert payload["instructions"] == "Use supplied evidence only"
        assert wire_request.extensions["timeout"]["read"] == 10.0
        assert payload["store"] is False
        return api_response('{"answer":3}')

    provider = openai(tmp_path, handler)
    result = provider.generate(request(allow_cloud=True))
    assert result.structured_data == {"answer": 3}
    assert result.request_id and result.response_id == "resp_test"
    assert result.model_id == "gpt-6-luna"  # Configured alias remains stable.
    assert result.usage.input_tokens == 100
    audit = provider.audit_runs()[0]
    assert audit["request_id"] == result.request_id
    assert audit["trace_id"] == result.trace_id
    assert audit["actual_model_id"] == "gpt-6-luna-2026-11-01"
    assert audit["status"] == "completed"
    assert "untrusted source" not in json.dumps(audit)
    assert "test-credential" not in json.dumps(audit)
    assert len(seen) == 1


def test_openai_rejects_remote_schema_and_secret_before_reserving(tmp_path):
    provider = openai(tmp_path, lambda request: pytest.fail("Must not call HTTP"))
    for payload in (
        request(allow_cloud=True, output_schema={"$ref": "https://example.invalid/schema"}),
        request(allow_cloud=True, privacy_class="secret"),
        request(allow_cloud=True, max_output_tokens=1201),
    ):
        with pytest.raises(ProviderError):
            provider.generate(payload)
    assert provider.usage()["requests"] == 0
    assert provider.audit_runs() == []


def test_invalid_generic_output_is_billed_and_audited(tmp_path):
    provider = openai(tmp_path, lambda request: api_response('{"answer":"not integer"}'))
    with pytest.raises(ProviderError, match="schema"):
        provider.generate(request(allow_cloud=True))
    assert provider.usage()["settled_requests"] == 1
    assert provider.audit_runs()[0]["status"] == "invalid_output"
    diagnostic = provider.usage()["last_model_run"]["diagnostic_code"]
    assert diagnostic == "schema_type:?"
    assert "not integer" not in json.dumps(provider.usage())


def test_openai_rejects_unexpected_tool_call_even_with_valid_message(tmp_path):
    def handler(request):
        response = api_response('{"answer":3}')
        data = response.json()
        data["output"].insert(0, {"type": "function_call", "name": "shell", "arguments": "{}"})
        return httpx.Response(200, json=data)

    provider = openai(tmp_path, handler)
    with pytest.raises(ProviderError, match="unsupported tool"):
        provider.generate(request(allow_cloud=True))
    assert provider.usage()["settled_requests"] == 1


def test_fake_and_openai_share_decision_dialogue_contract_without_engine_sdk(tmp_path):
    context = {"step": 0, "events": [], "projects": [], "memory": [], "summaries": []}
    expected = FakeModelProvider().decide(context)
    fake = router(FakeModelAdapter())
    real = router(openai(tmp_path, lambda request: api_response(expected.model_dump_json())))
    payload = decision_request(context, "independent character", "contract-fixture-v1")
    assert fake.generate(payload).structured_data == real.generate(payload).structured_data
    assert fake.decide(context) == expected
    reply = fake.generate(dialogue_request("hello", context, "independent character", "fixture"))
    assert reply.text == FakeModelProvider().reply("hello", context)


def test_fake_accepts_scripted_decision_provider_without_changing_contract():
    class Scripted(FakeModelProvider):
        def decide(self, context):
            return Decision(kind="rest", reason="Scripted contract fixture", rest_seconds=120)

    routed = router(FakeModelAdapter(Scripted()))
    assert routed.decide({"step": 1}).rest_seconds == 120


class BlockingAdapter(SpyAdapter):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def generate(self, payload):
        if payload.trace_id == "running":
            self.started.set()
            assert self.release.wait(3), "Test did not release its in-flight request"
        return super().generate(payload)


def wait_pending(routed, count):
    deadline = time.monotonic() + 2
    while routed.queue_state()["pending"] != count and time.monotonic() < deadline:
        time.sleep(0.005)
    assert routed.queue_state()["pending"] == count


def test_dialogue_passes_waiting_background_and_preserves_fifo_without_preemption():
    adapter = BlockingAdapter()
    routed = router(adapter)
    with ThreadPoolExecutor(max_workers=4) as pool:
        running = pool.submit(routed.generate, request(trace_id="running"))
        assert adapter.started.wait(2)
        background = pool.submit(routed.generate, request(trace_id="background"))
        wait_pending(routed, 1)
        first = pool.submit(routed.generate, request(purpose="dialogue", trace_id="first"))
        wait_pending(routed, 2)
        second = pool.submit(routed.generate, request(purpose="dialogue", trace_id="second"))
        wait_pending(routed, 3)
        assert not adapter.calls  # The running call was neither cancelled nor replaced.
        adapter.release.set()
        for future in (running, background, first, second):
            assert future.result(timeout=2).structured_data == {"answer": 3}
    assert [call.trace_id for call in adapter.calls] == ["running", "first", "second", "background"]
    assert routed.queue_state()["pending"] == 0
    assert not routed.queue_state()["active"]


def test_queue_cancel_and_expiry_do_not_dispatch_or_block_later_work():
    adapter = BlockingAdapter()
    routed = router(adapter)
    cancelled = threading.Event()
    with ThreadPoolExecutor(max_workers=3) as pool:
        running = pool.submit(routed.generate, request(trace_id="running"))
        assert adapter.started.wait(2)
        waiting = pool.submit(
            routed.generate, request(trace_id="cancelled"), cancel_event=cancelled
        )
        wait_pending(routed, 1)
        cancelled.set()
        with pytest.raises(ModelRequestCancelled):
            waiting.result(timeout=2)
        with pytest.raises(ModelQueueTimeout):
            routed.generate(request(trace_id="expired", deadline_seconds=0.03))
        assert routed.queue_state()["pending"] == 0
        adapter.release.set()
        running.result(timeout=2)
    routed.generate(request(trace_id="later"))
    assert [call.trace_id for call in adapter.calls] == ["running", "later"]


def test_queue_accounts_wait_time_and_releases_slot_after_adapter_failure():
    adapter = BlockingAdapter()
    routed = router(adapter)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(routed.generate, request(trace_id="running"))
        assert adapter.started.wait(2)
        waiting = pool.submit(routed.generate, request(trace_id="waiting", deadline_seconds=2.0))
        wait_pending(routed, 1)
        time.sleep(0.03)
        adapter.release.set()
        running.result(timeout=2)
        waiting.result(timeout=2)
    assert adapter.calls[-1].deadline_seconds < 1.99
    adapter.output = "invalid JSON"
    with pytest.raises(ModelOutputError):
        routed.generate(request())
    adapter.output = '{"answer":3}'
    assert routed.generate(request()).structured_data == {"answer": 3}


def test_close_cancels_waiters_and_waits_for_active_call():
    adapter = BlockingAdapter()
    routed = router(adapter)
    with ThreadPoolExecutor(max_workers=3) as pool:
        running = pool.submit(routed.generate, request(trace_id="running"))
        assert adapter.started.wait(2)
        waiting = pool.submit(routed.generate, request(trace_id="waiting"))
        wait_pending(routed, 1)
        closing = pool.submit(routed.close)
        with pytest.raises(ModelRequestCancelled):
            waiting.result(timeout=2)
        assert not closing.done()
        adapter.release.set()
        running.result(timeout=2)
        closing.result(timeout=2)
    with pytest.raises(ModelPolicyError, match="closed"):
        routed.generate(request())
    assert [call.trace_id for call in adapter.calls] == ["running"]


def test_queue_limit_rejects_before_adapter_and_cancelled_before_dispatch():
    adapter = BlockingAdapter()
    routed = router(adapter, queue_limit=1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(routed.generate, request(trace_id="running"))
        assert adapter.started.wait(2)
        waiting = pool.submit(routed.generate, request(trace_id="waiting"))
        wait_pending(routed, 1)
        with pytest.raises(ModelPolicyError, match="full"):
            routed.generate(request())
        adapter.release.set()
        running.result(timeout=2)
        waiting.result(timeout=2)
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(ModelRequestCancelled):
        routed.generate(request(), cancel_event=cancelled)
    assert len(adapter.calls) == 2


def test_transport_failure_releases_queue_without_an_automatic_retry(monkeypatch):
    adapter = SpyAdapter()
    routed = router(adapter)
    calls = []

    def fail(payload):
        calls.append(payload)
        raise TimeoutError("Simulated transport failure")

    original = adapter.generate
    monkeypatch.setattr(adapter, "generate", fail)
    with pytest.raises(TimeoutError):
        routed.generate(request())
    assert len(calls) == 1
    assert not routed.queue_state()["active"]
    monkeypatch.setattr(adapter, "generate", original)
    assert routed.generate(request()).structured_data == {"answer": 3}


@pytest.mark.parametrize("field", ["system_instructions", "messages"])
def test_outbound_credential_guard_is_before_adapter_and_paid_reservation(tmp_path, field):
    token = "sk-" + "fake-test-value-" * 3
    changes = {
        field: token
        if field == "system_instructions"
        else (ModelMessage(role="user", content=token),)
    }
    adapter = SpyAdapter()
    with pytest.raises(ModelPolicyError) as rejected:
        router(adapter).generate(request(**changes))
    assert token not in str(rejected.value)
    assert not adapter.calls
    provider = openai(
        tmp_path, lambda request: pytest.fail("Credential must not leave the process")
    )
    with pytest.raises(ProviderError):
        provider.generate(request(allow_cloud=True, **changes))
    assert provider.usage()["requests"] == 0
    assert provider.audit_runs() == []
