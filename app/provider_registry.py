"""Capability/privacy policy and normalized routing, independent of HTTP adapters."""

import heapq
import json
import threading
import time
from typing import Any, Literal
from uuid import uuid4

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from pydantic import Field
from referencing import Registry
from referencing.exceptions import NoSuchResource

from app.domain import Decision, FakeModelProvider, ModelProvider, ProviderUnavailable
from app.model_contracts import (
    ContextKind,
    ContextRef,
    FrozenDTO,
    ModelAdapter,
    ModelCapabilities,
    ModelMessage,
    ModelPurpose,
    ModelRequest,
    ModelResult,
    ModelUsage,
)
from app.security import InputRejected, reject_credentials


class ModelPolicyError(ProviderUnavailable):
    failure_code = "model_policy_rejected"
    public_message = "Запрос не соответствует возможностям модели или политике приватности."


class ModelOutputError(ProviderUnavailable):
    failure_code = "model_invalid_output"
    public_message = "Ответ модели не прошёл проверку контракта."

    def __init__(self, message: str, *, diagnostic_code: str = "invalid_structure") -> None:
        super().__init__(message)
        self.diagnostic_code = diagnostic_code


class ModelQueueTimeout(ProviderUnavailable):
    failure_code = "model_queue_deadline"
    public_message = "Срок ожидания модели истёк; запрос не был начат."


class ModelRequestCancelled(ProviderUnavailable):
    failure_code = "model_request_cancelled"
    public_message = "Запрос отменён до начала обращения к модели."


def checked_schema(schema: dict[str, Any]) -> Draft202012Validator:
    """No external references, bounded schema complexity, never remote retrieval."""
    if len(json.dumps(schema, ensure_ascii=False).encode()) > 16000:
        raise ModelPolicyError("Output schema exceeds the local size limit")
    nodes = 0

    def inspect(value: Any, depth: int = 0) -> None:
        nonlocal nodes
        nodes += 1
        if depth > 32 or nodes > 5000:
            raise ModelPolicyError("Output schema exceeds the local complexity limit")
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"$ref", "$dynamicRef", "$recursiveRef"} and (
                    not isinstance(item, str) or (item != "#" and not item.startswith("#/"))
                ):
                    raise ModelPolicyError("External or anchored schema references are disabled")
                if key == "$id":
                    raise ModelPolicyError("Output schema resource identifiers are disabled")
                inspect(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                inspect(item, depth + 1)

    inspect(schema)
    try:
        Draft202012Validator.check_schema(schema)
        # A new empty referencing Registry has a fail-closed retriever, unlike
        # jsonschema's legacy resolver which could fetch a remote reference.
        return Draft202012Validator(schema, registry=Registry())
    except SchemaError:
        raise ModelPolicyError("Output schema is invalid") from None


def validate_structured(text: str, schema: dict[str, Any]) -> dict[str, Any] | list[Any]:
    validator = checked_schema(schema)
    try:
        data = json.loads(text)
        validator.validate(data)
    except ValidationError as exc:
        # Record only fixed software field names and validator names, never an
        # instance value, arbitrary output key, or jsonschema's verbose message.
        fields = set(Decision.model_fields) | {
            "goal",
            "steps",
            "next_step",
            "open_questions",
            "pause_reason",
            "status",
        }
        path = [
            str(part)
            if type(part) is int and 0 <= part <= 1000
            else part
            if isinstance(part, str) and part in fields
            else "?"
            for part in list(exc.absolute_path)[:6]
        ]
        if (
            exc.validator == "required"
            and isinstance(exc.instance, dict)
            and isinstance(exc.validator_value, list)
        ):
            path.extend(
                sorted(
                    field
                    for field in exc.validator_value
                    if field in fields and field not in exc.instance
                )[:6]
            )
        validators = {
            "type",
            "required",
            "enum",
            "const",
            "minLength",
            "maxLength",
            "pattern",
            "minimum",
            "maximum",
            "additionalProperties",
            "anyOf",
            "oneOf",
            "minItems",
            "maxItems",
        }
        kind = exc.validator if exc.validator in validators else "constraint"
        raise ModelOutputError(
            "Model output failed JSON schema validation",
            diagnostic_code="schema_" + kind + ":" + ".".join(path),
        ) from None
    except ValueError:
        raise ModelOutputError(
            "Model output failed JSON schema validation", diagnostic_code="invalid_json"
        ) from None
    except (NoSuchResource, RecursionError):
        raise ModelOutputError("Model output failed JSON schema validation") from None
    except Exception:  # noqa: BLE001 - reference resolution exceptions may contain source text
        raise ModelOutputError("Model output schema could not be resolved locally") from None
    if not isinstance(data, (dict, list)):
        raise ModelOutputError("Structured output must be an object or array")
    return data


def validate_request(request: ModelRequest, capabilities: ModelCapabilities) -> None:
    """Fail before an adapter, reservation, or network call can run."""
    try:
        reject_credentials(request.model_dump_json())
    except InputRejected:
        raise ModelPolicyError("Model request contains a credential-shaped value") from None
    if not capabilities.text:
        raise ModelPolicyError("This route does not support text")
    if request.purpose == "vision" and not capabilities.vision:
        raise ModelPolicyError("Vision is unsupported by this route")
    if request.privacy_class not in capabilities.privacy_classes:
        raise ModelPolicyError("The route does not accept this privacy class")
    if capabilities.cloud and not request.allow_cloud:
        raise ModelPolicyError("Cloud processing is not authorized for this request")
    if request.max_output_tokens > capabilities.max_output_tokens:
        raise ModelPolicyError("Requested output exceeds the configured model limit")
    if request.deadline_seconds > capabilities.max_deadline_seconds:
        raise ModelPolicyError("Requested deadline exceeds the configured model limit")
    if (
        request.reasoning_effort is not None
        and request.reasoning_effort not in capabilities.reasoning_efforts
    ):
        raise ModelPolicyError("Requested reasoning control is unsupported")
    if request.stream and not capabilities.streaming:
        raise ModelPolicyError("Streaming is unsupported by this route")
    if request.tool_definitions and not capabilities.tools:
        raise ModelPolicyError("Tool calls are unsupported by this route")
    if request.output_schema is not None:
        if not capabilities.structured_outputs:
            raise ModelPolicyError("Structured output is unsupported by this route")
        checked_schema(request.output_schema)
    for media in request.media_refs:
        if (media.kind == "image" and not capabilities.vision) or (
            media.kind == "audio" and not capabilities.audio
        ):
            raise ModelPolicyError("Requested media capability is unsupported")
        if media.privacy_class not in capabilities.privacy_classes:
            raise ModelPolicyError("Media privacy class is not accepted by this route")
        if capabilities.cloud and not media.allow_cloud:
            raise ModelPolicyError("Cloud processing of this media is not authorized")
    if len(request.model_dump_json().encode()) > capabilities.max_input_bytes:
        raise ModelPolicyError("Model request exceeds the configured input size limit")


CapabilityName = Literal["text", "vision", "audio", "tools", "structured_outputs", "streaming"]


class ProviderRoute(FrozenDTO):
    provider_id: str = Field(min_length=1, max_length=100)
    model_id: str = Field(min_length=1, max_length=200)
    required_capabilities: tuple[CapabilityName, ...] = ()


class ModelPolicy(FrozenDTO):
    version: Literal["1"] = "1"
    routes: dict[ModelPurpose, ProviderRoute]


class ProviderRegistry:
    def __init__(self) -> None:
        self._adapters: dict[str, ModelAdapter] = {}

    def register(self, provider_id: str, adapter: ModelAdapter) -> None:
        if provider_id != adapter.name or provider_id in self._adapters:
            raise ModelPolicyError("Provider identity is inconsistent or already registered")
        self._adapters[provider_id] = adapter

    def get(self, provider_id: str) -> ModelAdapter:
        try:
            return self._adapters[provider_id]
        except KeyError:
            raise ModelPolicyError("No adapter is registered for this route") from None


def context_refs(context: dict[str, Any]) -> tuple[ContextRef, ...]:
    refs: list[ContextRef] = []
    collections: tuple[tuple[str, ContextKind], ...] = (
        ("events", "event"),
        ("memory", "event"),
        ("projects", "project"),
        ("summaries", "summary"),
        ("sources", "source"),
        ("library", "source"),
    )
    for collection, kind in collections:
        for item in context.get(collection, [])[:20]:
            if isinstance(item, dict) and item.get("id") is not None:
                refs.append(ContextRef(kind=kind, id=str(item["id"])[:200]))
                passport = item.get("passport") if kind == "project" else None
                if isinstance(passport, dict) and passport.get("source_event_id") is not None:
                    refs.append(ContextRef(kind="event", id=str(passport["source_event_id"])[:200]))
    for excerpt in context.get("source_excerpts", [])[:20]:
        if not isinstance(excerpt, dict):
            continue
        if excerpt.get("source_id") is not None:
            refs.append(ContextRef(kind="source", id=str(excerpt["source_id"])[:200]))
        if excerpt.get("source_event_id") is not None:
            refs.append(ContextRef(kind="event", id=str(excerpt["source_event_id"])[:200]))
    for item in context.get("knowledge", [])[:20]:
        if not isinstance(item, dict) or not item.get("knowledge_id"):
            continue
        identifier = str(item["knowledge_id"]) + ":" + str(item.get("version", "latest"))
        refs.append(ContextRef(kind="knowledge", id=identifier[:200]))
    for item in context.get("artifacts", [])[:20]:
        if isinstance(item, dict) and item.get("id"):
            refs.append(ContextRef(kind="artifact", id=str(item["id"])[:200]))
    # References contain IDs only; no original context or media bodies are logged.
    return tuple({(ref.kind, ref.id): ref for ref in refs}.values())[:100]


def string_length_limits(schema: dict[str, Any]) -> dict[str, str]:
    """Length limits that OpenAI strict mode does not enforce during decoding.

    Structured Outputs guarantee types, enums, patterns and numeric bounds, but
    minLength/maxLength are only checked locally afterwards, so the model must be
    told about them explicitly.
    """
    limits: dict[str, str] = {}

    def walk(node: dict[str, Any], prefix: str) -> None:
        for name, prop in node.get("properties", {}).items():
            target = prop.get("items", prop) if prop.get("type") == "array" else prop
            if "maxLength" in target:
                low = target.get("minLength", 0)
                label = prefix + name + ("[]" if target is not prop else "")
                limits[label] = f"{low}..{target['maxLength']} chars"

    walk(schema, "")
    for name, definition in schema.get("$defs", {}).items():
        if name == "ProjectPlan":
            walk(definition, "plan.")
        elif name == "Appraisal":
            walk(definition, "appraisal.")
        elif name == "DeskChange":
            walk(definition, "desk.")
        elif name == "MemoryNote":
            walk(definition, "memory_note.")
    return limits


# Prompt caching reuses an identical request prefix, so parts that change slowly
# (policies, self-description, beliefs, library) come first and parts that change
# every moment (events, signals, time) come last. The content is unchanged.
STABLE_FIRST = (
    "available_actions",
    "appraisal_policy",
    "mind_policy",
    "repeat_policy",
    "context_policy",
    "how_your_memory_works",
    "character",
    "self",
    "beliefs",
    "open_questions",
    "lessons",
    "visitor",
    "autobiography",
    "last_dream",
    "last_week_reflection",
    "world_today",
    "library",
    "knowledge",
    "artifacts",
    "summaries",
    "anthology",
    "desk",
    "interests",
    "projects",
)
VOLATILE_LAST = (
    "network",
    "context_truncated",
    "artifact_reads",
    "own_appraisals",
    "affect",
    "time_sense",
    "reading",
    "old_work",
    "letters",
    "train_of_thought",
    "last_expectation",
    "reminders",
    "associations",
    "memory",
    "source_excerpts",
    "events",
    "messages",
    "life_state",
    "world_events",
    "candidate_intentions",
    "contact",
    "sleep",
    "you_are",
    "step",
    "current_activity",
    "paused",
    "wake_at",
    "now",
)


def cache_friendly(context: dict[str, Any]) -> dict[str, Any]:
    """Same keys and values, reordered so the stable prefix is as long as possible."""
    head = [key for key in STABLE_FIRST if key in context]
    tail = [key for key in VOLATILE_LAST if key in context]
    placed = set(head) | set(tail)
    middle = sorted(key for key in context if key not in placed)
    return {key: context[key] for key in (*head, *middle, *tail)}


# The provider caches the instructions prefix across calls, but not a partly
# matching user message. So the slow part of the context is appended to the
# instructions. Only the resident's own records and fixed rules go there; any
# text from outside (sources, web, fragments quoted from them) stays in the
# user message, so it never gains the weight of instructions.
STANDING_KEYS = (
    "available_actions",
    "appraisal_policy",
    "mind_policy",
    "repeat_policy",
    "context_policy",
    "how_your_memory_works",
    "character",
    "self",
    "beliefs",
    "open_questions",
    "lessons",
    "visitor",
    "autobiography",
    "last_dream",
    "last_week_reflection",
)
STANDING_MARKER = (
    "\n\nSTANDING CONTEXT (part of your context, kept here because it changes slowly: "
    "your own records about yourself and the rules of this world; the rest of the context "
    "is in the message):\n"
)


def split_context(context: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    ordered = cache_friendly(context)
    standing = {key: ordered[key] for key in STANDING_KEYS if key in ordered}
    rest = {key: value for key, value in ordered.items() if key not in standing}
    return standing, rest


def with_standing(system: str, standing: dict[str, Any], extra: dict[str, Any]) -> str:
    return system + STANDING_MARKER + json.dumps({**extra, **standing}, ensure_ascii=False)


def merged_payload(request: ModelRequest) -> dict[str, Any]:
    """Join the standing part and the message back into one payload (fakes and tests)."""
    payload: dict[str, Any] = {}
    context: dict[str, Any] = {}
    if STANDING_MARKER in request.system_instructions:
        standing = json.loads(request.system_instructions.split(STANDING_MARKER, 1)[1])
        if not isinstance(standing, dict):
            raise TypeError
        for key in ("task", "string_length_limits"):
            if key in standing:
                payload[key] = standing.pop(key)
        context.update(standing)
    for message in request.messages:
        part = json.loads(message.content)
        if not isinstance(part, dict):
            raise TypeError
        value = part.pop("context", {})
        if not isinstance(value, dict):
            raise TypeError
        context.update(value)
        payload.update(part)
    payload["context"] = context
    return payload


def decision_request(
    context: dict[str, Any],
    system: str,
    prompt_version: str,
    *,
    max_output_tokens: int = 1200,
    deadline_seconds: float = 45.0,
    reasoning_effort: str | None = None,
) -> ModelRequest:
    standing, rest = split_context(context)
    return ModelRequest(
        purpose="decision",
        system_instructions=with_standing(
            system,
            standing,
            {
                "task": "Choose one autonomous action",
                "string_length_limits": string_length_limits(Decision.model_json_schema()),
            },
        ),
        messages=(
            ModelMessage(role="user", content=json.dumps({"context": rest}, ensure_ascii=False)),
        ),
        context_refs=context_refs(context),
        output_schema=Decision.model_json_schema(),
        schema_name="decision",
        max_output_tokens=max_output_tokens,
        deadline_seconds=deadline_seconds,
        trace_id=uuid4().hex,
        privacy_class="user_authorized",
        allow_cloud=True,
        data_classes=("selected_events", "selected_artifacts", "selected_messages", "world_state"),
        prompt_version=prompt_version,
        reasoning_effort=reasoning_effort,
    )


def dialogue_request(
    text: str,
    context: dict[str, Any],
    system: str,
    prompt_version: str,
    *,
    max_output_tokens: int = 1200,
    deadline_seconds: float = 45.0,
    reasoning_effort: str | None = None,
    task: str = "Reply naturally to the visitor; you may disagree or decline. Do not claim an action was executed.",
) -> ModelRequest:
    standing, rest = split_context(context)
    return ModelRequest(
        purpose="dialogue",
        system_instructions=with_standing(system, standing, {"task": task}),
        messages=(
            ModelMessage(
                role="user",
                content=json.dumps({"context": rest, "message": text}, ensure_ascii=False),
            ),
        ),
        context_refs=context_refs(context),
        max_output_tokens=max_output_tokens,
        deadline_seconds=deadline_seconds,
        trace_id=uuid4().hex,
        privacy_class="user_authorized",
        allow_cloud=True,
        data_classes=("conversation", "selected_events", "selected_artifacts", "world_state"),
        prompt_version=prompt_version,
        reasoning_effort=reasoning_effort,
    )


class ModelRouter:
    """Role routing plus the legacy decision/dialogue facade used by the life engine."""

    def __init__(
        self,
        registry: ProviderRegistry,
        policy: ModelPolicy,
        *,
        system_instructions: str = "",
        dialogue_instructions: str = "",
        prompt_version: str = "unspecified",
        queue_limit: int = 64,
    ) -> None:
        if queue_limit < 1:
            raise ValueError("queue_limit must be positive")
        self.registry, self.policy = registry, policy
        self.system_instructions, self.prompt_version = system_instructions, prompt_version
        self.dialogue_instructions = dialogue_instructions or system_instructions
        self._condition = threading.Condition()
        self._queue: list[tuple[int, int, ModelPurpose]] = []
        self._sequence = 0
        self._active = False
        self._closed = False
        self._queue_limit = queue_limit

    def _adapter(self, purpose: ModelPurpose) -> ModelAdapter:
        route = self.policy.routes.get(purpose)
        if route is None:
            raise ModelPolicyError("No model route is configured for this purpose")
        adapter = self.registry.get(route.provider_id)
        if adapter.model_id != route.model_id:
            raise ModelPolicyError("Configured route model does not match the adapter")
        caps = adapter.capabilities()
        if any(not getattr(caps, capability) for capability in route.required_capabilities):
            raise ModelPolicyError("The route lacks a required capability")
        return adapter

    @property
    def name(self) -> str:
        return self._adapter("decision").name

    def queue_state(self) -> dict[str, Any]:
        """Content-free operational snapshot; no prompts, trace IDs, or credentials."""
        with self._condition:
            return {
                "active": self._active,
                "pending": len(self._queue),
                "pending_dialogue": sum(item[2] == "dialogue" for item in self._queue),
                "closed": self._closed,
            }

    def generate(
        self, request: ModelRequest, *, cancel_event: threading.Event | None = None
    ) -> ModelResult:
        """Serialize adapters, giving dialogue priority over waiting background work.

        Priority never interrupts an in-flight adapter call. Deadline includes queue
        time; only the remaining time is passed to the adapter. Cancellation applies
        before dispatch only, so an uncertain paid response is never reported as an
        unsent request. FIFO order is retained within each priority.
        """
        deadline = time.monotonic() + request.deadline_seconds
        adapter = self._adapter(request.purpose)
        validate_request(request, adapter.capabilities())
        with self._condition:
            if self._closed:
                raise ModelPolicyError("Model router is closed")
            if len(self._queue) >= self._queue_limit:
                raise ModelPolicyError("Model request queue is full")
            ticket = (0 if request.purpose == "dialogue" else 1, self._sequence, request.purpose)
            self._sequence += 1
            heapq.heappush(self._queue, ticket)
            try:
                while True:
                    if self._closed or (cancel_event is not None and cancel_event.is_set()):
                        raise ModelRequestCancelled("Model request cancelled before dispatch")
                    remaining = deadline - time.monotonic()
                    if remaining < 0.001:
                        raise ModelQueueTimeout(
                            "Insufficient deadline remains to dispatch a request"
                        )
                    if not self._active and self._queue[0] == ticket:
                        heapq.heappop(self._queue)
                        self._active = True
                        break
                    self._condition.wait(timeout=min(remaining, 0.1))
            except BaseException:
                self._queue.remove(ticket)
                heapq.heapify(self._queue)
                self._condition.notify_all()
                raise
        try:
            return self._generate(
                adapter, request.model_copy(update={"deadline_seconds": remaining})
            )
        finally:
            with self._condition:
                self._active = False
                self._condition.notify_all()

    def _generate(self, adapter: ModelAdapter, request: ModelRequest) -> ModelResult:
        result = adapter.generate(request)
        if (
            result.provider_id != adapter.name
            or result.model_id != adapter.model_id
            or result.trace_id != request.trace_id
        ):
            raise ModelOutputError("Adapter result provenance does not match its route")
        if result.finish_reason != "completed":
            raise ModelOutputError("The model did not complete this request")
        if result.proposed_tool_calls and not request.tool_definitions:
            raise ModelOutputError("The model proposed an unregistered tool")
        allowed_tools = {definition.name for definition in request.tool_definitions}
        if any(call.name not in allowed_tools for call in result.proposed_tool_calls):
            raise ModelOutputError("The model proposed an unregistered tool")
        if request.output_schema is not None:
            data = validate_structured(result.text, request.output_schema)
            result = result.model_copy(update={"structured_data": data})
        return result

    def _limits(self, purpose: ModelPurpose) -> dict[str, Any]:
        caps = self._adapter(purpose).capabilities()
        return {
            "max_output_tokens": caps.max_output_tokens,
            "deadline_seconds": caps.max_deadline_seconds,
        }

    def decide(self, context: dict[str, Any]) -> Decision:
        result = self.generate(
            decision_request(
                context, self.system_instructions, self.prompt_version, **self._limits("decision")
            )
        )
        return Decision.model_validate_json(result.text)

    def muse(self, context: dict[str, Any]) -> str:
        """One free thought while resting: small context, no schema, no action."""
        from app.mind import WANDER_SYSTEM

        return self.generate(
            dialogue_request(
                "",
                context,
                WANDER_SYSTEM,
                self.prompt_version,
                task="Let one thought come while you rest.",
                **self._limits("dialogue"),
            )
        ).text

    def reply(self, text: str, context: dict[str, Any]) -> str:
        return self.generate(
            dialogue_request(
                text,
                context,
                self.dialogue_instructions,
                self.prompt_version,
                **self._limits("dialogue"),
            )
        ).text

    def usage(self) -> dict[str, Any]:
        adapter = self._adapter("decision")
        return (
            adapter.usage()
            if hasattr(adapter, "usage")
            else {"requests": 0, "tokens": 0, "cost_usd": "0"}
        )

    def pending_request_ids(self) -> list[str]:
        ids = []
        for provider_id in {route.provider_id for route in self.policy.routes.values()}:
            adapter = self.registry.get(provider_id)
            if hasattr(adapter, "pending_request_ids"):
                ids.extend(adapter.pending_request_ids())
        return sorted(set(ids))

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            while self._active:
                self._condition.wait()
        for provider_id in {route.provider_id for route in self.policy.routes.values()}:
            adapter = self.registry.get(provider_id)
            if hasattr(adapter, "close"):
                adapter.close()


class FakeModelAdapter:
    """Deterministic contract adapter; scripted providers can exercise real transitions."""

    model_id = "deterministic-fake-v1"

    def __init__(self, provider: ModelProvider | None = None) -> None:
        self.provider = provider or FakeModelProvider()
        self.name = self.provider.name

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            structured_outputs=True,
            max_input_bytes=100000,
            max_output_tokens=1200,
            max_deadline_seconds=120.0,
        )

    def generate(self, request: ModelRequest) -> ModelResult:
        validate_request(request, self.capabilities())
        started = time.perf_counter()
        try:
            payload = merged_payload(request)
            context = payload.get("context", {})
            if not isinstance(context, dict):
                raise TypeError
            if request.purpose in {"decision", "reflection"}:
                text = self.provider.decide(context).model_dump_json()
            elif request.purpose == "dialogue":
                text = self.provider.reply(payload.get("message", ""), context)
            else:
                raise ModelPolicyError("Fake adapter does not implement this purpose")
        except (ValueError, KeyError, TypeError):
            raise ModelOutputError("Fake request is not a supported fixture") from None
        structured = (
            validate_structured(text, request.output_schema) if request.output_schema else None
        )
        return ModelResult(
            text=text,
            structured_data=structured,
            provider_id=self.name,
            model_id=self.model_id,
            finish_reason="completed",
            latency_ms=(time.perf_counter() - started) * 1000,
            trace_id=request.trace_id,
            usage=ModelUsage(
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                estimated_cost_usd="0",
                accounting="deterministic fake; no billing",
            ),
            diagnostics=("simulation",),
        )
