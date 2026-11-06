"""Versioned provider-neutral model DTOs. No SDK, transport, or world-state dependencies."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

ModelPurpose = Literal["dialogue", "decision", "reflection", "vision", "extraction"]
PrivacyClass = Literal["public", "user_authorized", "private", "secret"]
ContextKind = Literal["event", "project", "summary", "source", "media", "knowledge", "artifact"]


class FrozenDTO(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ModelMessage(FrozenDTO):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=100000)


class ContextRef(FrozenDTO):
    kind: ContextKind
    id: str = Field(min_length=1, max_length=200)


class MediaRef(FrozenDTO):
    kind: Literal["image", "audio"]
    id: str = Field(min_length=1, max_length=200)
    mime_type: str = Field(min_length=1, max_length=100)
    privacy_class: PrivacyClass = "private"
    allow_cloud: bool = False


class ToolDefinition(FrozenDTO):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    description: str = Field(max_length=1000)
    input_schema: dict[str, Any]


class ProposedToolCall(FrozenDTO):
    name: str = Field(min_length=1, max_length=100)
    arguments: dict[str, Any]


class ModelRequest(FrozenDTO):
    schema_version: Literal["1"] = "1"
    purpose: ModelPurpose
    system_instructions: str = Field(max_length=20000)
    messages: tuple[ModelMessage, ...] = Field(min_length=1, max_length=100)
    context_refs: tuple[ContextRef, ...] = Field(default=(), max_length=100)
    output_schema: dict[str, Any] | None = None
    schema_name: str = Field(default="response", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    media_refs: tuple[MediaRef, ...] = Field(default=(), max_length=8)
    tool_definitions: tuple[ToolDefinition, ...] = Field(default=(), max_length=16)
    max_output_tokens: int = Field(default=1200, ge=1, le=100000)
    deadline_seconds: float = Field(default=45.0, ge=0.001, le=600, allow_inf_nan=False)
    trace_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    privacy_class: PrivacyClass = "private"
    allow_cloud: bool = False
    data_classes: tuple[str, ...] = Field(default=(), max_length=16)
    prompt_version: str = Field(default="unspecified", max_length=100)
    reasoning_effort: str | None = Field(default=None, max_length=20)
    stream: bool = False


class ModelUsage(FrozenDTO):
    input_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost_usd: str | None = None
    accounting: str = "not_available"


class ModelResult(FrozenDTO):
    schema_version: Literal["1"] = "1"
    text: str = Field(max_length=100000)
    structured_data: dict[str, Any] | list[Any] | None = None
    proposed_tool_calls: tuple[ProposedToolCall, ...] = ()
    usage: ModelUsage = Field(default_factory=ModelUsage)
    provider_id: str = Field(min_length=1, max_length=100)
    model_id: str = Field(min_length=1, max_length=200)
    finish_reason: Literal["completed", "incomplete", "refused", "failed"]
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    response_id: str | None = Field(default=None, max_length=200)
    request_id: str | None = Field(default=None, max_length=200)
    trace_id: str = Field(min_length=1, max_length=100)
    diagnostics: tuple[str, ...] = ()


class ModelCapabilities(FrozenDTO):
    text: bool = True
    vision: bool = False
    audio: bool = False
    tools: bool = False
    structured_outputs: bool = False
    streaming: bool = False
    cloud: bool = False
    max_input_bytes: int = Field(ge=1)
    max_output_tokens: int = Field(ge=1)
    max_deadline_seconds: float = Field(ge=1, allow_inf_nan=False)
    privacy_classes: tuple[PrivacyClass, ...] = ("public", "user_authorized", "private")
    reasoning_efforts: tuple[str, ...] = ()


class ModelAdapter(Protocol):
    name: str
    model_id: str

    def capabilities(self) -> ModelCapabilities: ...

    def generate(self, request: ModelRequest) -> ModelResult: ...
