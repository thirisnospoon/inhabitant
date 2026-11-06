"""Native local-only Ollama transport; no model downloads, cloud routing, or retries.

The deployment must set OLLAMA_NO_CLOUD=1 on its explicitly configured server.
Capabilities describe a verified operator profile, not inferred model-name features.
The adapter never probes, installs, or silently substitutes a model.

Protocol references (checked 2026-11-06):
https://docs.ollama.com/api/chat
https://docs.ollama.com/capabilities/structured-outputs
https://docs.ollama.com/modelfile
https://docs.ollama.com/faq
"""

import ipaddress
import json
import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from app.domain import ProviderUnavailable
from app.model_contracts import ModelCapabilities, ModelRequest, ModelResult, ModelUsage
from app.provider_registry import ModelOutputError, validate_request, validate_structured


class OllamaError(ProviderUnavailable):
    failure_code = "ollama_unavailable"
    public_message = "Локальная модель Ollama не выполнила запрос; автоматического повтора нет."


def _service_url(value: str) -> str:
    """Accept a configured local service origin, never a model-selected public URL."""
    try:
        if not isinstance(value, str):
            raise TypeError
        parsed = urlsplit(value)
        hostname = parsed.hostname or ""
        port = parsed.port
        if (
            parsed.scheme not in {"http", "https"}
            or not hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
            or any(char.isspace() or ord(char) < 32 for char in value)
            or "\\" in value
            or "%" in value
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            # A DNS name is a trusted deployment-selected service address. Public
            # names and special metadata names are deliberately not configurable.
            if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", hostname):
                raise ValueError from None
            if "." in hostname and not hostname.endswith((".internal", ".localhost")):
                raise ValueError from None
            if hostname.lower() in {"metadata", "metadata.google.internal"}:
                raise ValueError from None
        else:
            local_networks = (
                ipaddress.ip_network("10.0.0.0/8"),
                ipaddress.ip_network("172.16.0.0/12"),
                ipaddress.ip_network("192.168.0.0/16"),
                ipaddress.ip_network("fc00::/7"),
            )
            if not address.is_loopback and not any(
                address in network for network in local_networks
            ):
                raise ValueError
    except (ValueError, TypeError):
        raise ValueError(
            "Ollama requires an explicit local service origin without credentials"
        ) from None
    return value.rstrip("/")


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    model: str
    structured_outputs: bool = False
    max_input_bytes: int = 24000
    max_output_tokens: int = 1200
    timeout_seconds: float = 120.0
    context_tokens: int = 32768
    max_response_bytes: int = 512000

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", _service_url(self.base_url))
        if (
            not isinstance(self.model, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,199}", self.model)
            or "://" in self.model
            or ".." in self.model
            or self.model.lower().endswith((":cloud", "-cloud"))
        ):
            raise ValueError("A local Ollama model name must be explicitly configured")
        integer_limits = (
            (self.max_input_bytes, 1024, 100000),
            (self.max_output_tokens, 1, 100000),
            (self.context_tokens, 1024, 131072),
            (self.max_response_bytes, 1024, 1000000),
        )
        if any(
            type(value) is not int or not low <= value <= high
            for value, low, high in integer_limits
        ):
            raise ValueError("Invalid local model resource limits")
        if (
            type(self.structured_outputs) is not bool
            or type(self.timeout_seconds) not in {int, float}
            or not math.isfinite(self.timeout_seconds)
            or not 1 <= self.timeout_seconds <= 600
        ):
            raise ValueError("Invalid local model profile")


def _count(data: dict[str, Any], field: str) -> int | None:
    value = data.get(field)
    if value is not None and (type(value) is not int or value < 0):
        raise ModelOutputError("Ollama returned invalid token usage")
    return value


class OllamaAdapter:
    name = "ollama"

    def __init__(self, config: OllamaConfig, *, client: httpx.Client | None = None) -> None:
        self.config = config
        self.model_id = config.model
        self.client = client or httpx.Client(
            transport=httpx.HTTPTransport(retries=0),
            trust_env=False,
            follow_redirects=False,
        )
        self._lock = threading.Lock()
        self._requests = 0
        self._completed = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._unknown_usage = 0
        self.last_run: dict[str, Any] = {}

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(
            structured_outputs=self.config.structured_outputs,
            max_input_bytes=self.config.max_input_bytes,
            max_output_tokens=self.config.max_output_tokens,
            max_deadline_seconds=float(self.config.timeout_seconds),
            # Vision, tools, audio, streaming and model-specific thinking controls
            # remain unsupported even if a chosen model happens to support them.
        )

    def generate(self, request: ModelRequest) -> ModelResult:
        validate_request(request, self.capabilities())
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": request.system_instructions},
                *[
                    {"role": message.role, "content": message.content}
                    for message in request.messages
                ],
            ],
            "stream": False,
            "options": {
                "num_predict": request.max_output_tokens,
                "num_ctx": self.config.context_tokens,
            },
        }
        if request.output_schema is not None:
            payload["format"] = request.output_schema
            payload["options"]["temperature"] = 0
        wire = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(wire) > self.config.max_input_bytes:
            raise OllamaError("Ollama request exceeds the configured input limit")
        # Ollama can truncate history to num_ctx. This deliberately conservative
        # byte upper estimate plus framing avoids silently dropping evidence.
        if len(wire) + request.max_output_tokens + 1024 > self.config.context_tokens:
            raise OllamaError("Ollama request may exceed the configured context window")
        started = time.monotonic()
        deadline = started + request.deadline_seconds
        request_id = uuid4().hex
        run = {
            "request_id": request_id,
            "trace_id": request.trace_id,
            "provider_id": self.name,
            "model_id": self.model_id,
            "purpose": request.purpose,
            "prompt_version": request.prompt_version,
            "status": "started",
        }
        with self._lock:
            self._requests += 1
            self._unknown_usage += 1
            self.last_run = run
        try:
            data = self._request(wire, deadline)
            result = self._result(data, request, request_id, started)
        except (OllamaError, ModelOutputError):
            with self._lock:
                self.last_run = {**run, "status": "failed"}
            raise
        with self._lock:
            self._completed += int(result.finish_reason == "completed")
            self._input_tokens += result.usage.input_tokens or 0
            self._output_tokens += result.usage.output_tokens or 0
            self._unknown_usage -= int(
                result.usage.input_tokens is not None and result.usage.output_tokens is not None
            )
            self.last_run = {
                **run,
                "status": result.finish_reason,
                "actual_model_id": data["model"],
                "latency_ms": result.latency_ms,
            }
        return result

    def _request(self, wire: bytes, deadline: float) -> dict[str, Any]:
        try:
            with self.client.stream(
                "POST",
                self.config.base_url + "/api/chat",
                content=wire,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "Accept-Encoding": "identity",
                },
                follow_redirects=False,
                timeout=max(0.001, deadline - time.monotonic()),
            ) as response:
                # Neither redirect locations nor raw error bodies enter exceptions.
                if response.status_code != 200:
                    raise OllamaError("Ollama returned an unsuccessful HTTP status")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ModelOutputError("Compressed Ollama responses are unsupported")
                length = response.headers.get("content-length")
                if length is not None and (
                    not length.isdecimal() or int(length) > self.config.max_response_bytes
                ):
                    raise ModelOutputError("Ollama response exceeds the configured size limit")
                if (
                    response.headers.get("content-type", "").split(";", 1)[0].strip()
                    != "application/json"
                ):
                    raise ModelOutputError("Ollama did not return a JSON response")
                body = bytearray()
                for chunk in response.iter_bytes(chunk_size=8192):
                    if time.monotonic() >= deadline:
                        raise OllamaError("Ollama request deadline exceeded")
                    body.extend(chunk)
                    if len(body) > self.config.max_response_bytes:
                        raise ModelOutputError("Ollama response exceeds the configured size limit")
                if time.monotonic() >= deadline:
                    raise OllamaError("Ollama request deadline exceeded")
                data = json.loads(body)
        except httpx.HTTPError:
            raise OllamaError("Ollama transport failed; request was not retried") from None
        except (ValueError, UnicodeError):
            raise ModelOutputError("Ollama returned invalid JSON") from None
        if not isinstance(data, dict):
            raise ModelOutputError("Ollama response must be an object")
        return data

    def _result(
        self, data: dict[str, Any], request: ModelRequest, request_id: str, started: float
    ) -> ModelResult:
        actual_model = data.get("model")
        accepted_models = {self.model_id}
        if ":" not in self.model_id:
            accepted_models.add(self.model_id + ":latest")
        if not isinstance(actual_model, str) or actual_model not in accepted_models:
            raise ModelOutputError("Ollama response model does not match the configured profile")
        if data.get("remote_host") or data.get("remote_model") or data.get("error"):
            raise ModelOutputError("Ollama returned a remote-model or error response")
        reason = data.get("done_reason")
        if (
            data.get("done") is not True
            or not isinstance(reason, str)
            or reason not in {"stop", "length"}
        ):
            raise ModelOutputError("Ollama did not return a recognized final response")
        message = data.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ModelOutputError("Ollama response is not an assistant message")
        if message.get("tool_calls") or data.get("tool_calls"):
            raise ModelOutputError("Ollama returned unsupported tool calls")
        text = message.get("content")
        if not isinstance(text, str) or not text.strip() or len(text) > 100000:
            raise ModelOutputError("Ollama returned invalid or empty text")
        input_tokens = _count(data, "prompt_eval_count")
        cached_tokens = _count(data, "prompt_eval_cached_count")
        output_tokens = _count(data, "eval_count")
        if cached_tokens is not None and input_tokens is not None and cached_tokens > input_tokens:
            raise ModelOutputError("Ollama returned inconsistent cached token usage")
        if output_tokens is not None and output_tokens > request.max_output_tokens:
            raise ModelOutputError("Ollama exceeded the requested output token limit")
        complete = data["done_reason"] == "stop"
        structured = (
            validate_structured(text, request.output_schema)
            if complete and request.output_schema is not None
            else None
        )
        return ModelResult(
            text=text,
            structured_data=structured,
            provider_id=self.name,
            model_id=self.model_id,
            finish_reason="completed" if complete else "incomplete",
            latency_ms=(time.monotonic() - started) * 1000,
            request_id=request_id,
            trace_id=request.trace_id,
            usage=ModelUsage(
                input_tokens=input_tokens,
                cached_input_tokens=cached_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd="0",
                accounting="local inference; excludes hardware, electricity and hosting costs",
            ),
        )

    def usage(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests": self._requests,
                "completed_requests": self._completed,
                "input_tokens": self._input_tokens,
                "output_tokens": self._output_tokens,
                "tokens": self._input_tokens + self._output_tokens,
                "requests_with_unknown_usage": self._unknown_usage,
                "cost_usd": "0",
                "accounting": "local inference; known token counts only; infrastructure costs excluded",
            }

    def close(self) -> None:
        self.client.close()
