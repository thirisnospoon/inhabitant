"""Typed configuration. Readiness reports names of missing settings, never values."""

import math
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class Settings(BaseModel):
    provider: Literal["fake", "openai", "ollama"] = "fake"
    model: str = "gpt-6-luna"
    interval: float = Field(default=120, ge=1, le=86400)
    data_dir: Path = Path("data")
    world_id: str | None = None
    ollama_url: str = ""

    @classmethod
    def from_env(cls, data_dir: Path | None = None) -> "Settings":
        provider = os.getenv("MODEL_PROVIDER", "fake")
        return cls(
            provider=provider,
            model=os.getenv("OLLAMA_MODEL", "")
            if provider == "ollama"
            else os.getenv("OPENAI_MODEL", "gpt-6-luna"),
            interval=os.getenv("STEP_INTERVAL_SECONDS", "120"),
            data_dir=data_dir or Path(os.getenv("DATA_DIR", "data")),
            world_id=os.getenv("CHARACTER_WORLD_ID") or None,
            ollama_url=os.getenv("OLLAMA_BASE_URL", ""),
        )

    def missing(self) -> list[str]:
        if self.provider == "fake":
            return []
        if self.provider == "ollama":
            missing = []
            if not self.model.strip():
                missing.append("OLLAMA_MODEL")
            if not self.ollama_url:
                missing.append("OLLAMA_BASE_URL")
            else:
                from app.ollama import OllamaConfig

                try:
                    OllamaConfig(base_url=self.ollama_url, model=self.model or "unconfigured")
                except ValueError:
                    missing.append("OLLAMA_BASE_URL")
            for flag in ("OLLAMA_LOCAL_ONLY_CONFIRMED", "OLLAMA_STRUCTURED_OUTPUTS_VERIFIED"):
                if os.getenv(flag) != "1":
                    missing.append(flag)
            return missing
        missing = []
        key = os.getenv("OPENAI_API_KEY", "").strip()
        key_file = os.getenv("OPENAI_API_KEY_FILE", "")
        if not key and key_file:
            try:
                key = Path(key_file).read_text(encoding="utf-8-sig").strip()
            except OSError:
                pass
        if not key:
            missing.append("OPENAI_API_KEY")
        if not os.getenv("OPENAI_MODEL", "").strip():
            missing.append("OPENAI_MODEL")
        for name in (
            "DAILY_BUDGET_USD",
            "MONTHLY_BUDGET_USD",
            "OPENAI_INPUT_USD_PER_MILLION",
            "OPENAI_CACHED_INPUT_USD_PER_MILLION",
            "OPENAI_OUTPUT_USD_PER_MILLION",
        ):
            try:
                value = float(os.environ[name])
                if not math.isfinite(value) or value < 0 or (value == 0 and "CACHED" not in name):
                    raise ValueError
            except (KeyError, ValueError):
                missing.append(name)
        return missing


class ConfigurationRequired(RuntimeError):
    pass


class WaitingProvider:
    """Keep local UI and memory available while paid calls are not configured."""

    def __init__(self, name: str = "openai"):
        self.name = name

    def decide(self, context: dict):
        raise ConfigurationRequired("Для запуска модели заполните настройки выбранного провайдера.")

    def reply(self, text: str, context: dict) -> str:
        raise ConfigurationRequired("Модель ещё не настроена. Сообщение не отправлено провайдеру.")
