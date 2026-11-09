"""Provider-neutral decisions. Only validated decisions may change the world."""

from typing import Annotated, Any, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.mind import DeskChange, MemoryNote
from app.projects import ProjectPlan


class ProviderUnavailable(RuntimeError):
    """Provider failures may expose only a fixed, reviewed public diagnostic."""

    failure_code = "provider_unavailable"
    public_message = "Модель не выполнила запрос; автономия приостановлена."


class Appraisal(BaseModel):
    """The character's own judgement of something it just experienced."""

    model_config = ConfigDict(extra="forbid", strict=True)
    about_event_id: int = Field(gt=0)
    interest: float = Field(ge=-1, le=1)
    pleasure: float = Field(ge=-1, le=1)
    note: str = Field(default="", max_length=300)
    surprise: float = Field(default=0, ge=0, le=1)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal[
        "write",
        "read",
        "read_source",
        "fetch_source",
        "rest",
        "reflect",
        "finish",
        "plan_project",
        "remember_knowledge",
        "revise_knowledge",
        "read_knowledge",
        "create_svg",
        "create_midi",
        "read_artifact",
        "sleep",
        "send_message",
        "search_web",
        "keep_fragment",
        "write_letter",
    ]
    reason: str = Field(min_length=1, max_length=1000)
    text: str = Field(default="", max_length=10000)
    project_id: str = Field(default="", max_length=80, pattern=r"^[a-zA-Z0-9_-]*$")
    project_title: str = Field(default="", max_length=200)
    topic: str = Field(default="", max_length=100)
    memory_query: str = Field(default="", max_length=300)
    rest_seconds: int = Field(default=60, ge=60, le=3600)
    source_event_ids: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list, max_length=8)
    artifact_kind: Literal["note", "fiction", "hypothesis", "design"] = "note"
    source_id: str = Field(default="", max_length=80, pattern=r"^[a-zA-Z0-9_-]*$")
    source_offset: int = Field(default=0, ge=0, le=10_000_000)
    source_limit: int = Field(default=2000, ge=1, le=2000)
    source_url: str = Field(default="", max_length=2048)
    plan: ProjectPlan | None = None
    appraisal: Appraisal | None = None
    thought: str = Field(default="", max_length=500)
    expectation: str = Field(default="", max_length=300)
    search_query: str = Field(default="", max_length=200)
    desk: DeskChange | None = None
    memory_note: MemoryNote | None = None
    remind_later: str = Field(default="", max_length=200)
    remind_after_hours: int = Field(default=0, ge=0, le=168)
    open_after_days: int = Field(default=0, ge=0, le=365)
    knowledge_id: str = Field(default="", max_length=80, pattern=r"^[a-zA-Z0-9_-]*$")
    knowledge_version: int = Field(default=0, ge=0, le=2147483647)
    correction_reason: str = Field(default="", max_length=500)
    artifact_id: str = Field(default="", max_length=80, pattern=r"^[a-zA-Z0-9_-]*$")
    parent_artifact_id: str = Field(default="", max_length=80, pattern=r"^[a-zA-Z0-9_-]*$")

    @model_validator(mode="after")
    def plan_matches_action(self) -> Self:
        if self.kind == "search_web" and not self.search_query.strip():
            raise ValueError("A search needs search_query")
        if self.kind != "search_web" and self.search_query:
            raise ValueError("search_query belongs only to search_web")
        if self.kind == "write_letter" and (not self.text.strip() or self.open_after_days < 1):
            raise ValueError("A letter needs text and open_after_days of at least 1")
        if self.kind != "write_letter":
            # Strict outputs fill every field; a stray number elsewhere means nothing.
            self.open_after_days = 0
        if self.kind == "keep_fragment" and (not self.text.strip() or not self.source_event_ids):
            raise ValueError("A kept fragment needs its text and source_event_ids")
        if self.kind == "send_message" and not self.text.strip():
            raise ValueError("A message needs text")
        if self.kind == "sleep" and not self.text.strip():
            raise ValueError("Sleep needs a JSON object with self_model and day_note in text")
        if self.kind == "plan_project" and (not self.project_id or self.plan is None):
            raise ValueError("Planning needs an existing project ID and an explicit plan")
        if self.kind != "plan_project" and self.plan is not None:
            raise ValueError("Only plan_project may change a project plan")
        if self.kind in {"remember_knowledge", "revise_knowledge"} and not self.text.strip():
            raise ValueError("Knowledge changes require an explicit JSON KnowledgeInput in text")
        if self.kind in {"revise_knowledge", "read_knowledge"} and not self.knowledge_id:
            raise ValueError("Reading or correcting knowledge needs its existing ID")
        if self.kind == "revise_knowledge" and (
            self.knowledge_version < 1 or not self.correction_reason.strip()
        ):
            raise ValueError("Correction needs an expected version and an explicit reason")
        if self.kind == "read_knowledge" and (self.text or self.correction_reason):
            raise ValueError("Knowledge reading cannot supply a replacement statement")
        if self.kind == "remember_knowledge" and (
            self.knowledge_id or self.knowledge_version or self.correction_reason
        ):
            raise ValueError("New knowledge does not correct an existing ID")
        if self.kind not in {"remember_knowledge", "revise_knowledge", "read_knowledge"} and (
            self.knowledge_id or self.knowledge_version or self.correction_reason
        ):
            raise ValueError("Knowledge fields belong only to explicit knowledge actions")
        if self.kind in {"create_svg", "create_midi"} and (
            not self.text.strip() or not self.project_title.strip() or self.artifact_id
        ):
            raise ValueError(
                "Creative creation needs a JSON specification and explicit title, not an existing artifact ID"
            )
        if self.kind == "read_artifact" and (
            not self.artifact_id or self.text or self.parent_artifact_id
        ):
            raise ValueError("Artifact reading needs an existing ID and cannot supply new content")
        if self.kind not in {"create_svg", "create_midi", "read_artifact"} and (
            self.artifact_id or self.parent_artifact_id
        ):
            raise ValueError("Artifact fields belong only to explicit creative actions")
        return self


class SourceFetcher(Protocol):
    def policy(self) -> dict[str, Any]: ...

    def fetch(self, url: str) -> dict[str, Any]: ...


class ModelProvider(Protocol):
    name: str

    def decide(self, context: dict[str, Any]) -> Decision: ...

    def reply(self, text: str, context: dict[str, Any]) -> str: ...


class FakeModelProvider:
    """Deterministic infrastructure exercise, never presented as emergent character."""

    name = "fake"

    def decide(self, context: dict[str, Any]) -> Decision:
        step = context["step"]
        phase = step % 4
        if phase == 3:
            return Decision(kind="rest", reason="Тест планировщика: пауза между занятиями.")
        if phase == 1:
            return Decision(
                kind="read",
                reason="Тест памяти: вернуться к созданной заметке.",
                project_id=context["projects"][0]["id"]
                if context.get("projects")
                else "test-notebook",
            )
        return Decision(
            kind="write",
            project_id="test-notebook",
            project_title="Тестовая тетрадь",
            topic="Проверка инфраструктуры",
            reason="Тест продолжения проекта: добавить запись к существующему артефакту.",
            text=f"Наблюдение {step + 1}: запись создана тестовым провайдером. "
            "Это проверка сохранения истории, а не самостоятельное суждение модели.",
        )

    def reply(self, text: str, context: dict[str, Any]) -> str:
        return (
            "Сейчас работает тестовый провайдер без языковой модели. "
            "Сообщение сохранено в истории; содержательный разговор появится после подключения API."
        )
