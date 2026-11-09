import asyncio
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from app.domain import FakeModelProvider, ProviderUnavailable
from app.engine import Engine
from app.export import records
from app.knowledge import KnowledgeStore
from app.network import NetworkDenied, WebGateway
from app.security import InputRejected, reject_credentials
from app.settings import ConfigurationRequired, Settings, WaitingProvider
from app.snapshots import DailySnapshots
from app.storage import Store

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


class ChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=4000)


class ControlInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    paused: bool


class LibraryInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1, max_length=100000)
    url: str = Field(default="", max_length=2048)
    privacy: Literal["private", "public"] = "private"
    allow_cloud: bool = False


class NetworkInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool
    allowed_hosts: list[str] = Field(max_length=32)
    open_web: bool | None = None
    daily_limit: int | None = Field(default=None, ge=1, le=100)


class ResearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    url: str = Field(min_length=1, max_length=2048)


def create_app(data_dir: Path | None = None, schedule: bool = True) -> FastAPI:
    settings = Settings.from_env(data_dir)
    missing = settings.missing()
    provider = (
        FakeModelProvider() if settings.provider == "fake" else WaitingProvider(settings.provider)
    )
    if settings.provider == "openai" and not missing:
        from app.providers import OpenAIProvider

        provider = OpenAIProvider.from_env(settings.data_dir)
    if settings.provider == "ollama" and not missing:
        from app.ollama import OllamaAdapter, OllamaConfig

        provider = OllamaAdapter(
            OllamaConfig(
                base_url=settings.ollama_url, model=settings.model, structured_outputs=True
            )
        )
    if not missing:
        from app.provider_registry import (
            FakeModelAdapter,
            ModelPolicy,
            ModelRouter,
            ProviderRegistry,
            ProviderRoute,
        )
        from app.providers import DIALOGUE_SYSTEM, PROMPT_VERSION, SYSTEM

        adapter = FakeModelAdapter(provider) if settings.provider == "fake" else provider
        registry = ProviderRegistry()
        registry.register(adapter.name, adapter)
        route = ProviderRoute(provider_id=adapter.name, model_id=adapter.model_id)
        provider = ModelRouter(
            registry,
            ModelPolicy(routes={"decision": route, "dialogue": route}),
            system_instructions=SYSTEM,
            dialogue_instructions=DIALOGUE_SYSTEM,
            prompt_version=PROMPT_VERSION,
        )
    world_id = settings.world_id or ("resident" if settings.provider != "fake" else None)
    store = Store(
        settings.data_dir,
        world_id=world_id,
        legacy_provider="openai" if world_id == "resident" else None,
    )
    gateway = WebGateway(store)
    from app import telegram

    associations = None
    key_file = Path(os.getenv("OPENAI_API_KEY_FILE", "/run/secrets/openai_api_key"))
    if settings.provider == "openai" and not missing and key_file.is_file():
        from app.embeddings import Associations

        associations = Associations.openai(store, settings.provider, settings.data_dir, key_file)

    telegram_token = telegram.read_token(
        Path(os.getenv("TELEGRAM_BOT_TOKEN_FILE", "/run/secrets/telegram_bot_token"))
    )
    telegram_allowed = telegram.allowed_ids(os.getenv("TELEGRAM_ALLOWED_USER_IDS", ""))
    telegram_owner = telegram.owner_id(os.getenv("TELEGRAM_ALLOWED_USER_IDS", ""))
    telegram_ready = bool(telegram_token and telegram_allowed and not missing)
    engine = Engine(
        store,
        provider,
        fetcher=gateway,
        max_soft_failures=2,
        sleep_enabled=os.getenv("CHARACTER_SLEEP", "1") == "1",
        messaging_enabled=telegram_ready,
        associations=associations,
        wandering_enabled=os.getenv("CHARACTER_WANDER", "1") == "1",
    )
    bridge = (
        telegram.TelegramBridge(engine, telegram_token, telegram_allowed, owner=telegram_owner)
        if telegram_ready and telegram_token
        else None
    )
    snapshots = DailySnapshots(
        settings.data_dir,
        settings.data_dir / "automatic-backups",
        include_ledger=(settings.data_dir / "api-budget.sqlite3").is_file(),
    )
    pending_ids = (
        set(provider.pending_request_ids()) if hasattr(provider, "pending_request_ids") else set()
    )
    acknowledgement_key = f"acknowledged_pending:{settings.provider}"
    with store.transaction() as db:
        acknowledged_ids = set(store.get(db, acknowledgement_key) or [])
    if pending_ids - acknowledged_ids:
        engine.pause(True)
        with store.transaction() as db:
            previous_error = store.get(db, "last_error") or {}
            if previous_error.get("code") != "provider_quota_exhausted":
                store.set(
                    db,
                    "last_error",
                    {
                        "code": "unresolved_request",
                        "message": "После перезапуска найден запрос с неизвестной стоимостью. Автономия приостановлена: сверьте расход и резерв перед ручным продолжением.",
                    },
                )
    memory_lock = threading.Lock()
    last_memory_pass = 0.0

    def maintain_memory(force: bool = False):
        nonlocal last_memory_pass
        if not memory_lock.acquire(blocking=False):
            return False
        try:
            if not force and last_memory_pass and time.monotonic() - last_memory_pass < 3600:
                return False
            store.consolidate(settings.provider, "day")
            store.consolidate(settings.provider, "week")
            last_memory_pass = time.monotonic()
            return True
        except Exception as exc:  # noqa: BLE001 - derived digests cannot turn a committed action into a reported failure
            logger.warning("Memory consolidation deferred (%s)", type(exc).__name__)
            return False
        finally:
            memory_lock.release()

    async def scheduler() -> None:
        while True:
            await asyncio.sleep(settings.interval)
            try:
                await asyncio.to_thread(snapshots.ensure_due)
            except Exception as exc:  # noqa: BLE001 - backup failure must not invent model outcomes
                logger.warning("Automatic snapshot deferred (%s)", type(exc).__name__)
            if missing:
                continue
            try:
                await asyncio.to_thread(gateway.refresh_daily_feed)
            except Exception as exc:  # noqa: BLE001 - the window outside is optional
                logger.warning("Daily feed deferred (%s)", type(exc).__name__)
            try:
                executed = await asyncio.to_thread(engine.step)
                if not executed:
                    await asyncio.to_thread(engine.wander)
                if executed:
                    await asyncio.to_thread(maintain_memory)
                    if associations is not None:
                        await asyncio.to_thread(associations.index_new)
            except Exception as exc:  # noqa: BLE001 - scheduler boundary must survive all failed steps
                # Never log an SDK/HTTP exception body, URL, key or prompt.
                logger.warning(
                    "Autonomous step failed (%s); no success recorded", type(exc).__name__
                )

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        task = asyncio.create_task(scheduler()) if schedule else None
        if bridge is not None and schedule:
            bridge.start()
        yield
        if bridge is not None:
            bridge.stop.set()
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        if hasattr(provider, "close"):
            provider.close()

    application = FastAPI(title="Digital Life", version="0.10.0", lifespan=lifespan)
    application.state.engine = engine

    @application.middleware("http")
    async def same_origin_writes(request, call_next):
        from urllib.parse import urlparse

        from fastapi.responses import JSONResponse

        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-origin writes are disabled"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @application.get("/api/config")
    def configuration():
        return {
            "provider": settings.provider,
            "model": settings.model if settings.provider != "fake" else None,
            "configured": not missing,
            "missing": missing,
            "external_services": (["OpenAI"] if settings.provider == "openai" else [])
            + (["Публичные HTTPS-сайты"] if gateway.policy()["enabled"] else []),
            "data_sent": "Сообщение, ограниченный контекст событий и выбранные фрагменты памяти",
            "setup_script": "scripts/configure-openai.ps1"
            if settings.provider == "openai"
            else None,
        }

    @application.get("/health")
    def health():
        store.state(settings.provider)
        return {"status": "ok", "provider": settings.provider, "model_ready": not missing}

    @application.get("/api/state")
    def state():
        result = {
            **store.state(settings.provider),
            "provider": settings.provider,
            "model": settings.model if settings.provider != "fake" else None,
            "mode": "simulation"
            if settings.provider == "fake"
            else ("waiting_configuration" if missing else "live"),
            "configured": not missing,
            "missing": missing,
        }
        result["in_flight"] = engine.operation_lock.locked()
        if hasattr(provider, "usage"):
            result["usage"] = provider.usage()
        if hasattr(provider, "queue_state"):
            result["model_queue"] = provider.queue_state()
        return result

    def perform(action):
        try:
            return action()
        except ConfigurationRequired as exc:
            raise HTTPException(503, str(exc)) from None
        except Exception as exc:  # noqa: BLE001 - sanitize the public API boundary, never expose secrets
            from app.providers import BudgetExceeded, ProviderError, ProviderQuotaExceeded

            if isinstance(exc, BudgetExceeded):
                raise HTTPException(
                    429, "Лимит расходов исчерпан или зарезервирован незавершённым запросом."
                ) from None
            if isinstance(exc, ProviderQuotaExceeded):
                raise HTTPException(503, exc.public_message) from None
            if isinstance(exc, ProviderError):
                raise HTTPException(
                    503,
                    "Модель не выполнила запрос. История сохранена; автоматического повтора нет.",
                ) from None
            if isinstance(exc, ProviderUnavailable):
                raise HTTPException(503, exc.public_message) from None
            logger.warning("Operation failed (%s)", type(exc).__name__)
            raise HTTPException(500, "Операция не завершена. Успех не записан.") from None

    @application.get("/api/self")
    def self_view():
        with store.transaction() as db:
            preferences = store.get(db, "preferences") or {}
            return {
                "self_model": store.get(db, "self_model"),
                "self_model_history": (store.get(db, "self_model_history") or [])[-10:],
                "autobiography": (store.get(db, "autobiography") or [])[-30:],
                "appraisals": (store.get(db, "appraisals") or [])[-30:],
                "preferences": sorted(
                    (
                        {
                            "subject": key,
                            "label": value["label"],
                            "times": value["n"],
                            "interest": round(value["interest"] / value["n"], 2),
                            "pleasure": round(value["pleasure"] / value["n"], 2),
                            "last_note": value.get("last_note", ""),
                        }
                        for key, value in preferences.items()
                        if value.get("n")
                    ),
                    key=lambda item: -(item["interest"] + item["pleasure"]),
                )[:40],
                "last_sleep_night": store.get(db, "last_sleep_night"),
                "telegram": {
                    "enabled": bridge is not None,
                    "linked": bool(store.get(db, "telegram_chats")),
                    **(bridge.health if bridge is not None else {}),
                },
            }

    @application.get("/api/memory")
    def memory(q: str = Query(default="", max_length=500)):
        return {"results": store.search(q, settings.provider)}

    @application.get("/api/backups")
    def backup_status():
        return {
            "policy": "daily_utc_append_only_manual_restore",
            "latest": snapshots.last_result,
            "off_host_copy": False,
            "status": "failed"
            if snapshots.last_error
            else ("verified" if snapshots.last_result else "pending_first_check"),
            "last_error": snapshots.last_error,
        }

    @application.get("/api/diagnostics")
    def life_diagnostics():
        from app.diagnostics import analyze_life

        with store.transaction() as db:
            events = [
                dict(row)
                for row in db.execute(
                    "SELECT id,created_at,kind,provider,metadata,substr(detail,1,12000) AS detail,length(detail)>12000 AS detail_truncated "
                    "FROM events WHERE "
                    + store.scope("events", settings.provider, system=True)
                    + " ORDER BY id DESC LIMIT 2000",
                    (store.scope_value(settings.provider),),
                )
            ]
            projects = [
                dict(row)
                for row in db.execute(
                    "SELECT id,title,status,updated_at,substr(content,1,12000) AS content,length(content)>12000 AS content_truncated FROM projects WHERE "
                    + store.scope("projects", settings.provider)
                    + " ORDER BY updated_at DESC LIMIT 100",
                    (store.scope_value(settings.provider),),
                )
            ]
        return analyze_life(events, projects)

    @application.get("/api/library")
    def library():
        return {"results": store.sources(settings.provider)}

    @application.get("/api/knowledge")
    def knowledge_catalog(q: str = Query(default="", max_length=200)):
        pattern = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        with store.transaction() as db:
            rows = db.execute(
                "SELECT v.knowledge_id,v.version,v.title,v.kind,v.confidence,v.status,v.privacy,"
                "v.allow_cloud,v.epistemic,v.created_at,v.provider FROM knowledge_versions v "
                "JOIN knowledge_records r ON r.id=v.knowledge_id WHERE r.world_id=? "
                "AND v.version=(SELECT max(n.version) FROM knowledge_versions n WHERE n.knowledge_id=v.knowledge_id) "
                "AND (v.title LIKE ? ESCAPE '\\' OR v.body LIKE ? ESCAPE '\\') ORDER BY v.id DESC LIMIT 20",
                (store.owner(settings.provider), pattern, pattern),
            ).fetchall()
        return {
            "results": [
                {**dict(row), "allow_cloud": bool(row["allow_cloud"]), "verified": False}
                for row in rows
            ],
            "limit": 20,
        }

    @application.get("/api/knowledge/{knowledge_id}")
    def knowledge_record(
        knowledge_id: str, version: int | None = Query(default=None, ge=1, le=2147483647)
    ):
        result = KnowledgeStore(store, settings.provider).get(knowledge_id, version=version)
        if result is None:
            raise HTTPException(404, "Запись знаний не найдена")
        return result

    @application.get("/api/knowledge/{knowledge_id}/versions")
    def knowledge_versions(knowledge_id: str):
        knowledge = KnowledgeStore(store, settings.provider)
        if knowledge.get(knowledge_id) is None:
            raise HTTPException(404, "Запись знаний не найдена")
        return {"results": knowledge.history(knowledge_id, limit=30)}

    @application.post("/api/library")
    def import_material(payload: LibraryInput):
        try:
            return store.add_source(
                settings.provider,
                payload.title,
                payload.text,
                payload.url,
                payload.privacy,
                payload.allow_cloud,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @application.get("/api/library/{source_id}")
    def source(source_id: str):
        result = store.source_by_id(source_id, settings.provider)
        if result is None:
            raise HTTPException(404, "Источник не найден")
        return result

    @application.get("/api/network")
    def network_policy():
        return gateway.policy()

    @application.post("/api/network")
    def network_policy_update(payload: NetworkInput):
        try:
            return gateway.set_policy(
                payload.enabled, payload.allowed_hosts, payload.open_web, payload.daily_limit
            )
        except (NetworkDenied, InputRejected) as exc:
            raise HTTPException(422, str(exc)) from None

    @application.post("/api/research")
    def research(payload: ResearchInput):
        try:
            fetched = gateway.fetch(payload.url, user_requested=True)
            return store.add_source(
                settings.provider,
                fetched["title"],
                fetched["text"],
                fetched["url"],
                privacy="public",
                allow_cloud=True,
            )
        except (NetworkDenied, InputRejected) as exc:
            raise HTTPException(403, str(exc)) from None

    @application.get("/api/history")
    def history(
        before_id: int | None = Query(default=None, ge=1),
        limit: int = Query(default=40, ge=1, le=100),
    ):
        rows = store.history(settings.provider, before_id=before_id, limit=limit)
        return {"results": rows, "next_before_id": rows[-1]["id"] if len(rows) == limit else None}

    @application.get("/api/events/{event_id}")
    def event(event_id: int):
        result = store.event_by_id(event_id, settings.provider)
        if result is None:
            raise HTTPException(404, "Событие не найдено")
        return result

    @application.get("/api/projects/{project_id}")
    def project(project_id: str):
        result = store.project_by_id(project_id, settings.provider)
        if result is None:
            raise HTTPException(404, "Проект не найден")
        return result

    @application.get("/api/projects/{project_id}/versions")
    def project_versions(project_id: str, limit: int = Query(default=30, ge=1, le=100)):
        if store.project_by_id(project_id, settings.provider) is None:
            raise HTTPException(404, "Проект не найден")
        return {"results": store.project_versions(project_id, settings.provider, limit)}

    @application.get("/api/projects/{project_id}/versions/{version}")
    def project_version(project_id: str, version: int):
        result = store.project_version(project_id, version, settings.provider)
        if result is None:
            raise HTTPException(404, "Версия проекта не найдена")
        return result

    @application.get("/api/summaries")
    def summaries(limit: int = Query(default=20, ge=1, le=100), include_versions: bool = False):
        return {
            "results": store.summaries(
                settings.provider, limit=limit, latest_only=not include_versions
            )
        }

    @application.post("/api/consolidate")
    def consolidate():
        updated = maintain_memory(force=True)
        return {
            "updated": updated,
            "results": store.summaries(settings.provider, limit=20, latest_only=True),
        }

    @application.get("/api/export")
    def export_history():
        return StreamingResponse(
            records(store.path, settings.provider, store=store),
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": 'attachment; filename="digital-life-history.jsonl"',
                "Cache-Control": "no-store",
            },
        )

    @application.post("/api/chat")
    def chat(payload: ChatInput):
        text = payload.text.strip()
        if not text:
            raise HTTPException(422, "Message must not be blank")
        if len(text.encode("utf-8")) > 4000:
            raise HTTPException(422, "Сообщение слишком длинное: максимум 4000 байт UTF-8.")
        try:
            reject_credentials(text)
        except InputRejected as exc:
            raise HTTPException(422, str(exc)) from None
        return {"reply": perform(lambda: engine.chat(text))}

    @application.post("/api/control")
    def control(payload: ControlInput):
        if (
            not payload.paused
            and hasattr(provider, "pending_request_ids")
            and not (engine.operation_lock.locked() or engine.chat_lock.locked())
        ):
            with store.transaction() as db:
                store.set(db, acknowledgement_key, provider.pending_request_ids())
                last_error = store.get(db, "last_error") or {}
                if last_error.get("code") == "unresolved_request":
                    store.set(db, "last_error", None)
        engine.pause(payload.paused)
        return {"paused": payload.paused}

    @application.post("/api/sleep-now")
    def sleep_now():
        """Owner's fast-forward: one compressed night of sleep, then awake."""
        if missing:
            raise HTTPException(503, "Сначала заполните настройки выбранной модели.")
        slept = perform(engine.sleep_now)
        return {"slept": slept}

    @application.post("/api/step")
    def step():
        if missing:
            raise HTTPException(503, "Сначала заполните настройки выбранной модели.")
        executed = perform(engine.step)
        if executed:
            maintain_memory()
        result = {"executed": executed}
        if not executed:
            result["reason"] = "Шаг отложен: пауза, отдых или другой запрос в работе."
        return result

    frontend = Path(__file__).resolve().parent.parent / "frontend"
    if frontend.exists():
        application.mount("/static", StaticFiles(directory=frontend), name="static")

    @application.get("/")
    def index():
        path = frontend / "index.html"
        if path.exists():
            return FileResponse(path)
        return {"status": "ready", "ui": "pending", "docs": "/docs"}

    return application


app = create_app()
