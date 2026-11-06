"""Optional headless browser check with disposable fake data, never production."""

import os
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright

from app.domain import Decision, FakeModelProvider
from app.knowledge import KnowledgeInput, KnowledgeStore
from app.main import create_app
from app.projects import ProjectPlan


class Scripted(FakeModelProvider):
    def __init__(self, decision):
        self.decision = decision

    def decide(self, context):
        return self.decision


def main():
    os.environ["MODEL_PROVIDER"] = "fake"
    os.environ.pop("CHARACTER_WORLD_ID", None)
    with tempfile.TemporaryDirectory() as directory:
        app = create_app(Path(directory), schedule=False)
        engine = app.state.engine
        engine.provider = Scripted(
            Decision(
                kind="write",
                reason="UI fixture",
                project_id="ui",
                project_title="Browser fixture",
                text="Original <script>window.injected=true</script>",
            )
        )
        assert engine.step()
        source = engine.store.add_source(
            "fake", "Private fixture", "Fixture source", allow_cloud=False
        )
        knowledge = KnowledgeStore(engine.store, "fake")
        statement = KnowledgeInput(
            title="Browser claim",
            body="Original assertion <script>window.injected=true</script>",
            source_refs=[{"kind": "source", "id": source["id"]}],
        )
        original = knowledge.create(statement)
        knowledge.update(
            original["knowledge_id"],
            statement.model_copy(update={"body": "Corrected assertion"}),
            expected_version=1,
            correction_reason="Fixture correction",
        )
        engine.provider = Scripted(
            Decision(
                kind="plan_project",
                reason="UI fixture",
                project_id="ui",
                plan=ProjectPlan(goal="Fixture goal", next_step="Fixture next step"),
            )
        )
        assert engine.step()
        server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=18883, log_level="error")
        )
        worker = threading.Thread(target=server.run, daemon=True)
        worker.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            with sync_playwright() as browser_runtime:
                browser = browser_runtime.chromium.launch(channel="msedge", headless=True)
                page = browser.new_page(viewport={"width": 1280, "height": 900})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto("http://127.0.0.1:18883/", wait_until="networkidle")
                page.locator("#projects").get_by_role("button", name="Открыть результат ↗").click()
                page.locator("#dialog-body").get_by_text(
                    "Fixture next step", exact=False
                ).wait_for()
                assert (
                    page.locator("#dialog-body")
                    .get_by_text("План — намерения, не выполненные шаги.")
                    .is_visible()
                ), ascii(page.locator("#dialog-body").inner_text())
                page.get_by_role("button", name="Показать последние версии").click()
                page.get_by_role("button", name="Версия 1 ·", exact=False).click()
                page.get_by_text("Паспорт ещё не сформирован.").wait_for()
                assert "Original <script>" in page.locator("#dialog-body pre").inner_text()
                assert page.evaluate("typeof window.injected") == "undefined"
                output = Path("output/evaluation/v06-ui")
                output.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(output / "project-version.png"), full_page=True)
                page.locator("#close-dialog").click()
                page.locator("#knowledge").get_by_role(
                    "button", name="Browser claim", exact=True
                ).click()
                page.locator("#dialog-body pre").get_by_text(
                    "Corrected assertion", exact=True
                ).wait_for()
                page.get_by_role("button", name="Открыть исправляемую версию ↗").click()
                page.locator("#dialog-body pre").get_by_text(
                    "Original assertion", exact=False
                ).wait_for()
                assert page.evaluate("typeof window.injected") == "undefined"
                page.screenshot(path=str(output / "knowledge-original.png"), full_page=True)
                assert errors == [], errors
                browser.close()
                print(
                    "passed: disposable project passport/version browser flow; no page errors or script execution"
                )
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            assert not worker.is_alive()


if __name__ == "__main__":
    main()
