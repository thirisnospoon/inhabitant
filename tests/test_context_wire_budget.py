from decimal import Decimal

import httpx

from app.domain import Decision, FakeModelProvider
from app.engine import Engine
from app.providers import OpenAIProvider, ProviderConfig
from app.storage import Store


def test_full_context_and_current_action_schema_fit_existing_wire_limit(tmp_path):
    store = Store(tmp_path)
    with store.transaction() as db:
        for number in range(40):
            store.event(
                db,
                "write",
                f"Source {number}",
                '"quoted" source evidence ' * 100,
                provider="openai",
                metadata={"project_id": "existing"},
            )
        db.execute(
            "INSERT INTO projects VALUES ('existing','Existing',?,'active','2026-11-06','openai')",
            ("Original " * 1200,),
        )
    scripted = FakeModelProvider()
    scripted.name = "openai"
    context = Engine(store, scripted).context()
    wire_sizes = []

    def response(request):
        wire_sizes.append(len(request.content))
        return httpx.Response(
            200,
            json={
                "id": "mock-wire-budget",
                "status": "completed",
                "model": "gpt-6-luna",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": Decision(
                                    kind="rest", reason="Mock context contract"
                                ).model_dump_json(),
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 30,
                    "input_tokens_details": {"cached_tokens": 0},
                },
            },
        )

    provider = OpenAIProvider(
        tmp_path,
        ProviderConfig(
            model="gpt-6-luna",
            input_rate=Decimal(".1"),
            cached_rate=Decimal(".01"),
            output_rate=Decimal(".5"),
            daily_limit=Decimal(1),
            monthly_limit=Decimal(1),
        ),
        "sk-mock-only",
        client=httpx.Client(transport=httpx.MockTransport(response)),
    )
    try:
        assert provider.decide(context).kind == "rest"
        assert len(wire_sizes) == 1 and wire_sizes[0] <= 24000
    finally:
        provider.close()
