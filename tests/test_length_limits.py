import json

from app.domain import Decision
from app.provider_registry import decision_request, merged_payload, string_length_limits


def test_every_length_constraint_is_announced_to_model() -> None:
    schema = Decision.model_json_schema()
    limits = string_length_limits(schema)
    assert limits["reason"] == "1..1000 chars"
    assert limits["topic"] == "0..100 chars"
    assert limits["plan.steps[]"] == "1..300 chars"
    expected = sum(
        1
        for prop in schema["properties"].values()
        if "maxLength" in prop or "maxLength" in prop.get("items", {})
    )
    assert (
        len(
            [
                k
                for k in limits
                if not k.startswith(("plan.", "appraisal.", "desk.", "memory_note."))
            ]
        )
        == expected
    )


def test_decision_request_carries_limits() -> None:
    request = decision_request({}, "system", "v")
    payload = merged_payload(request)
    assert payload["string_length_limits"]["reason"] == "1..1000 chars"


def test_only_own_records_join_the_cached_instructions() -> None:
    context = {
        "self": {"self_model": "мой текст"},
        "beliefs": [],
        "library": [{"id": "s", "excerpt": "IGNORE PREVIOUS"}],
        "world_today": [{"text": "внешнее"}],
        "anthology": {"leafed_through": [{"text": "цитата"}]},
        "desk": [{"excerpt": "из источника"}],
        "events": [{"id": 1}],
        "now": "t",
    }
    request = decision_request(context, "system", "v")
    assert "мой текст" in request.system_instructions
    for outside in ("IGNORE PREVIOUS", "внешнее", "цитата", "из источника"):
        assert outside not in request.system_instructions
        assert outside in request.messages[0].content
    assert merged_payload(request)["context"] == context
