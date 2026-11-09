import json

from app.domain import Decision
from app.provider_registry import decision_request, string_length_limits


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
    payload = json.loads(request.messages[0].content)
    assert payload["string_length_limits"]["reason"] == "1..1000 chars"
