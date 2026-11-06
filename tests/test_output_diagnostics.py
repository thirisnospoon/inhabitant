import json

import pytest

from app.provider_registry import ModelOutputError, validate_structured


def test_schema_failure_diagnostic_names_known_fields_without_values():
    with pytest.raises(ModelOutputError) as failure:
        validate_structured(
            '{"knowledge_version":"private-body-value"}',
            {
                "type": "object",
                "properties": {"knowledge_version": {"type": "integer"}},
            },
        )
    assert failure.value.diagnostic_code == "schema_type:knowledge_version"
    assert "private-body-value" not in str(failure.value)
    assert "private-body-value" not in failure.value.diagnostic_code


def test_unknown_dynamic_schema_property_is_redacted_from_diagnostic():
    secret_name = "private-dynamic-property"
    with pytest.raises(ModelOutputError) as failure:
        validate_structured(
            json.dumps({secret_name: 42}),
            {
                "type": "object",
                "properties": {secret_name: {"type": "string"}},
            },
        )
    assert failure.value.diagnostic_code == "schema_type:?"
    assert secret_name not in str(failure.value)


def test_missing_known_fields_are_reported_without_any_original_text():
    with pytest.raises(ModelOutputError) as failure:
        validate_structured(
            "{}",
            {"type": "object", "properties": {"kind": {"type": "string"}}, "required": ["kind"]},
        )
    assert failure.value.diagnostic_code == "schema_required:kind"
