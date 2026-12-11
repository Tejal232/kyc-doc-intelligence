import pytest

from kyc_di.vlm import build_prompt, parse_vlm_json
from kyc_di.schemas import DocType

KEYS = ["person_name", "date_of_birth"]


def test_parser_extracts_plain_json_object() -> None:
    parsed = parse_vlm_json('{"person_name": "Asha Rao", "date_of_birth": "1990-04-02"}', KEYS)
    assert parsed == {"person_name": "Asha Rao", "date_of_birth": "1990-04-02"}


def test_parser_strips_markdown_code_fences() -> None:
    raw = 'Here you go:\n```json\n{"person_name": "Asha Rao", "date_of_birth": null}\n```'
    parsed = parse_vlm_json(raw, KEYS)
    assert parsed is not None
    assert parsed["person_name"] == "Asha Rao"
    assert parsed["date_of_birth"] is None


def test_parser_tolerates_trailing_commas_and_prose_wrappers() -> None:
    raw = 'The answer is {"person_name": "Asha Rao", "date_of_birth": "1990-04-02",} hope this helps'
    assert parse_vlm_json(raw, KEYS) == {"person_name": "Asha Rao", "date_of_birth": "1990-04-02"}


def test_parser_returns_none_on_truncated_output_instead_of_guessing() -> None:
    assert parse_vlm_json('{"person_name": "Ash', KEYS) is None
    assert parse_vlm_json("no json at all", KEYS) is None


def test_parser_coerces_numeric_amounts_to_strings() -> None:
    parsed = parse_vlm_json('{"person_name": 42}', ["person_name"])
    assert parsed == {"person_name": "42"}


def test_prompt_demands_abstention_and_lists_schema_keys() -> None:
    prompt = build_prompt(DocType.ID_CARD)
    assert "null" in prompt.lower() and "never guess" in prompt.lower()
    for key in ("person_name", "document_number", "expiry_date"):
        assert key in prompt
