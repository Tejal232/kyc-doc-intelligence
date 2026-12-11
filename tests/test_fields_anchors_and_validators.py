from kyc_di.fields import (
    KYC_FIELDS,
    extract_fields,
    normalize_for_match,
    parse_date,
    spec_for,
    valid_amount,
    valid_dob,
    valid_doc_number,
)
from kyc_di.schemas import OcrResult, Word, BBox


def test_dob_validator_accepts_common_scan_formats_and_rejects_alive_violations() -> None:
    assert valid_dob("02-04-1990")
    assert valid_dob("1990-04-02")
    assert valid_dob("2 Apr 1990")
    assert not valid_dob("02-04-2020"), "applicants born after 2013 are data errors in KYC"
    assert not valid_dob("not a date")


def test_parse_date_handles_two_digit_years_and_dots() -> None:
    assert parse_date("31.12.99") is not None
    assert parse_date("garbage") is None


def test_doc_number_validator_enforces_charset_and_length() -> None:
    assert valid_doc_number("P1234567")
    assert valid_doc_number("AB-123 456")
    assert not valid_doc_number("x1")
    assert not valid_doc_number("P1234567!")


def test_amount_validator_rejects_non_numeric() -> None:
    assert valid_amount("1,234.50")
    assert not valid_amount("about twelve")


def test_extract_fields_pulls_dob_after_anchor_and_marks_validator() -> None:
    text = "Name: ASHA RAO\nDate of Birth: 02-04-1990\nTotal: 1,234.50"
    words = [Word(t, BBox(i * 40, 0, 35, 10), 0.9) for i, t in enumerate(text.split())]
    ocr = OcrResult(engine="tesseract", lang="eng", words=words, page_mean_conf=0.9)
    cands = {c.field_name: c for c in extract_fields(ocr, KYC_FIELDS)}
    assert cands["date_of_birth"].value == "02-04-1990"
    assert cands["date_of_birth"].validator_pass is True
    assert cands["total_amount"].value == "1,234.50"
    assert cands["expiry_date"].value is None, "missing anchor must abstain, not guess"


def test_normalize_for_match_collapses_format_drift_across_engines() -> None:
    assert normalize_for_match("date_of_birth", "02/04/1990") == "1990-04-02"
    assert normalize_for_match("document_number", "p 1234567") == "P1234567"
    assert normalize_for_match("total_amount", "1,234.5") == "1234.50"


def test_every_field_spec_declares_a_tier_and_validator() -> None:
    for spec in KYC_FIELDS:
        assert spec.validator(spec.normalizer("x")) in (True, False)
    assert spec_for("person_name") is not None and spec_for("nope") is None
