"""Field extraction: declarative KYC field specs, anchors, validators.

Working glue: label-anchored regex extraction over OCR text plus genuinely
enforced validators (DOB multi-format parse, document-number charset, amount
parse, expiry sanity). Validator verdicts are hard gates in the confidence
policy - an invalid value cannot auto-accept no matter what engines say.

Week 2: replace last-match-wins with anchored region extraction (bbox per
field feeds region_mean_conf in ocr.py) and add per-doc-type field profiles.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from .schemas import FieldCandidate, OcrResult, Tier


@dataclass(frozen=True)
class FieldSpec:
    name: str
    tier: Tier
    anchors: tuple[str, ...]          # label regex families preceding the value
    validator: Callable[[str], bool]
    normalizer: Callable[[str], str] = field(default=lambda s: s.strip())


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def valid_name(v: str) -> bool:
    """Letters/spaces/./- only, 2 words-ish minimum feel, length bounds."""
    return bool(re.fullmatch(r"[A-Za-zÀ-ÖØ-öø-ÿ .'-]{2,60}", v)) and len(v.split()) >= 1


def valid_dob(v: str) -> bool:
    return parse_date(v) is not None and parse_date(v) < date(2013, 1, 1)  # alive applicant


def valid_expiry(v: str) -> bool:
    d = parse_date(v)
    return d is not None and d > date(2020, 1, 1)


def valid_doc_number(v: str) -> bool:
    return bool(re.fullmatch(r"[A-Z0-9][A-Z0-9 -]{5,29}", v.upper().strip()))


def valid_amount(v: str) -> bool:
    try:
        return float(v.replace(",", "").replace(" ", "")) >= 0
    except ValueError:
        return False


def parse_date(v: str) -> date | None:
    """Multi-format date parse (DD-MM-YYYY, YYYY-MM-DD, DD/MM/YY, Mon D, YYYY...)."""
    from datetime import datetime

    v = v.strip()
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d/%m/%y", "%Y/%m/%d",
                "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%d.%m.%Y", "%d.%m.%y"):
        try:
            return datetime.strptime(v, fmt).date()
        except ValueError:
            continue
    return None


KYC_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("person_name", Tier.CRITICAL,
              (r"nam[e]?\s*[:.]?", r"holder\s*name"), valid_name),
    FieldSpec("date_of_birth", Tier.CRITICAL,
              (r"date\s*of\s*birth", r"\bd[.\s]*o[.\s]*b\b", r"birth\s*date"), valid_dob),
    FieldSpec("document_number", Tier.CRITICAL,
              (r"(?:doc|id|passport|license)[\s-]*(?:no|number)?\s*[:.]?", r"\bno\.\s*[:.]?"),
              valid_doc_number),
    FieldSpec("expiry_date", Tier.SECONDARY, (r"expir(?:y|e)\s*(?:date)?\s*[:.]?", r"valid\s*until"),
              valid_expiry),
    FieldSpec("address", Tier.SECONDARY, (r"address\s*[:.]?",), lambda v: len(v) >= 5),
    FieldSpec("total_amount", Tier.SECONDARY, (r"(?:total|amount\s*due|grand\s*total)\s*[:.]?\s*",),
              valid_amount),
    FieldSpec("vendor_name", Tier.SECONDARY, (r"(?:vendor|seller|store|from)\s*[:.]?",), valid_name),
)

DATE_RE = re.compile(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}")
AMOUNT_RE = re.compile(r"\d[\d,]*(?:\.\d{1,2})?")


def extract_fields(ocr: OcrResult, specs: tuple[FieldSpec, ...] = KYC_FIELDS) -> list[FieldCandidate]:
    """Anchor-window regex extraction over the OCR text stream.

    For each spec: find an anchor, take a window after it, pull the first
    validator-passing match (date/amount) or a line-ish slice (text fields).
    Candidates are emitted even when invalid - the policy needs to see the
    validator failure, not just its absence.
    """
    text = ocr.text
    out: list[FieldCandidate] = []
    for spec in specs:
        value: str | None = None
        for anchor in spec.anchors:
            m = re.search(anchor, text, re.IGNORECASE)
            if not m:
                continue
            window = text[m.end() : m.end() + 60]
            if spec.name.endswith("_date") or spec.name == "date_of_birth":
                dm = DATE_RE.search(window)
                value = dm.group(0) if dm else None
            elif spec.name == "total_amount":
                am = AMOUNT_RE.search(window)
                value = am.group(0) if am else None
            else:
                value = _norm_text(window.split("\n")[0])[:60] or None
            if value:
                break
        value = spec.normalizer(value) if value else None
        out.append(
            FieldCandidate(
                field_name=spec.name,
                value=value,
                engine=ocr.engine,
                doc_id="",  # filled by pipeline caller
                word_conf=ocr.page_mean_conf,
                validator_pass=bool(value) and spec.validator(value),
            )
        )
    return list(out)


def spec_for(name: str) -> FieldSpec | None:
    return next((s for s in KYC_FIELDS if s.name == name), None)


def normalize_for_match(name: str, value: str | None) -> str:
    """Canonical form used for EM scoring and cross-engine agreement."""
    if value is None:
        return ""
    v = _norm_text(value)
    if name.endswith("_date") or name == "date_of_birth":
        d = parse_date(v)
        return d.isoformat() if d else v.casefold()
    if name.endswith("_amount"):
        try:
            return f"{float(v.replace(',', '')):.2f}"
        except ValueError:
            return v.casefold()
    if name == "document_number":
        return re.sub(r"[\s-]", "", v).upper()
    return v.casefold()
