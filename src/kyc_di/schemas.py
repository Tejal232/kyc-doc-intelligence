"""Shared typed contracts passed between pipeline stages.

Everything the confidence policy, review loop, and eval harness consume is
defined here so stage boundaries are testable in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DocType(str, Enum):
    ID_CARD = "id_card"
    INVOICE = "invoice"
    RECEIPT = "receipt"
    CLAIM_FORM = "claim_form"
    GENERIC = "generic"


class Tier(str, Enum):
    CRITICAL = "critical"
    SECONDARY = "secondary"


class Decision(str, Enum):
    AUTO_ACCEPT = "auto_accept"
    REVIEW = "review"
    DEEP_REVIEW = "deep_review"  # below tau_review; still never a rejection


@dataclass(frozen=True)
class BBox:
    x: float
    y: float
    w: float
    h: float

    @property
    def y_center(self) -> float:
        return self.y + self.h / 2.0


@dataclass
class Word:
    """One OCR token with normalized confidence in [0, 1]."""

    text: str
    bbox: BBox
    conf: float
    lang: str = "eng"


@dataclass
class OcrResult:
    engine: str
    lang: str
    words: list[Word] = field(default_factory=list)
    page_mean_conf: float = 0.0

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@dataclass
class TableGrid:
    """Geometrically clustered OCR rows; column roles assigned downstream."""

    rows: list[list[str]] = field(default_factory=list)


@dataclass
class FieldCandidate:
    """A proposed value for one field from one engine, with provenance."""

    field_name: str
    value: str | None
    engine: str                 # "tesseract", "surya", "vlm", "regex"
    doc_id: str
    page: int = 0
    bbox: BBox | None = None
    word_conf: float = 0.0
    validator_pass: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class FieldScoreComponents:
    """The four fusion signals; kept per-field so decisions are auditable."""

    ocr_conf: float          # mean word confidence over source region
    validator: float         # 1.0 pass / 0.0 fail (validator verdicts are hard gates)
    agreement: float         # cross-engine normalized agreement in [0, 1]
    quality: float           # page quality gate in [0, 1]
    raw: float = 0.0         # weighted composite before calibration
    calibrated: float = 0.0  # post-isotonic probability of correctness


@dataclass
class FieldDecision:
    doc_id: str
    field_name: str
    tier: Tier
    value: str | None
    decision: Decision
    components: FieldScoreComponents
    engine: str
    audit_note: str = ""


@dataclass
class PageResult:
    doc_id: str
    page: int
    doc_type: DocType
    quality_score: float
    decisions: list[FieldDecision] = field(default_factory=list)
    table: TableGrid | None = None
    signature_present: bool | None = None
