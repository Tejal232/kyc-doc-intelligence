"""Vision-language model path: prompt construction and tolerant JSON parsing.

Model: Qwen2.5-VL-3B-Instruct served locally (transformers, CPU-quantized) -
never in Lambda, never a paid vision API (README constraints).

The VLM's architectural role is an independent voter for cross-engine
agreement as much as an extractor: its raw output only becomes trustworthy
once it survives the validator and agrees with the OCR path.

Week 3 implementation targets:
- `generate_fields`: load the model lazily, single image + prompt per call,
  max_new_tokens from env, temperature 0 for determinism.
- Region prompts for handwriting crops (MRZ line, signature block).
- Guard: refuse values not approximately present in OCR word set for
  validator-backed fields (anti-hallucination, logged as `vlm_grounding`).
"""

from __future__ import annotations

import json
import re
from typing import Any

from .schemas import DocType, FieldCandidate

FIELD_SCHEMA_DOC = {
    DocType.ID_CARD: [
        "person_name", "date_of_birth", "document_number",
        "expiry_date", "nationality", "address",
    ],
    DocType.INVOICE: ["vendor_name", "invoice_number", "invoice_date", "total_amount", "currency"],
    DocType.RECEIPT: ["vendor_name", "date", "total_amount"],
    DocType.CLAIM_FORM: ["claimant_name", "policy_number", "claim_date", "claim_amount"],
    DocType.GENERIC: ["title", "date", "total_amount"],
}

_PROMPT = """You are a document extraction engine for KYC processing.
Extract ONLY information visible in this {doc_type} image. If a field is not
present or unreadable, output null for it - never guess.
Respond with a single JSON object with exactly these keys: {keys}
Date format: YYYY-MM-DD. Amount: plain number, no separators. No prose."""


def build_prompt(doc_type: DocType, extra_fields: list[str] | None = None) -> str:
    """Deterministic structured prompt; keys drive the parser contract."""
    keys = list(FIELD_SCHEMA_DOC.get(doc_type, FIELD_SCHEMA_DOC[DocType.GENERIC]))
    if extra_fields:
        keys = sorted(set(keys) | set(extra_fields))
    return _PROMPT.format(doc_type=doc_type.value, keys=json.dumps(keys))


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def parse_vlm_json(raw: str, expected_keys: list[str]) -> dict[str, str | None] | None:
    """Tolerant parse of model output into the field dict; None on failure.

    Working glue: strips code fences, trims to outermost braces, drops
    trailing commas, then validates key coverage. Missing keys become None
    (abstain), unknown keys are ignored, non-string scalars are coerced.
    A truncated blob yields None rather than a partial guess.
    """
    text = raw.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    text = text[start : end + 1]
    text = re.sub(r",\s*([}\]])", r"\1", text)  # trailing commas
    try:
        obj: Any = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    out: dict[str, str | None] = {}
    for key in expected_keys:
        val = obj.get(key)
        if val is None or isinstance(val, (int, float)):
            out[key] = None if val is None else str(val)
        elif isinstance(val, str):
            out[key] = val.strip() or None
        else:
            out[key] = json.dumps(val)  # nested list/dict kept for tables.py
    return out


def candidates_from_vlm(
    doc_id: str, page: int, doc_type: DocType, parsed: dict[str, str | None]
) -> list[FieldCandidate]:
    """Adapt parsed VLM output into FieldCandidates (no confidences attached)."""
    return [
        FieldCandidate(
            field_name=name,
            value=value,
            engine="vlm",
            doc_id=doc_id,
            page=page,
            meta={"doc_type": doc_type.value},
        )
        for name, value in parsed.items()
    ]
