"""FastAPI service: upload, decisions, review queue, health.

Working endpoints for the Week 1 skeleton; the sync pipeline is intentional at
demo scale (README Deployment design covers the async AWS variant).

Week 2-3: persist PageResult JSON under data/out, enqueue ReviewItems from
run_pipeline automatically, swap the in-process engine cache for a warm worker.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .confidence import PolicyConfig, decide, fuse
from .ingest import IngestedDoc, ingest, rasterize_pdf
from .review_loop import Resolution, ReviewStore
from .schemas import Decision, Tier
from .fields import KYC_FIELDS
from .tables import structure_table

app = FastAPI(title="KYC Document Intelligence", version=__version__)

_store = ReviewStore(Path(os.environ.get("REVIEW_STORE", "./data/reviews.jsonl")))
_policy = PolicyConfig(
    tau_accept_critical=float(os.environ.get("TAU_ACCEPT_CRITICAL", "0.93")),
    tau_accept_secondary=float(os.environ.get("TAU_ACCEPT_SECONDARY", "0.80")),
    tau_review=float(os.environ.get("TAU_REVIEW", "0.55")),
    quality_gate=float(os.environ.get("QUALITY_GATE", "0.25")),
)


class FieldOut(BaseModel):
    field: str
    tier: str
    value: str | None = None
    decision: str
    score: float = Field(ge=0.0, le=1.0)
    validator_pass: bool


class DocOut(BaseModel):
    doc_id: str
    kind: str
    pages: int
    quality: float | None = None
    fields: list[FieldOut] = []
    table_rows: list[list[str]] = []
    note: str = ""


@app.get("/health")
def health() -> dict[str, Any]:
    """Monitoring anchor: version, engine availability, policy in force."""
    engines = {"tesseract_cli": _which("tesseract"), "pdftoppm": _which("pdftoppm")}
    return {
        "status": "ok",
        "version": __version__,
        "engines": engines,
        "policy": {
            "tau_accept_critical": _policy.tau_accept_critical,
            "tau_accept_secondary": _policy.tau_accept_secondary,
            "tau_review": _policy.tau_review,
            "quality_gate": _policy.quality_gate,
        },
        "pending_reviews": len(_store.pending()),
    }


@app.post("/documents", response_model=DocOut)
async def create_document(file: UploadFile) -> DocOut:
    """Ingest + preprocess + OCR + fields + policy decisions in one sync pass.

    Degrades honestly: without tesseract/poppler the response carries the
    ingest record and a note instead of crashing (local dev on any machine).
    """
    data = await file.read()
    try:
        rec: IngestedDoc = ingest(data, filename_hint=file.filename or "")
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    out = DocOut(doc_id=rec.doc_id, kind=rec.kind, pages=0)
    if rec.kind == "unknown":
        out.note = "unsupported format"
        return out

    pages = _page_images(data, rec)
    if not pages:
        out.note = "rasterization unavailable (install poppler/tesseract or use an image)"
        return out
    out.pages = len(pages)

    try:
        from .ocr import TesseractEngine

        engine = TesseractEngine(langs=os.environ.get("TESSERACT_LANGS", "eng+hin+ara"))
        from .preprocess import preprocess_pipeline

        gray, metrics = preprocess_pipeline(pages[0])
        out.quality = metrics["quality"]
        ocr = engine.recognize(gray)
        table = structure_table(ocr)
        out.table_rows = table.rows[:50]
        for spec in KYC_FIELDS:
            from .fields import extract_fields  # per-field region extraction, Week 2

            cands = extract_fields(ocr, (spec,))
            cand = cands[0]
            comps = fuse(
                ocr_conf=cand.word_conf,
                validator_pass=cand.validator_pass,
                agreement=-1.0,  # VLM voter not wired yet
                quality=metrics["quality"],
            )
            decision = decide(comps, spec.tier, _policy)
            if decision is not Decision.AUTO_ACCEPT:
                from .schemas import FieldDecision

                _store.enqueue(
                    FieldDecision(
                        doc_id=rec.doc_id,
                        field_name=spec.name,
                        tier=spec.tier,
                        value=cand.value,
                        decision=decision,
                        components=comps,
                        engine=engine.name,
                    )
                )
            out.fields.append(
                FieldOut(
                    field=spec.name,
                    tier=spec.tier.value,
                    value=cand.value,
                    decision=decision.value,
                    score=comps.raw,
                    validator_pass=cand.validator_pass,
                )
            )
    except ImportError:
        out.note = "ocr stack unavailable in this environment"
    except Exception as exc:  # pragma: no cover - defensive at the API edge
        out.note = f"pipeline error: {type(exc).__name__}: {exc}"
    return out


@app.get("/reviews")
def list_reviews(limit: int = 100) -> list[dict[str, Any]]:
    items = _store.pending()[:limit]
    return [item.__dict__ for item in items]


class ResolveBody(BaseModel):
    corrected: str | None = None
    illegible: bool = False


@app.post("/reviews/{doc_id}/{field_name}")
def resolve_review(doc_id: str, field_name: str, body: ResolveBody) -> dict[str, str]:
    _store.resolve(
        Resolution(doc_id=doc_id, field_name=field_name, corrected=body.corrected, illegible=body.illegible)
    )
    return {"status": "recorded", "gold_candidates": str(len(_store.export_gold_candidates()))}


def _which(name: str) -> bool:
    import shutil

    return shutil.which(name) is not None


def _page_images(data: bytes, rec: IngestedDoc) -> list[Any]:
    """Decode to BGR ndarray pages, using poppler for PDFs when present."""
    import numpy as np

    if rec.kind == "pdf":
        try:
            import cv2

            tmp_dir = Path(os.environ.get("KYC_DATA_DIR", "./data")) / "raster"
            return [cv2.imread(str(p)) for p in rasterize_pdf(data, tmp_dir) if cv2.imread(str(p)) is not None]
        except Exception:
            return []
    try:
        import cv2

        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return [img] if img is not None else []
    except ImportError:
        return []
