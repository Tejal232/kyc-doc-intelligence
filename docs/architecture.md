# Architecture

Status: specification scaffold. Module contracts match `src/kyc_di/`.

## Design goals

1. Every accepted field carries provenance: which engine produced it, which region of the page, and which component scores drove the decision. This is simultaneously a debugging aid and the AML audit artifact.
2. Engines are replaceable behind a protocol; the confidence policy is engine-agnostic and calibrated on the golden set, never on engine self-reported numbers alone.
3. The system can auto-accept but never auto-reject a customer; the worst outcome for uncertainty is a human review queue item.

## Stage-by-stage

### Ingest (`ingest.py`)
- Input: bytes + filename. Magic-byte sniff for PDF/PNG/JPEG (no trusting extensions).
- Deterministic document id: `sha256(bytes)[:16]` plus page index. No original filenames persist past this boundary (PII hygiene).
- PDF pages rasterized at 200 DPI via `pdftoppm` (poppler-utils, installed in the Docker image).

### Preprocess (`preprocess.py`)
- Orientation: Tesseract OSD when available; fallback geometric heuristic. Handles upside-down/90-degree scans.
- Deskew via minimum-area rectangle over binarized ink mask; skip if estimate exceeds `MAX_DESKEW_DEG`.
- Upscale small pages to a long side of 1600 px, grayscale, CLAHE contrast.
- `quality_score` in [0,1]: Laplacian-variance sharpness combined with ink coverage; below the gate, the page can never auto-accept regardless of extracted values.

### OCR (`ocr.py`)
- `OcrEngine` protocol: `recognize(page) -> OcrResult` with per-word normalized confidence in [0,1], bounding boxes, and language tag.
- `TesseractEngine` (shipped Week 1): parses `pytesseract.image_to_data` TSV; 0-100 conf normalized; mean word confidence is one fusion signal, not the decision.
- `SuryaEngine` (Week 2-3, optional extra): layout blocks, table regions, 25+ languages. Wrapped lazily because it pulls in torch.
- EasyOCR is a documented fallback engine for scripts Tesseract packs handle poorly.

### VLM (`vlm.py`)
- Model: Qwen2.5-VL-3B-Instruct (quantized), served locally in Docker via transformers (GPU-free). Never in Lambda.
- Prompt: fixed field schema requested as strict JSON; page image + doc-type hint + field list.
- Parser: tolerant (`parse_vlm_json` strips code fences, trailing commas, truncation) and returns `None` rather than guessing - a missing value is honest; a hallucinated one is dangerous.
- Invocation policy: always for ID cards and handwriting-heavy crops; on-demand for OCR-path mid-scores. Its main architectural role is as an independent voter in cross-engine agreement, not as the extractor of record.

### Tables (`tables.py`)
- Row grouping clusters Tesseract words by y-center with tolerance derived from median glyph height; column boundaries from x-gaps; produces a `TableGrid`.
- Line items for receipts/invoices come from grid rows mapped through column-role heuristics (total/qty/price keyword anchors).
- v0 metric is cell-grid F1 (see evaluation plan); full TEDS is a stretch goal.

### Fields (`fields.py`)
- Declarative `FieldSpec`s: label anchors (regex families), normalizers, validators (DOB multi-format parse, document-number charset/length, amount parse, expiry sanity).
- Validator verdicts are binary signals feeding confidence: a value that fails its format validator can never reach auto-accept.

### Confidence (`confidence.py`)
- Composite per field: weighted sum of (a) mean OCR word confidence over the source region, (b) validator pass, (c) normalized cross-engine agreement between OCR and VLM candidates, (d) page quality gate, with a missing-VLM-voter penalty.
- Calibration: isotonic regression mapping composite score to empirical accuracy on the golden set (fit script; Platt scaling fallback for small data).
- Policy: field-tier floors (TARGET: 99.5 percent critical, 97 percent secondary) select `tau_accept` on the risk-coverage curve; `tau_review` separates review from deep-review/flag. Weights, taus, and calibration artifacts are versioned; every change is tied to an eval run.

### Review loop (`review_loop.py`)
- Append-only JSONL store: queue items (doc, field, predicted, scores, engines) and resolutions (corrected value, illegible, or null).
- `export_gold_candidates` turns accepted resolutions into golden-set rows with provenance, closing the flywheel: corrections -> eval -> calibration refits -> threshold changes.

### Eval (`eval.py`)
- Metrics: CER (Levenshtein-based, shipped working), field EM with normalization, cell-grid F1 for tables (TEDS v0), risk-coverage curve and AURC for abstention.
- Harness joins a results JSONL against the golden set and emits per-field-tier, per-bucket tables plus the operating-point report.

### API (`api.py`)
- FastAPI: `POST /documents` (multipart upload -> pipeline -> decisions), `GET /reviews`, `POST /reviews/{doc_id}/{field}` (resolve -> store -> gold export), `GET /health` (engine versions, calibration artifact id, threshold set - the monitoring anchor).
- Sync pipeline for MVP (documents are small and traffic is demo-scale); the AWS variant fans out via S3 event -> Lambda -> queue and is documented in `README.md` Deployment design.

## Deployment topology (local-first)

```
docker compose: api (FastAPI + engines) | label-studio | localstack (S3 substitute)
optional aws demo: S3 upload -> Lambda router -> API Gateway read endpoints
```

Free-tier ceilings and the paid upgrade path are tabulated in `README.md`; nothing in the always-on path accrues cost.
