# KYC Document Intelligence

Pitch: a multimodal extraction service for banking and insurance documents (IDs, invoices, claim forms) pairing open OCR with a small open VLM, gating every field through a calibrated confidence policy into auto-accept or human review, with the correction loop feeding the eval set.

## Problem statement, target user, business impact

Banks and insurers still rekey KYC and claims documents by hand: an analyst opens a mobile photo of a passport, a crumpled invoice, or a filled claim form, copies six to twelve fields into the core system, checks that a signature exists, and flags mismatches. Generic OCR fails exactly where the money is - low-DPI scans, rotated or blurry phone photos, Devanagari/Arabic/Latin script mixes, handwriting, tables - so teams fall back on unexamined rules ("trust Tesseract if it returned something") and nobody knows the error rate on auto-processed documents. Rekey errors surface later as AML/CTF findings, fines, and customer rework.

Target user: a compliance operations lead at a fintech or insurer processing 50-500 documents/day who needs measurable per-field accuracy and a defensible accept/review policy. Business impact: at ~15 minutes of analyst time per reviewed document versus ~1 minute of QA sampling per auto-processed one, raising the auto-processing rate from 0 percent to a targeted 70 percent recovers roughly 46 percent of review labor at steady state, with the accuracy floor protecting against AML exposure.

## Why this is L4-level

Chaining Tesseract to FastAPI is a tutorial. The L4 substance here is a decision system, not an extraction demo:

1. A risk-quantified confidence policy. Per-field confidence is a calibrated fusion of four cheap signals (engine word confidence, format-validator verdict, cross-engine agreement between OCR and VLM, image-quality gate). The policy trades precision against coverage along an explicit risk-coverage curve, with the operating point chosen per field tier against a stated precision floor.
2. An evaluation harness where abstention quality is a first-class metric (CER, field exact match, TEDS, AURC), so "we do not know" is scored and upgrades must beat the golden set before shipping.
3. A correction loop that turns every human review into labeled data with provenance, feeding regression evals and calibration refits.
4. Honest constraint engineering: everything runs under a $0 AWS Free Tier footprint with open models and a costed paid upgrade path.

## Datasets

All corpora are public and license-checked; never commit downloaded images to git.

| Dataset | Role | Source |
|---|---|---|
| MIDV-2020 | 1000 mock ID docs (video/scans/photos), field ground truth; Devanagari/Arabic/Cyrillic | https://cvit.iiit.ac.in/usodi/midv2020.php |
| MIDV-500 | 500 video clips, 50 ID types; document classification, field extraction, signature regions | https://cvit.iiit.ac.in/research/projects/cvit-projects/midv-500 |
| SROIE (ICDAR2019) | 1000 scanned receipts; key-info + line-item ground truth | https://github.com/zzzDavid/ICDAR-2019-SROIE |
| CORD | 1000 receipts, structured line-item hierarchy; table eval | https://github.com/clovaai/cord |
| FUNSD | 156 noisy scanned forms; form-field eval | https://guillaumejaume.github.io/FUNSD/ |
| XFUND | Key-value forms in 7 languages; multilingual eval | https://github.com/doc-analysis/XFUND |
| DocVQA | 50k document pages with QA pairs; OCR-vs-VLM gap study | https://www.docvqa.org/datasets |
| RVL-CDIP | 400k grayscale page images, 16 classes; cheap doc-type router classifier | https://adamharley.com/rvl-cdip/ |
| IIT-CDIP | Underlying scan corpus for RVL-CDIP | https://catalog.data.gov/dataset/complex-document-information-processing-cdip-dataset |
| IAM Handwriting | Handwritten lines; CER stress test for review triggers | https://fki.tic.heia-fr.ch/databases/iam-handwriting-database |

## Labeling plan

- Golden eval set: 300 documents - 120 ID pages (MIDV scans), 90 receipts/invoices (SROIE/CORD), 60 forms (FUNSD/XFUND), 30 degraded variants; every field labeled value, null (absent), or illegible (abstention required).
- Tooling: Label Studio in local Docker (open source, $0); schema, adjudication rules, and labeling guide versioned in `docs/`.
- Process: solo pass (~8-10 hours), 10 percent self-audit, disagreement log; 40 documents quarantined as a never-refit holdout.
- Robustness slice: deterministic degradation script (blur, JPEG sweep, rotation, low DPI) applied to already-labeled originals - new eval rows at zero labeling cost.
- Privacy: only mock/public-license documents are labeled; no real customer PII ever enters the pipeline or repo.

## System architecture

```mermaid
flowchart TD
    A[Upload PDF/JPEG/PNG] --> B[Ingest: magic-byte sniff, sha256 doc id, pdftoppm rasterize]
    B --> C[Preprocess: orientation detect, deskew, upscale, CLAHE, quality score]
    C --> D{Doc-type router (RVL-CDIP-trained CNN)}
    D -->|ID card| E[Tesseract + Surya OCR]
    D -->|Invoice/claim| E
    D -->|Form| E
    E --> F[Table structurer: TSV geometry clustering]
    C --> G[Open VLM pass: Qwen2.5-VL-3B, structured JSON prompt]
    F --> H[Field extractor: label-anchored regex + validators]
    G --> I[Field candidates from VLM JSON]
    H --> J[Confidence fusion: OCR conf, validator, cross-engine agreement, quality gate]
    I --> J
    D --> K[Signature-present detector (crop heuristic)]
    K --> J
    J --> L{Calibrated policy}
    L -->|score >= tau_accept| M[Auto-accept into result JSON]
    L -->|tau_review <= score < tau_accept| N[Human review queue]
    N --> O[Corrections -> golden set + calibration refit]
    O --> J
```

Stages communicate through typed contracts (`schemas.py`): ingest yields rasterized pages, preprocess adds a quality score, extraction yields `FieldCandidate` records, fusion yields `FieldDecision` records with component scores preserved for audit. Review corrections feed the golden set and calibration refits; releases must pass the frozen holdout.

## Tech stack

Python 3.11, PyTorch, FastAPI, Pydantic v2, OpenCV, Pillow, pytesseract (Tesseract 5 LSTM), optional Surya OCR/EasyOCR engines, transformers for the VLM, Label Studio (Docker) for labeling, pytest + ruff + mypy, Docker Compose, and demo-only AWS S3 + API Gateway + Lambda.

## Models, baselines, and rationale

- B0 - OCR-only baseline (Week 1-2): Tesseract with language packs, label-anchored regex, format validators. Fast, free, and the honest floor that prices everything added later. Weaknesses: handwriting, tables, rotated photos.
- B1 - OCR + structure (Surya): layout detection, table recognition, 25+ Indic languages; adds table TEDS and multilingual coverage without a VLM.
- B2 - End-to-end open VLM (Qwen2.5-VL-3B-Instruct, quantized, local Docker): strongest on degraded scans, handwriting, and semantic fields, but slow on CPU and prone to hallucinations; unusable alone for KYC without grounding.
- Shipped: hybrid router. OCR engines always run (cheap, per-word confidences); the VLM is invoked for ID/handwriting/table fields and whenever the OCR-path composite score is mid-range. The accept decision uses cross-engine agreement (normalized edit distance between Tesseract and VLM values) as an independent check - that is what kills VLM hallucinations. Rationale: each signal is wrong for different, mostly independent reasons, so the fused score beats any single engine's self-reported confidence.
- Router and detector: doc-type is a small CNN fine-tuned on RVL-CDIP (CPU-only, seconds/page); signature presence is an OpenCV morphology + ink-density heuristic with a tiny SVM on MIDV region ground truth. No GPU, no paid vision API anywhere.

## Evaluation metrics, error analysis, success targets

All numbers are TARGETS, not results.

- Field-level exact match (EM) after normalization, per tier: critical (name, DOB, ID number), secondary (address, expiry, amounts).
- CER on extracted values vs. gold, per language bucket (Latin, Devanagari, mixed) and per degradation bucket.
- Table TEDS: simplified cell-grid F1 in v0 (shipped), APTED-based tree edit distance in stretch; targets on SROIE/CORD ground truth.
- Auto-processing rate at fixed accuracy (primary business metric): auto-accept rate subject to field precision >= 99.5 percent on critical and >= 97 percent on secondary fields; roughly 70 percent coverage at the critical floor on clean ID scans, dropping on degraded slices - the curve itself is the deliverable.
- Abstention quality: risk-coverage curves and AURC; a policy is judged by the curve, and the chosen operating point carries a written business rationale.
- Error analysis: every golden-set miss bucketed as OCR-noise, layout/linking, VLM-hallucination, policy-error (should have abstained), or gold-label error; per-release bucket distribution logged in `docs/evaluation-plan.md`.
- Regression gate: a release ships only if holdout EM and AURC do not degrade beyond a stated epsilon (TARGET 0.5 pp EM).

## Deployment design

Latency TARGETS (local Docker, 4 vCPU, CPU-only): OCR path p95 ~3 s/page; VLM call p95 ~15-25 s/page; full hybrid p95 under 60 s for a 3-page document. Cost: $0 - the service runs entirely in local Docker; AWS is demo-only: S3 (5 GB standard, 20k PUT/2k GET per month, classic free tier) for uploads, API Gateway (1M calls/month) plus Lambda (1M invocations, 400k GB-seconds/month) for the ingest router. PyTorch never runs in Lambda. Verify current terms at https://aws.amazon.com/free/ - AWS moved new accounts to a credit-based plan in 2025. Scaling path: ECS Fargate workers, then a GPU instance or managed OCR (Textract's classic 1,000 pages/month allowance) purely as a costed comparison against the open stack. Monitoring: structured JSON logs per decision with all component scores (the audit artifact), a /health metrics endpoint, weekly confidence-histogram drift checks, and the golden-set regression suite gating CI.

## Risks, failure modes, mitigations

- PII exposure: only mock/public documents are processed; sha256 ids in logs, no filenames kept; S3 server-side encryption plus a 7-day lifecycle rule; git fixtures are synthetic.
- Adversarial and degenerate scans: upside-down, mirrored, blank, or cropped pages hit orientation detection (Tesseract OSD) and the quality gate, which force review; adversarial overlays collapse cross-engine agreement and also route to humans. The policy has no auto-reject path at all.
- AML regulatory exposure: auto-accept is limited to high-confidence, validator-passing fields; every decision keeps provenance (engine, region, component scores) in an append-only audit log; the versioned policy with its precision floors is the artifact an examiner reviews.
- VLM hallucination: constrained JSON output, validator gating, agreement requirement - hallucinated values cannot cross the accept floor.
- Threshold drift as document mix changes: per-doc-type thresholds, weekly drift report, scripted re-calibration (`Makefile`).
- Dataset license/PII hygiene: MIDV/SROIE/CORD are research-licensed mock or anonymized corpora; check each license before redistribution; never commit downloaded images.

## Week-by-week plan

- Week 1 - Foundation and baseline. Ingest, preprocess, Tesseract wrapper with word confidences, field schema + validators, B0 extraction, CER/EM eval harness, 150 golden docs bootstrapped. Exit: end-to-end request returns fields; baseline numbers recorded.
- Week 2 - Structure and confidence v1. Geometric table structuring, receipt line items, cell-grid F1, fusion of OCR conf + validators with auto-accept/review split, risk-coverage curve plotting, review queue (JSONL store + resolve endpoint), Label Studio running. Exit: usable operating point on clean ID scans (TARGET >= 50 percent coverage at a 99 percent precision floor).
- Week 3 - VLM hybrid and calibration. Qwen2.5-VL served locally in Docker, structured prompts, parser hardening, cross-engine agreement signal, isotonic calibration on the golden set, RVL-CDIP doc-type router, signature detector v1. Exit: hybrid beats B0 on coverage-at-fixed-precision; per-component ablation written up.
- Week 4 - Robustness and loop closure. Degradation eval slices (blur, JPEG, rotation, low DPI), multilingual run on XFUND/MIDV subsets, corrections exported into the golden set, failure-bucket analysis, adversarial page suite, API hardening. Exit: error-analysis table complete for 300 docs; abstention metrics reported.
- Week 5 - Deploy and write up. Docker/compose polish, AWS demo wiring (S3 trigger, Lambda router, API Gateway), health/metrics endpoint, README curves with real numbers, benchmark report, cleanup, tags. Exit: reproducible eval script; no TODOs in core modules.

## Repository layout

```
kyc-doc-intelligence/
  README.md
  LICENSE  pyproject.toml  requirements.txt  Dockerfile  docker-compose.yml
  Makefile  .env.example  .gitignore  .github/workflows/ci.yml
  docs/architecture.md  docs/evaluation-plan.md
  src/kyc_di/
    __init__.py  schemas.py  ingest.py  preprocess.py  ocr.py  vlm.py
    tables.py  fields.py  confidence.py  review_loop.py  eval.py  api.py
  tests/  (behavior-named pytest files)
  data/  (gitignored)
```

## Resume bullets

- Built a calibrated confidence-gating policy for KYC document extraction fusing four independent signals (OCR word confidence, format validators, OCR-vs-VLM cross-engine agreement, image-quality gate), targeting 99.5 percent precision on identity-critical fields at a 70 percent auto-processing rate (TARGET) measured by risk-coverage curves and AURC on a 300-document golden set.
- Shipped an open-source hybrid document AI stack (Tesseract, Surya, Qwen2.5-VL) in Docker under a $0 AWS Free Tier footprint, with a human-correction loop that feeds a regression eval suite gating every model and threshold change.

## Stretch goals

- Full APTED-based TEDS and cell-position eval for tables; handwriting specialist (fine-tuned Donut or TrOCR) for claim-form fields on IAM-style data.
- Language detection per region feeding Tesseract language-pack selection; confidence-aware multilingual benchmark across all seven XFUND languages.
- Active-learning sampler that prioritizes review documents whose corrections most reduce calibration uncertainty.
- On-prem GPU serving (vLLM) with measured cost curves vs. the CPU path; Textract cost/accuracy comparison.
- Prompt-injection red-team suite for VLM extraction paths.
