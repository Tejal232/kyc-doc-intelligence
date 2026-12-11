# Evaluation Plan

All numbers in this document are TARGETS. This file is also the living error log; each release appends a row to the error-analysis table below.

## Ground truth

- 300-document golden set (see README Labeling plan): 120 mock ID docs (MIDV-2020 scans), 90 receipts/invoices (SROIE, CORD), 60 forms (FUNSD, XFUND), 30 degraded variants.
- Per-field label vocabulary: value string, `__null__` (field absent on page), `__illegible__` (present but unreadable - the only correct machine output is abstention).
- 40 documents quarantined as the never-refit holdout. Calibration and threshold fitting use the remaining 260 only.
- Degradation slices (deterministic seeds): clean, blur, JPEG q30, rotated 15/90/180, 75-DPI downsample.
- Language buckets: Latin, Devanagari, Arabic, mixed.

## Metrics

1. CER (character error rate). `edit_distance(gold, pred) / len(gold)`, reported as mean per bucket and as 1 - mean CER. Shipped in `src/kyc_di/eval.py::cer`.
2. Field exact match (EM). After field-specific normalization (casefold, whitespace collapse, punctuation-insensitive for names; canonical date/amount forms). Reported per tier:
   - Critical: person name, date of birth, document number, expiry date.
   - Secondary: address, nationality, gender, vendor name, total amount, line-item count.
3. Table quality. v0: cell-grid F1 - gold and predicted cells normalized, matched by content, precision/recall/F1 reported; approximates TEDS without tree alignment. Stretch: APTED-based TEDS.
4. Auto-processing rate at fixed accuracy (primary). For the accept policy: the fraction of fields (and whole documents) auto-accepted, constrained to field precision >= TARGET 99.5 percent on critical tier and >= TARGET 97 percent on secondary. The headline artifact is the curve, not a single point. Overall auto-processing rate TARGET at the floor: >= 70 percent on clean ID scans, >= 45 percent on degraded slices (all TARGETS).
5. Abstention quality.
   - Risk-coverage curve: sweep tau from 1.0 down; coverage = fraction accepted; risk = 1 - precision among accepted.
   - AURC (area under risk-coverage): lower is better; TARGET <= 0.02 on critical tier (measured, never assumed).
   - Coverage at perfect risk (leftmost point) as a sanity readout.
6. Hallucination rate: accepted predictions absent from the page text region (checked via fuzzy match against OCR word set) - TARGET < 0.1 percent on critical fields.

## Operating policy under test

`auto_accept` iff calibrated score >= tau_accept AND validator pass AND quality gate pass; `review` band between tau_review and tau_accept; below tau_review deep-review. No auto-reject exists in the policy, so AML false-negative risk is bounded by review capacity, and the plan must keep the review queue size honest.

## Regression gate (CI)

A model, prompt, weight, or threshold change ships only if, on the holdout:
- critical EM does not drop more than 0.5 pp,
- AURC does not worsen more than 0.003,
- hallucination rate does not increase.

The eval script exits non-zero on violation, and `ci.yml` runs the fast CPU-only subset on every push.

## Error-analysis protocol

Every golden-set miss is bucketed by the eval script (with a manual pass on 10 percent):

| Bucket | Definition | Typical fix |
|---|---|---|
| ocr-noise | engine misread; VLM also wrong or absent | preprocess, engine swap |
| layout-linking | text read but wrong field assignment | anchors, table structuring |
| vlm-hallucination | VLM value not on page | tighter parse, agreement gate |
| policy-error | should have abstained (accepted-but-wrong) | recalibrate, raise floor |
| gold-label-error | our label was wrong | relabel, loop note |

policy-error count is the metric the L4 story lives on: it should trend toward zero as calibration refits with review-loop data.

## Release error log

| Release | Eval set | Critical EM | Secondary EM | CER (Latin) | AURC | Auto-rate @ floor | policy-errors | Notes |
|---|---|---|---|---|---|---|---|---|
| v0.1 (B0 OCR-only) | 300-doc | (record here) | | | | | | Week 2 numbers |
| v0.2 (hybrid) | 300-doc | | | | | | | Week 3 numbers |
| v1.0 | 300-doc + holdout | | | | | | | Week 5 final |
