"""Evaluation metrics: CER, field EM, table cell-grid F1 (TEDS v0), abstention.

`eval` is not a reserved word, but shadowing the builtin inside a package is
harmless here. Working implementations for everything the Week 1-2 harness
needs; APTED-based TEDS is the stretch replacement behind `table_teds`.

Run as a script (Week 2):
    python -m kyc_di.eval --results out.jsonl --gold gold.jsonl
joins on (doc_id, field), prints the per-tier report and risk-coverage
summary, exits non-zero if the regression gate (docs/evaluation-plan.md) trips.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

from .confidence import aurc, risk_coverage_curve


def edit_distance(a: str, b: str) -> int:
    """Classic Levenshtein DP with two rolling rows; O(len(a)*len(b))."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(gold: str, pred: str) -> float:
    """Character error rate; gold="" => 0 iff pred empty else 1 (bounded)."""
    if not gold:
        return 0.0 if not pred else 1.0
    return edit_distance(gold, pred) / len(gold)


def field_exact_match(gold_norm: str, pred_norm: str) -> bool:
    """EM on canonicalized values (caller applies fields.normalize_for_match)."""
    return gold_norm == pred_norm and gold_norm != ""


def cell_grid_f1(gold_cells: set[str], pred_cells: set[str]) -> dict[str, float]:
    """Simplified TEDS v0: set-based cell F1 over normalized table cells."""
    if not gold_cells and not pred_cells:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    hits = len(gold_cells & pred_cells)
    p = hits / len(pred_cells) if pred_cells else 0.0
    r = hits / len(gold_cells) if gold_cells else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def table_teds(gold_grid: list[list[str]], pred_grid: list[list[str]]) -> float:
    """Stretch goal: APTED tree edit similarity per docs/evaluation-plan.md."""
    raise NotImplementedError("v0 uses cell_grid_f1; full TEDS is a stretch goal")


@dataclass
class ScoreRow:
    doc_id: str
    field: str
    gold: str | None          # None = __null__, "__illegible__" sentinel supported
    pred: str | None
    accepted: bool            # policy auto-accepted this field
    score: float


def summarize(rows: list[ScoreRow]) -> dict[str, float]:
    """EM / CER on scored rows plus abstention stats over accepted rows."""
    scored = [r for r in rows if r.gold not in (None, "__illegible__")]
    accepted = [r for r in scored if r.accepted]
    ems = [float(field_exact_match((r.gold or "").casefold(), (r.pred or "").casefold())) for r in scored]
    cers = [cer(r.gold or "", r.pred or "") for r in scored]
    acc_correct = [
        float(field_exact_match((r.gold or "").casefold(), (r.pred or "").casefold()))
        for r in accepted
    ]
    curve = risk_coverage_curve(
        [r.score for r in accepted],
        [field_exact_match((r.gold or "").casefold(), (r.pred or "").casefold()) for r in accepted],
    )
    return {
        "n_fields": len(scored),
        "n_accepted": len(accepted),
        "em": round(sum(ems) / len(ems), 4) if ems else 0.0,
        "mean_cer": round(sum(cers) / len(cers), 4) if cers else 0.0,
        "auto_accept_rate": round(len(accepted) / len(scored), 4) if scored else 0.0,
        "precision_on_accepted": round(sum(acc_correct) / len(acc_correct), 4) if acc_correct else 0.0,
        "aurc": aurc(curve),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Golden-set eval harness")
    ap.add_argument("--results", required=True, help="JSONL: doc_id, field, value, accepted, score")
    ap.add_argument("--gold", required=True, help="JSONL: doc_id, field, gold")
    args = ap.parse_args(argv)
    gold: dict[tuple[str, str], str | None] = {}
    for line in open(args.gold, encoding="utf-8"):
        if line.strip():
            rec = json.loads(line)
            gold[(rec["doc_id"], rec["field"])] = rec.get("gold")
    rows: list[ScoreRow] = []
    for line in open(args.results, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        rows.append(
            ScoreRow(
                doc_id=rec["doc_id"],
                field=rec["field"],
                gold=gold.get((rec["doc_id"], rec["field"])),
                pred=rec.get("value"),
                accepted=bool(rec.get("accepted")),
                score=float(rec.get("score", 0.0)),
            )
        )
    report = summarize(rows)
    json.dump(report, sys.stdout, indent=2)
    print()
    # Regression gate (epsilon values from docs/evaluation-plan.md) joins Week 2.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
