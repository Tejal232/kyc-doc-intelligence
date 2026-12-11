"""Human-correction loop: review queue store and golden-set export.

Working, dependency-free JSONL implementation. This is the flywheel: every
resolution is both an audit record and training/eval data.

Week 4: replace the file store behind the same interface with DynamoDB when
the AWS demo goes interactive; keep the JSONL exporter for git-friendly
golden-set diffs (reviewers can read the PR).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from .schemas import FieldDecision


@dataclass
class ReviewItem:
    doc_id: str
    field_name: str
    predicted: str | None
    score_raw: float
    score_calibrated: float
    decision: str
    page: int = 0
    created_ts: float = 0.0

    def key(self) -> str:
        return f"{self.doc_id}:{self.field_name}"


@dataclass
class Resolution:
    doc_id: str
    field_name: str
    corrected: str | None      # None means __null__ (field absent)
    illegible: bool = False    # True means __illegible__ (abstention was right)
    resolver: str = "solo"
    ts: float = 0.0


class ReviewStore:
    """Append-only queue + resolutions; replayable, diffable, grep-able."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def enqueue(self, decision: FieldDecision, page: int = 0) -> ReviewItem:
        item = ReviewItem(
            doc_id=decision.doc_id,
            field_name=decision.field_name,
            predicted=decision.value,
            score_raw=decision.components.raw,
            score_calibrated=decision.components.calibrated,
            decision=decision.decision.value,
            page=page,
            created_ts=time.time(),
        )
        self._append({"kind": "queue", **asdict(item)})
        return item

    def resolve(self, res: Resolution) -> None:
        res.ts = res.ts or time.time()
        self._append({"kind": "resolution", **asdict(res)})

    def iter_records(self) -> Iterator[dict]:
        if not self.path.exists():
            return iter(())

        def _lines() -> Iterator[dict]:
            with self.path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield json.loads(line)

        return _lines()

    def pending(self) -> list[ReviewItem]:
        """Queue items without a later resolution for the same (doc, field)."""
        resolved: set[str] = set()
        queued: list[ReviewItem] = []
        for rec in self.iter_records():
            if rec["kind"] == "resolution":
                resolved.add(f"{rec['doc_id']}:{rec['field_name']}")
            elif rec["kind"] == "queue":
                queued.append(ReviewItem(**{k: v for k, v in rec.items() if k != "kind"}))
        return [q for q in queued if q.key() not in resolved]

    def export_gold_candidates(self) -> list[dict]:
        """Resolutions -> golden-set rows with provenance.

        Emits gold vocabulary: value string, null, or the __illegible__
        sentinel; consumed by eval.py after human merge into gold.jsonl.
        """
        rows: list[dict] = []
        for rec in self.iter_records():
            if rec["kind"] != "resolution":
                continue
            value = "__illegible__" if rec.get("illegible") else rec.get("corrected")
            rows.append(
                {
                    "doc_id": rec["doc_id"],
                    "field": rec["field_name"],
                    "gold": value,
                    "source": "review_loop",
                    "ts": rec.get("ts", 0.0),
                }
            )
        return rows

    def _append(self, obj: dict) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False) + "\n")
