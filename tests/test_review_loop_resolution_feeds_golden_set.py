from pathlib import Path

from kyc_di.review_loop import Resolution, ReviewStore
from kyc_di.schemas import (
    Decision,
    FieldDecision,
    FieldScoreComponents,
    Tier,
)


def _decision(value: str | None = "02-04-1990") -> FieldDecision:
    return FieldDecision(
        doc_id="abcd1234ef567890",
        field_name="date_of_birth",
        tier=Tier.CRITICAL,
        value=value,
        decision=Decision.REVIEW,
        components=FieldScoreComponents(0.7, 1.0, 0.5, 0.8, raw=0.61, calibrated=0.61),
        engine="tesseract",
    )


def test_enqueue_then_pending_then_resolve_clears_the_queue(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "reviews.jsonl")
    store.enqueue(_decision(), page=0)
    assert len(store.pending()) == 1
    store.resolve(Resolution(doc_id="abcd1234ef567890", field_name="date_of_birth", corrected="1990-04-02"))
    assert store.pending() == []


def test_resolution_exports_gold_rows_with_provenance(tmp_path: Path) -> None:
    store = ReviewStore(tmp_path / "reviews.jsonl")
    store.resolve(Resolution(doc_id="d1", field_name="person_name", corrected="Asha Rao"))
    store.resolve(Resolution(doc_id="d2", field_name="expiry_date", corrected=None, illegible=True))
    rows = store.export_gold_candidates()
    by_doc = {r["doc_id"]: r for r in rows}
    assert by_doc["d1"]["gold"] == "Asha Rao"
    assert by_doc["d2"]["gold"] == "__illegible__"
    assert all(r["source"] == "review_loop" for r in rows)


def test_store_is_append_only_and_replayable_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "reviews.jsonl"
    first = ReviewStore(path)
    first.enqueue(_decision(value="P1234567"))
    reopened = ReviewStore(path)
    pending = reopened.pending()
    assert len(pending) == 1
    assert pending[0].predicted == "P1234567"
