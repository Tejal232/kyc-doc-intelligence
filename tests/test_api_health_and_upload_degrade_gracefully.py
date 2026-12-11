import pytest

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from kyc_di.api import app  # noqa: E402

PNG_1x1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000a49444154789c6300010000050001"
    "0d0a2db40000000049454e44ae426082"
)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


def test_health_reports_policy_thresholds_and_engine_availability(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "version" in body
    assert set(body["policy"]) == {
        "tau_accept_critical",
        "tau_accept_secondary",
        "tau_review",
        "quality_gate",
    }
    assert isinstance(body["engines"]["tesseract_cli"], bool)


def test_upload_of_unsupported_bytes_returns_hashed_record_not_crash(client: TestClient) -> None:
    resp = client.post("/documents", files={"file": ("scan.exe", b"MZ\x90\x00junk", "application/octet-stream")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["kind"] == "unknown"
    assert body["note"] == "unsupported format"


def test_png_upload_yields_decisions_or_honest_degradation_note(client: TestClient) -> None:
    resp = client.post("/documents", files={"file": ("id.png", PNG_1x1, "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["doc_id"]) == 16
    # Either the OCR path ran (fields present) or the note explains the missing stack.
    assert body["fields"] or body["note"]


def test_review_resolve_roundtrip(client: TestClient) -> None:
    resp = client.post(
        "/reviews/doc123/date_of_birth",
        json={"corrected": "1990-04-02", "illegible": False},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "recorded"
