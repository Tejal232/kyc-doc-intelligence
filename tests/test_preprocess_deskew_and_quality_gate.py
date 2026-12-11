import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from kyc_di.preprocess import deskew, estimate_skew, quality_score  # noqa: E402


def _text_lines_page(skew_deg: float = 0.0) -> np.ndarray:
    img = np.full((800, 1000), 255, dtype=np.uint8)
    for i in range(12):
        y = 120 + i * 50
        cv2.line(img, (100, y), (900, y), (0, 0), 3)
    if skew_deg:
        m = cv2.getRotationMatrix2D((500, 400), skew_deg, 1.0)
        img = cv2.warpAffine(img, m, (1000, 800), borderValue=255)
    return img


def test_deskew_corrects_a_five_degree_skewed_page() -> None:
    skewed = _text_lines_page(5.0)
    est = estimate_skew(skewed)
    assert abs(abs(est) - 5.0) < 2.0, "skew estimate should be near 5 deg"
    fixed, applied = deskew(skewed)
    assert abs(abs(applied) - 5.0) < 2.0
    assert abs(estimate_skew(fixed)) < 1.5, "residual skew after deskew should be small"


def test_deskew_leaves_sideways_pages_to_the_orientation_stage() -> None:
    sideways = _text_lines_page(45.0)
    out, applied = deskew(sideways)
    assert applied == 0.0, "large angles exceed MAX_DESKEW_DEG and are not deskewed here"


def test_quality_score_penalizes_blur() -> None:
    sharp = _text_lines_page()
    blurred = cv2.GaussianBlur(sharp, (15, 15), 0)
    assert quality_score(sharp) > quality_score(blurred)


def test_quality_score_penalizes_blank_pages() -> None:
    blank = np.full((400, 400), 255, dtype=np.uint8)
    assert quality_score(blank) == pytest.approx(0.0, abs=1e-6)
