import numpy as np

from kyc_di.ocr import TesseractEngine, region_mean_conf
from kyc_di.schemas import BBox, OcrResult, Word


def _fake_image_to_data(*args, **kwargs):
    return {
        "text": ["John", "", "Doe", "X1"],
        "conf": [92, -1, 55, 10],
        "left": [10, 40, 50, 300],
        "top": [20, 20, 20, 200],
        "width": [25, 0, 30, 15],
        "height": [14, 0, 14, 14],
    }


def test_tesseract_engine_normalizes_word_confidence_to_unit_range(monkeypatch) -> None:
    import pytesseract

    monkeypatch.setattr(pytesseract, "image_to_data", _fake_image_to_data)
    result = TesseractEngine().recognize(np.zeros((10, 10), dtype=np.uint8))
    confs = {w.text: w.conf for w in result.words}
    assert confs == {"John": 0.92, "Doe": 0.55, "X1": 0.10}
    assert all(0.0 <= w.conf <= 1.0 for w in result.words)
    assert all(w.text != "" for w in result.words), "blank tokens must be dropped"


def test_page_mean_conf_matches_word_mean() -> None:
    words = [
        Word("a", BBox(0, 0, 10, 10), 0.8),
        Word("b", BBox(12, 0, 10, 10), 0.6),
    ]
    res = OcrResult(engine="t", lang="eng", words=words, page_mean_conf=float(np.mean([0.8, 0.6])))
    assert res.page_mean_conf == 0.7


def test_region_mean_conf_only_counts_words_centered_in_the_region() -> None:
    words = [
        Word("in", BBox(10, 10, 20, 10), 0.9),    # center (20,15) inside
        Word("out", BBox(100, 100, 20, 10), 0.1),  # center (110,105) outside
    ]
    res = OcrResult(engine="t", lang="eng", words=words)
    assert region_mean_conf(res, BBox(0, 0, 50, 50)) == 0.9


def test_region_mean_conf_empty_region_returns_zero() -> None:
    res = OcrResult(engine="t", lang="eng", words=[Word("w", BBox(0, 0, 5, 5), 0.9)])
    assert region_mean_conf(res, BBox(500, 500, 40, 40)) == 0.0
