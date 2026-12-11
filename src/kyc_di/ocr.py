"""OCR engines behind a common protocol.

TesseractEngine is genuinely working (pytesseract image_to_data -> Words with
normalized confidence). SuryaEngine/EasyOCREngine document the Week 2-3
wrapper shape; they import their backends lazily so the core package stays
torch-free.

Implementation notes:
- Confidence is ONE fusion signal, never the decision (see confidence.py).
- Word confidences from Tesseract are 0-100 ints; -1 means no confidence and
  maps to 0.0 here.
- Multilingual: pass tessdata langs (eng+hin+ara locally; add packs in the
  Dockerfile).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .schemas import BBox, OcrResult, Word


class OcrEngine(Protocol):
    name: str

    def recognize(self, image_gray: np.ndarray, lang: str = "eng") -> OcrResult:
        """Return words with boxes and normalized confidences in [0, 1]."""
        ...


class TesseractEngine:
    """Working wrapper around pytesseract's TSV word output."""

    name = "tesseract"

    def __init__(self, langs: str = "eng+hin+ara", psm: int = 6) -> None:
        self.langs = langs
        self.psm = psm

    def recognize(self, image_gray: np.ndarray, lang: str | None = None) -> OcrResult:
        import pytesseract  # lazy: binary must exist at call time, not import time

        langs = lang or self.langs
        data = pytesseract.image_to_data(
            image_gray, lang=langs, config=f"--psm {self.psm}",
            output_type=pytesseract.Output.DICT,
        )
        words: list[Word] = []
        confs: list[float] = []
        for i, text in enumerate(data["text"]):
            text = (text or "").strip()
            if not text:
                continue
            raw = float(data["conf"][i])
            conf = 0.0 if raw < 0 else min(raw / 100.0, 1.0)
            words.append(
                Word(
                    text=text,
                    bbox=BBox(
                        x=float(data["left"][i]),
                        y=float(data["top"][i]),
                        w=float(data["width"][i]),
                        h=float(data["height"][i]),
                    ),
                    conf=conf,
                    lang=langs.split("+")[0],
                )
            )
            confs.append(conf)
        mean = float(np.mean(confs)) if confs else 0.0
        return OcrResult(engine=self.name, lang=langs, words=words, page_mean_conf=mean)


class SuryaEngine:
    """Layout + table + multilingual OCR via surya-ocr (extra `[tables]`).

    To implement in Week 2: map Surya's block/line predictions onto the same
    OcrResult contract, and expose detected table regions separately since
    tables.py consumes geometry, not just text.
    """

    name = "surya"

    def recognize(self, image_gray: np.ndarray, lang: str = "eng") -> OcrResult:
        raise NotImplementedError("Week 2: wrap surya-ocr detection into OcrResult")


class EasyOCREngine:
    """Fallback engine for scripts where installed Tesseract packs underperform.

    To implement in Week 4 robustness pass: easyocr.Reader([...]).readtext()
    mapped onto Word; note its confidence scale differs from Tesseract's and
    must be recalibrated before entering fusion.
    """

    name = "easyocr"

    def recognize(self, image_gray: np.ndarray, lang: str = "eng") -> OcrResult:
        raise NotImplementedError("Week 4: EasyOCR fallback wrapper")


def region_mean_conf(result: OcrResult, bbox: BBox) -> float:
    """Mean word confidence over words whose centers fall inside bbox.

    Working glue used by fields.py to attribute confidence to a field's source
    region instead of the whole page.
    """
    picked = [
        w.conf
        for w in result.words
        if bbox.x <= w.bbox.x + w.bbox.w / 2 <= bbox.x + bbox.w
        and bbox.y <= w.bbox.y + w.bbox.h / 2 <= bbox.y + bbox.h
    ]
    return float(np.mean(picked)) if picked else 0.0
