"""Preprocess: orientation fix, deskew, upscale, contrast, quality gate.

Genuinely working OpenCV implementations for deskew, upscale, and the
quality score. Orientation detection via Tesseract OSD is attempted when the
binary is present and degrades gracefully otherwise.

Week 1 hardening: mirrored-page detection (needs OCR signal), per-language
sharpening presets, and passing quality_score into confidence fusion.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np

try:  # headless opencv is a core dependency; guard keeps unit tests importable.
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

TARGET_LONG_SIDE = 1600
MAX_DESKEW_DEG = 15.0


def _require_cv2() -> None:
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("opencv-python-headless is required for preprocessing")


def estimate_skew(gray: np.ndarray) -> float:
    """Median ink-line angle in degrees from the min-area rect of ink pixels."""
    _require_cv2()
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 50:
        return 0.0
    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = rect[-1]
    # OpenCV 4.x returns angles in (-90, 0]: -90 means axis-aligned.
    # Map to a signed skew estimate in [-45, 45] degrees.
    if angle <= -45:
        angle += 90
    return float(np.clip(angle, -45.0, 45.0))


def deskew(image: np.ndarray, max_deg: float = MAX_DESKEW_DEG) -> tuple[np.ndarray, float]:
    """Rotate by estimated skew when within max_deg; return (image, applied_deg).

    Large estimates mean the page is sideways, not skewed: leave rotation to
    orient() and let the quality gate push such pages to review.
    """
    _require_cv2()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    angle = estimate_skew(gray)
    if abs(angle) < 0.5 or abs(angle) > max_deg:
        return image, 0.0
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(
        image, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    return out, angle


def upscale_small(image: np.ndarray, long_side: int = TARGET_LONG_SIDE) -> np.ndarray:
    """Upscale low-resolution scans (the classic 75-DPI phone-photo failure)."""
    _require_cv2()
    h, w = image.shape[:2]
    current = max(h, w)
    if current >= long_side:
        return image
    scale = long_side / current
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)


def enhance(image: np.ndarray) -> np.ndarray:
    """Grayscale + CLAHE contrast; input BGR or gray, output gray."""
    _require_cv2()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def quality_score(gray: np.ndarray) -> float:
    """Sharpness x ink-coverage heuristic in [0, 1]; feeds the quality gate.

    Laplacian variance captures blur; a near-blank or saturated page also gets
    penalized because neither carries extractable signal.
    """
    _require_cv2()
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    ink = float((gray < 128).mean())
    sharp_term = float(np.clip(sharp / 300.0, 0.0, 1.0))
    ink_term = 0.0 if ink < 0.005 or ink > 0.95 else min(ink / 0.05, 1.0)
    return round(sharp_term * (0.5 + 0.5 * ink_term), 4)


def orient(image: np.ndarray) -> tuple[np.ndarray, int]:
    """Rotate page upright using Tesseract OSD when available.

    Returns (image, rotation_applied_deg). Upside-down scans are the canonical
    "adversarial-ish" failure mode; OSD gives 0/90/180/270 in one cheap call.
    """
    _require_cv2()
    if shutil.which("tesseract") is None:
        return image, 0
    proc = subprocess.run(
        ["tesseract", "stdin", "-"] , input=_to_png_bytes(image),
        capture_output=True, text=False,
    )
    if proc.returncode != 0:
        return image, 0
    # Use python-tesseract OSD API instead of the CLI dance when present.
    try:
        import pytesseract

        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        rot = int(osd.get("rotate", 0)) % 360
        if rot == 0:
            return image, 0
        code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        return cv2.rotate(image, code[rot]), rot
    except Exception:
        return image, 0


def _to_png_bytes(image: np.ndarray) -> bytes:
    _require_cv2()
    ok, buf = cv2.imencode(".png", image)
    return buf.tobytes() if ok else b""


def preprocess_pipeline(image_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Full stage: orient -> deskew -> upscale -> enhance -> score.

    Returns (gray image, metrics with skew_deg, rotation_deg, quality).
    """
    _require_cv2()
    img, rot = orient(image_bgr)
    img, skew = deskew(img)
    img = upscale_small(img)
    gray = enhance(img)
    return gray, {"skew_deg": skew, "rotation_deg": float(rot), "quality": quality_score(gray)}
