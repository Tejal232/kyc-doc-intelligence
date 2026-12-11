"""Table structuring from OCR word geometry.

Working glue (Week 1-2): row clustering by y-center with a glyph-height-derived
tolerance, column ordering by x, and cell-grid F1 inputs for the eval harness.

Week 3: replace the naive x-gap column split with Surya table-structure
predictions; keep this geometry path as the OCR-only baseline (B1 ablation)
and as fallback when Surya is unavailable.
"""

from __future__ import annotations

import numpy as np

from .schemas import OcrResult, TableGrid, Word


def group_rows(words: list[Word], y_tol_factor: float = 0.6) -> list[list[Word]]:
    """Cluster words into visual rows by y-center proximity.

    Tolerance = y_tol_factor * median word height, so the same code works on
    96-DPI scans and 1600-px upscaled photos.
    """
    if not words:
        return []
    heights = sorted(w.bbox.h for w in words)
    tol = max(y_tol_factor * float(np.median(heights)), 1.0)
    rows: list[list[Word]] = []
    anchor: float | None = None
    for w in sorted(words, key=lambda x: x.bbox.y_center):
        if anchor is None or abs(w.bbox.y_center - anchor) > tol:
            rows.append([w])
            anchor = w.bbox.y_center
        else:
            rows[-1].append(w)
            # Slide the anchor toward the running row center for drift tolerance.
            anchor = float(np.mean([x.bbox.y_center for x in rows[-1]]))
    return [sorted(r, key=lambda x: x.bbox.x) for r in rows]


def rows_to_grid(rows: list[list[Word]]) -> TableGrid:
    """Words -> string grid; one row per visual line, cells in x order.

    v0 treats every row break as a cell boundary sequence; real column
    detection (vertical whitespace alignment across rows) is the Week 3 task.
    """
    return TableGrid(rows=[[" ".join(w.text for w in row)] for row in rows])


def split_columns(words: list[Word], gap_factor: float = 2.5) -> list[list[Word]]:
    """Split one row's words into cells at x-gaps wider than gap_factor * median width."""
    if not words:
        return []
    widths = sorted(w.bbox.w for w in words)
    unit = max(float(np.median(widths)), 1.0)
    cells: list[list[Word]] = [[words[0]]]
    for prev, cur in zip(words, words[1:]):
        gap = cur.bbox.x - (prev.bbox.x + prev.bbox.w)
        if gap > gap_factor * unit:
            cells.append([cur])
        else:
            cells[-1].append(cur)
    return cells


def structure_table(ocr: OcrResult) -> TableGrid:
    """Full v0 path: rows by geometry, columns by whitespace within rows."""
    rows = group_rows(ocr.words)
    grid = [[ " ".join(w.text for w in cell) for cell in split_columns(row)] for row in rows]
    return TableGrid(rows=grid)


def cell_texts(grid: TableGrid) -> set[str]:
    """Normalized cell multiset surface for cell-grid F1 (see eval.py)."""
    return {c.strip().casefold() for row in grid.rows for c in row if c.strip()}
