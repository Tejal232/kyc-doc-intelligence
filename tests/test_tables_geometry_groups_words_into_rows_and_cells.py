from kyc_di.schemas import BBox, OcrResult, Word
from kyc_di.tables import cell_texts, group_rows, split_columns, structure_table


def _w(text: str, x: float, y: float, w: float = 30, h: float = 14) -> Word:
    return Word(text=text, bbox=BBox(x, y, w, h), conf=0.9)


def test_rows_are_grouped_by_y_center_within_glyph_height_tolerance() -> None:
    words = [
        _w("item", 20, 100), _w("qty", 200, 102), _w("price", 400, 98),
        _w("rice", 20, 160), _w("2", 200, 160), _w("10.00", 400, 161),
    ]
    rows = group_rows(words)
    assert len(rows) == 2
    assert [w.text for w in rows[0]] == ["item", "qty", "price"]
    assert [w.text for w in rows[1]] == ["rice", "2", "10.00"]


def test_word_with_far_y_center_starts_a_new_row() -> None:
    rows = group_rows([_w("a", 0, 0), _w("b", 0, 200)])
    assert len(rows) == 2


def test_columns_split_on_large_horizontal_gaps_only() -> None:
    row_words = [_w("total", 0, 0, w=40), _w("1", 45, 0, w=10), _w("99.00", 300, 0, w=50)]
    cells = split_columns(row_words)
    texts = [" ".join(w.text for w in cell) for cell in cells]
    assert texts == ["total 1", "99.00"]


def test_structure_table_produces_grid_rows_for_teds_v0() -> None:
    words = [_w("a", 0, 0), _w("b", 300, 0), _w("c", 0, 60)]
    grid = structure_table(OcrResult(engine="t", lang="eng", words=words))
    assert grid.rows == [["a", "b"], ["c"]]


def test_cell_texts_normalizes_and_drops_blanks() -> None:
    from kyc_di.schemas import TableGrid

    grid = TableGrid(rows=[["Total ", "1,234.00"], ["", " "]])
    assert cell_texts(grid) == {"total", "1,234.00"}
