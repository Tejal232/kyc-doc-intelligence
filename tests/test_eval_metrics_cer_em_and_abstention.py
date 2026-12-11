import pytest

from kyc_di.eval import ScoreRow, cell_grid_f1, cer, edit_distance, field_exact_match, summarize


def test_cer_matches_known_edit_distances() -> None:
    assert cer("kitten", "sitting") == pytest.approx(3 / 6)
    assert cer("same", "same") == 0.0
    assert cer("", "") == 0.0
    assert cer("", "hallucinated") == 1.0, "fabricated text on empty gold is max error"


def test_edit_distance_symmetric_and_edge_cases() -> None:
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("", "abcd") == 4
    assert edit_distance("abcd", "") == 4


def test_field_exact_match_requires_normalized_nonempty_equality() -> None:
    assert field_exact_match("asha rao", "asha rao")
    assert not field_exact_match("", "")
    assert not field_exact_match("asha rao", "asha raoo")


def test_cell_grid_f1_scores_table_match_partial_and_empty() -> None:
    perfect = cell_grid_f1({"item", "qty", "price"}, {"item", "qty", "price"})
    assert perfect["f1"] == 1.0
    partial = cell_grid_f1({"a", "b", "c", "d"}, {"a", "b", "x"})
    assert partial["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert partial["recall"] == pytest.approx(0.5, abs=1e-3)
    assert cell_grid_f1(set(), set())["f1"] == 1.0


def test_summarize_reports_auto_rate_precision_and_aurc() -> None:
    rows = [
        ScoreRow("d1", "person_name", "Asha Rao", "Asha Rao", accepted=True, score=0.95),
        ScoreRow("d1", "date_of_birth", "1990-04-02", "1990-04-03", accepted=True, score=0.80),
        ScoreRow("d2", "person_name", "Bo Lin", "Bo Lin", accepted=False, score=0.40),
        ScoreRow("d2", "expiry_date", None, None, accepted=False, score=0.0),
    ]
    report = summarize(rows)
    assert report["n_fields"] == 3, "null/illegible gold excluded from EM scoring"
    assert report["auto_accept_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert report["precision_on_accepted"] == 0.5, "one of two accepted fields is wrong"
    assert 0.0 <= report["aurc"] <= 1.0
