"""The series of the random tests (``tests/_random_seeds.py``)."""
import pytest

from tests._random_seeds import kind_of, of_series, series_of


def test_a_series_has_other_seeds_of_the_same_kinds() -> None:
    usual = (0, 1, 74, 1148, 5818)
    others = of_series(usual, 20270104)
    assert of_series(usual, 0) == usual and not set(usual) & set(others)
    assert tuple(kind_of(seed) for seed in others) == usual
    assert [(s % 2, s % 3, s % 5, s // 5 % 5) for s in others] == [(s % 2, s % 3, s % 5, s // 5 % 5) for s in usual]


@pytest.mark.parametrize("text, series", [("", (0,)), ("7", (7,)), ("7-9", (7, 8, 9))])
def test_the_variable(text, series) -> None:
    assert series_of(text) == series


@pytest.mark.parametrize("text", ["new", "9-7", "-3"])
def test_a_wrong_value_is_named(text) -> None:
    with pytest.raises(ValueError, match="RANDOM_SERIES"):
        series_of(text)
