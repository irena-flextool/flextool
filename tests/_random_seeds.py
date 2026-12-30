"""The seeds of the tests that compare random models with a model of the test's own.

Such a test has a fixed set of seeds, series 0.  Another series has as many models of the same kinds with other numbers::

    RANDOM_SERIES=20270104 pytest -m release_only -n 8 tests/model/test_*random*.py tests/engine/test_reserve_full_subunit.py
    RANDOM_SERIES=20270104-20270107 ...           # four times as many

A failure names the seed or the series; the same series gives it again.  Every number is a series, so the date is one that nobody has run."""
from __future__ import annotations

import os
from collections.abc import Iterable

import pytest

VARIABLE = "RANDOM_SERIES"
USUAL = 0
#: Seeds this far apart are of the same kind: what a test chooses by ``seed % 2``, ``% 3``, ``% 5`` and ``// 5 % 5`` stays, and so does :func:`kind_of`.
STEP = 7500


def kind_of(seed: int) -> int:
    """The seed of the usual series in the place of *seed*: for what a test gives to some of its seeds only."""
    return seed % STEP


def of_series(seeds: Iterable[int], series: int) -> tuple[int, ...]:
    """The *seeds* of the usual series, or as many others."""
    return tuple(seed + series * STEP for seed in seeds)


def series_of(text: str) -> tuple[int, ...]:
    """The series that the variable names: ``7`` or ``7-9``; without a value the usual one."""
    if not text.strip():
        return (USUAL,)
    first, _, last = text.partition("-")
    try:
        found = tuple(range(int(first), int(last or first) + 1))
    except ValueError:
        found = ()
    if not found:
        raise ValueError(f"{VARIABLE}={text!r}: give one number (20270104) or the first and the last (20270104-20270107).")
    return found


def random_models(test):
    """Decorator of a test that has the argument ``series``: no default run and no workflow has it (``release_only``), and it runs once for each series asked for.
    What only the usual models have (that so many of them have a shortfall) is asserted with ``series == USUAL``."""
    return pytest.mark.release_only(pytest.mark.parametrize("series", series_of(os.environ.get(VARIABLE, "")))(test))
