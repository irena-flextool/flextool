"""The order of names that have numbers in them."""
from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal
from itertools import pairwise

_DECIMAL = re.compile(r"([0-9]+(?:\.[0-9]+)?)")
#: A range of years (``2020-2029``, ``2020-39``), not a date (``2020-01-15``): group 1 is its start.
_RANGE = re.compile(r"(?<![0-9-])([0-9]+)[-–][0-9]+(?![0-9]|-[0-9])")


def natural_key(label: str) -> tuple:
    """The sort key of names: case ignored, runs of digits as numbers (``node2`` before ``node10``); names that differ in
    case or leading zeros only, by code point."""
    return _whole_numbers(label), label


def _whole_numbers(label: str) -> tuple:
    parts = re.split(r"([0-9]+)", label.casefold())
    return tuple(int(part) if i % 2 else part for i, part in enumerate(parts))


def _decimals(label: str) -> tuple:
    if re.fullmatch(r"-[0-9]+(?:\.[0-9]+)?", label):
        return "", Decimal(label), ""
    parts = _DECIMAL.split(label.casefold())
    return tuple(Decimal(part) if i % 2 else part for i, part in enumerate(parts))


def ascends(names: Sequence[str], *, decimals_only: bool = False) -> bool:
    """Whether *names* stand in ascending order, with ``2030.10`` read as a decimal number or (without *decimals_only*) as two
    whole ones."""
    readings = (_decimals,) if decimals_only else (_decimals, _whole_numbers)
    return any(all(key(a) <= key(b) for a, b in pairwise(names)) for key in readings)


def time_order(names: Sequence[str]) -> list[int]:
    """The places of the *names* of periods in the order of time: their own order when it ascends (:func:`ascends`), else
    ascending with ``2030.25`` as a decimal number and a range (``2020-2029``) by its start; equal ones keep their order."""
    places = range(len(names))
    if ascends(names):
        return list(places)
    return sorted(places, key=lambda at: _decimals(_RANGE.sub(r"\1", names[at])))
