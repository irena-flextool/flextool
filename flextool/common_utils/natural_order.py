"""The order of names that have numbers in them."""
from __future__ import annotations

import re


def natural_key(label: str) -> tuple:
    """The sort key of names: case ignored, runs of digits as numbers (``node2`` before ``node10``); names that differ in
    case or leading zeros only, by code point."""
    parts = re.split(r"([0-9]+)", label.casefold())
    return tuple(int(part) if i % 2 else part for i, part in enumerate(parts)), label
