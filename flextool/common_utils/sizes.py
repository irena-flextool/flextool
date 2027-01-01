"""Sizes of files as people read them."""
from __future__ import annotations


def format_size(n: int) -> str:
    """``12.3 MB`` style sizes (decimal units)."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= scale:
            return f"{n / scale:.1f} {unit}"
    return f"{n} B"
