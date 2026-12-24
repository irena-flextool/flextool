"""The shape sentence of a parameter description ("Constant, period or time."), for the assistant's wording and
the docs build.  The schema itself is read by :mod:`flextool.update_flextool.shipped_schema`.
"""
from __future__ import annotations

import re


#: The description's shape sentence: "Constant, period or time." / "Constant or period.".
SHAPE_SENTENCE_RE = re.compile(r"(?<![\w-])(Constant[^.]*\.)")


def shape_sentence(description: str) -> str | None:
    """The shape sentence of a parameter *description* ("Constant, period or time."), ``None`` without one."""
    hit = SHAPE_SENTENCE_RE.search(description)
    return hit.group(1) if hit else None


def shape_tokens(sentence: str) -> list[str]:
    """The shapes a shape sentence lists, lower case: "Constant, period or period+time." → ``["constant",
    "period", "period+time"]`` (a phrase that is not a shape name is a token of its own)."""
    return [t.strip().lower() for t in re.split(r",|\bor\b", sentence.rstrip(".")) if t.strip()]
