"""The ``(did you mean 'x'?)`` clause of a message about an unknown name."""
from __future__ import annotations

import difflib
from collections.abc import Iterable


def did_you_mean(name: str, candidates: Iterable[str], cutoff: float = 0.6) -> str:
    """`` (did you mean 'existing'?)`` with the closest of *candidates* to *name* (:func:`difflib.get_close_matches`,
    the threshold Python's own name suggestions use), or an empty string when none is close."""
    hits = difflib.get_close_matches(name, list(candidates), n=1, cutoff=cutoff)
    return f" (did you mean {hits[0]!r}?)" if hits else ""
