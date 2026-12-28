"""Python's cyclic garbage collector and code that creates millions of objects."""
from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def no_cycle_collection() -> Iterator[None]:
    """Pause Python's cyclic garbage collector, as it was on entry afterwards.

    For code that creates millions of tracked objects (the cells of a workbook, the values of a results database): the
    collector, triggered by the allocations, walks the ever larger heap again and again, which can take most of the time.
    Memory freed by reference counting is freed as usual; only reference cycles wait for the collector.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


__all__ = ["no_cycle_collection"]
