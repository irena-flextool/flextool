"""Parsed values do not outlive their rows.

``SpineDBBackend.parameter_values`` decodes each value without spinedb-api's per-item parse cache
(``decode_value``).

The test uses ``examples.sqlite`` (built from its canonical JSON): small, and with map values.
"""
from __future__ import annotations


import pytest

from flextool.spinedb_backend import SpineDBBackend


@pytest.fixture(scope="module")
def backend_with_index(examples_db_path) -> SpineDBBackend:
    """A backend whose ``_parameter_value_index`` is populated (unfiltered: the parse cache does not depend on
    the scenario).  ``examples_db_path`` (tests/conftest.py) is a per-worker ``examples.sqlite`` built from its
    canonical JSON in tmp, never the checkout's file (CLAUDE.md invariant #3)."""
    b = SpineDBBackend(str(examples_db_path))
    yield b
    b.close()


def _get_map_class_param(backend: SpineDBBackend) -> tuple[str, str]:
    """The ``(class, param)`` with the most ``map``-typed values (the values whose parse holds real memory)."""
    index = backend._get_parameter_value_index()
    best: tuple[str, str] | None = None
    best_count = 0
    for (cls, par), rows in index.items():
        map_rows = [r for r in rows if r["type"] == "map"]
        if len(map_rows) > best_count:
            best = (cls, par)
            best_count = len(map_rows)
    assert best is not None, "no map-typed value in examples.sqlite"
    return best


def test_parameter_values_leaves_no_parse_cached(backend_with_index: SpineDBBackend) -> None:
    """After ``parameter_values()`` no row it read holds a parsed value: it decodes without the item's cache."""
    cl_par = _get_map_class_param(backend_with_index)
    rows = backend_with_index._get_parameter_value_index()[cl_par]
    for r in rows:
        r.mapped_item._parsed_value = None
    frame = backend_with_index.parameter_values(cl_pars=[cl_par], header="x,y,value", filter_in_type=["map"])
    assert frame.height > 0
    leftover = [r for r in rows if r.mapped_item.has_value_been_parsed()]
    assert leftover == [], f"{len(leftover)} rows of {cl_par} hold a parsed value after parameter_values()."


