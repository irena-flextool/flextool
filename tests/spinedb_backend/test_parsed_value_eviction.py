"""Parsed values do not outlive their rows.

``SpineDBBackend.parameter_values`` decodes each value without spinedb-api's per-item parse cache
(``decode_value``); the validators that read ``item["parsed_value"]`` drop the cached parse right after
(``_validators._common._parsed_then_evict``).  The latter relies on a spinedb-api private API contract: each
``PublicItem`` exposes ``.mapped_item`` (a :class:`MappedItemBase`) and the mapped item's ``parsed_value`` is a
lazy property backed by an ``_parsed_value`` instance attribute.  If a future spinedb-api release changes this
shape these tests fail with a message pointing at the code to revisit.

The tests use ``examples.sqlite`` (built from its canonical JSON): small, and with map values.
"""
from __future__ import annotations


import pytest

from flextool.spinedb_backend import SpineDBBackend


# ---------------------------------------------------------------------------
# API-drift contract — the spinedb-api shape the validators' eviction relies on.
# ---------------------------------------------------------------------------


def test_mapped_item_parsed_value_contract() -> None:
    """:class:`MappedItem` (spinedb-api) exposes the lazy ``parsed_value``
    property + ``_parsed_value`` backing attribute that ``_parsed_then_evict`` drops.

    If this test fails the spinedb-api API has drifted; revisit
    ``flextool.input_derivation._validators._common._parsed_then_evict``.  Specifically check that:

    * ``PublicItem.mapped_item`` still returns the underlying
      :class:`MappedItemBase`.
    * ``MappedItem._parsed_value`` still names the cached parsed object.
    * ``MappedItem.parsed_value`` is still a lazy property that
      re-evaluates from ``value`` + ``type`` when ``_parsed_value`` is
      ``None``.
    """
    from spinedb_api.db_mapping_base import PublicItem
    from spinedb_api.mapped_items import ParameterValueItem

    # PublicItem.mapped_item -> MappedItem.
    public_attr = getattr(PublicItem, "mapped_item", None)
    assert public_attr is not None, (
        "spinedb-api API drift: PublicItem.mapped_item missing — "
        "revisit _validators/_common._parsed_then_evict."
    )
    assert isinstance(public_attr, property), (
        "spinedb-api API drift: PublicItem.mapped_item is no longer a "
        "property — revisit _validators/_common._parsed_then_evict."
    )

    # ParameterValueItem.parsed_value is a property (the lazy-parse hook).
    pv_attr = getattr(ParameterValueItem, "parsed_value", None)
    assert isinstance(pv_attr, property), (
        "spinedb-api API drift: ParameterValueItem.parsed_value is no "
        "longer a property — revisit _validators/_common._parsed_then_evict."
    )

    # _parsed_value is an instance attribute set in __init__; we can't
    # check it on the class object directly, but we can confirm
    # has_value_been_parsed (the public predicate) still exists.
    assert hasattr(ParameterValueItem, "has_value_been_parsed"), (
        "spinedb-api API drift: MappedItem.has_value_been_parsed "
        "missing — revisit _validators/_common._parsed_then_evict."
    )


# ---------------------------------------------------------------------------
# Behaviour — eviction happens and re-parse works.
# ---------------------------------------------------------------------------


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
    if best is None:
        pytest.skip("No (class, param) with map-typed rows in examples.sqlite")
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


def test_parsed_value_reparse_after_eviction(
    backend_with_index: SpineDBBackend,
) -> None:
    """After eviction, accessing ``parsed_value`` re-parses identically: a caller that reads a row evicted
    earlier (``_parsed_then_evict``) gets the same value."""
    cl_par = _get_map_class_param(backend_with_index)
    rows = backend_with_index._get_parameter_value_index()[cl_par]
    if not rows:
        pytest.skip("no rows for selected (class, param)")

    sample = rows[0]
    # Force parse, snapshot a serialisable form, drop, re-parse.
    before = sample["parsed_value"]
    before_to_database = before.to_database()
    sample.mapped_item._parsed_value = None
    assert sample.mapped_item._parsed_value is None, "eviction didn't stick"

    after = sample["parsed_value"]
    assert after is not None, "re-parse returned None"
    assert after.to_database() == before_to_database, (
        "re-parse produced a different value — the drop+re-parse "
        "round-trip is not lossless; revisit eviction strategy."
    )
