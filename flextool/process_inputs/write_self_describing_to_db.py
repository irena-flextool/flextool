"""What a workbook (the SheetData objects of read_self_describing_excel) changes in an input database, given to the writer
of input data (:mod:`flextool.input_writer`), which writes it in one commit or not at all.

The classes and the parameters are those of the database (made from the FlexTool template); a workbook brings entities,
alternatives, activities, values and scenarios.  What does not fit the database is listed with its cell, and the caller says
whether the rest is written (:mod:`flextool.process_inputs.refused_items`).
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator
from typing import Any, NamedTuple

from flextool.input_data import ArrayValue, MapValue, StoredValue
from flextool.input_writer import (
    AddAlternative,
    AddEntity,
    CannotWrite,
    Change,
    InputWriteError,
    Refusal,
    RemoveAll,
    SetActivity,
    SetMetadata,
    SetScenario,
    SetValue,
    Written,
    write_input,
)
from flextool.process_inputs.alternative_sheet import is_alternative_sheet_data
from flextool.process_inputs.refused_items import listing
from flextool.process_inputs.read_self_describing_excel import (
    EMPTY_MARKER,
    ENTITY_DESCRIPTION,
    ENTITY_EXISTENCE,
    LADDER_ROW,
    NULL_MARKER,
    SCENARIO_DESCRIPTION,
    Cell,
    SheetData,
)

logger = logging.getLogger(__name__)



# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _natural_key(v: Any) -> tuple[int, Any]:
    """Sort key that orders integer-like strings numerically.

    Index values arrive as strings from the Excel reader.  A plain
    string sort orders an integer axis (e.g. ladder tiers) lexically —
    ``"1","10","11",…,"2"`` — silently reordering it versus the authored
    ``"1","2",…,"10","11"``.  Returns ``(0, int)`` for integer-like values so
    they sort numerically ahead of, and separately from, genuine strings
    ``(1, str)`` — keeping the order total and deterministic for mixed axes.
    """
    try:
        return (0, int(str(v)))
    except (TypeError, ValueError):
        return (1, str(v))


def _is_multidimensional(sheet: SheetData) -> bool:
    """Return True if the sheet's entity class has more than one dimension."""
    for ec in sheet.metadata.entity_classes:
        if len(ec.dimensions) > 1:
            return True
    return False


# Map parameters whose index is a number, not a name: a workbook carries every index as text, so their indexes
# are turned back into floats (``unit.delay`` {2.0: 0.2, 3.0: 0.5}).  The part-load curve's load level is the
# other float index, one level deep or under a period; it comes from the shape registry (_load_axis_parameters).
_FLOAT_INDEX_PARAMETERS: frozenset[tuple[str, str]] = frozenset({("unit", "delay"), ("connection", "delay")})
# The name of the load level of a nested part-load curve as the export writes it (an AxisName.L level).
_LOAD_LEVEL = "load"


def _load_axis_parameters() -> frozenset[tuple[str, str]]:
    """The (class, parameter) pairs with a shape that has the part-load curve's load level."""
    from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES, AxisName, shape_to_axes
    return frozenset(key for key, shapes in PARAM_ALLOWED_SHAPES.items()
                     if any(AxisName.L in shape_to_axes(s).map_levels for s in shapes))


def _float_index_parameters() -> frozenset[tuple[str, str]]:
    """The (class, parameter) pairs whose 1-level Map index is a float: delay and the part-load curves."""
    return _FLOAT_INDEX_PARAMETERS | _load_axis_parameters()


def _map_value(index_name: str, indexes: list, values: list) -> MapValue:
    """The map of some rows, in their order.  ``ValueError`` where only some indexes of a float index are numbers."""
    if len(set(map(type, indexes))) > 1:
        number, text = (next(i for i in indexes if isinstance(i, kind)) for kind in (float, str))
        raise ValueError(f"the keys of the map are numbers and texts, for example {number:g} and '{text}'")
    return MapValue(index_name or "x", "float" if indexes and isinstance(indexes[0], float) else "str", indexes, values)


def _array_value(index_name: str, values: list) -> ArrayValue:
    """The array of the cells *values*: of numbers when the first is one, else of texts."""
    if None in values:
        raise ValueError(f"the array has a cell {NULL_MARKER}, and an array cannot hold a null")
    if values and not isinstance(values[0], float):
        return ArrayValue(index_name, "str", [str(v) for v in values])
    try:
        return ArrayValue(index_name, "float", [float(v) for v in values])
    except ValueError as exc:
        raise ValueError("the array has numbers and texts") from exc


class _Unusable(NamedTuple):
    """In the place of a value: why the cells make none."""

    fault: str


def _made(make: Callable[..., Any], *args: Any) -> Any:
    try:
        return make(*args)
    except ValueError as exc:
        return _Unusable(str(exc))


def _float_load_levels(value: MapValue) -> MapValue:
    """*value* with the indexes of every level named ``load`` turned into floats (a nested part-load curve)."""
    indexes = [_float_index(i) for i in value.indexes] if value.index_name == _LOAD_LEVEL else list(value.indexes)
    values = [_float_load_levels(v) if isinstance(v, MapValue) else v for v in value.values]
    return _map_value(value.index_name, indexes, values)


def _float_index(value: Any) -> Any:
    """An index read from a workbook as a float when it is a number; anything else stays as it is."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _registry_facet_targets() -> "dict[tuple[str, str], list[tuple[str, tuple[str, ...], frozenset[str]]]]":
    """Return the registry's facet-target map.

    Keys are ``(entity_class, facet_key)`` — e.g. ``("commodity", "price")`` and
    ``("commodity", "quantity")``.  Values are lists of
    ``(canonical_param_name, outer_axis_names, facet_keys)`` tuples covering
    EVERY allowed shape with a facet leaf for that entity class.  The
    caller picks the right canonical name by matching the observed outer
    axis vocabulary to ``outer_axis_names`` (e.g. ``("tier",)`` vs
    ``("period", "tier")``).
    """
    from flextool.engine.input._param_shapes import (
        LeafKind,
        PARAM_ALLOWED_SHAPES,
        facet_keys,
        shape_to_axes,
    )

    out: dict[tuple[str, str], list[tuple[str, tuple[str, ...], frozenset[str]]]] = {}
    axis_to_label = {"d": "period", "t": "time", "i": "tier"}
    for (ec, pname), shapes in PARAM_ALLOWED_SHAPES.items():
        for shape in shapes:
            axes = shape_to_axes(shape)
            if axes.leaf is not LeafKind.FACET_PRICE_QUANTITY:
                continue
            outer = tuple(
                axis_to_label.get(getattr(ax, "value", ""), getattr(ax, "value", ""))
                for ax in axes.map_levels
            )
            fkeys = facet_keys(axes.leaf)
            for fk in fkeys:
                out.setdefault((ec, fk), []).append((pname, outer, fkeys))
    return out


def _index_tuple(rec: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Build the (axis_name, value) tuple for *rec* in left-to-right order.

    Combines ``extra_index_values`` (left of rightmost) with the
    ``(index_name, index_value)`` pair from the standard record fields.
    """
    parts: list[tuple[str, str]] = []
    for axis, val in rec.get("extra_index_values") or []:
        if val is not None:
            parts.append((axis, val))
    if rec.get("index_name") and rec.get("index_value") is not None:
        parts.append((rec["index_name"], rec["index_value"]))
    return tuple(parts)


def _combine_facet_records(
    records: list[dict[str, Any]],
    ladder_parameter: str | None = None,
    sheet_name: str = "",
) -> list[dict[str, Any]]:
    """Combine facet-leaf records emitted by the ladder reader into single
    nested-Map records per canonical parameter.

    The reader treats the two ``parameter: price`` / ``parameter: quantity``
    Excel columns as separate parameter records.  Spine encodes them as a
    single nested Map under a canonical name (e.g.
    ``commodity.price_ladder_cumulative``) — the registry tells us which.

    Each ladder parameter lives on its own dedicated sheet that names it: *ladder_parameter* is the sheet's
    ``ladder`` row (:data:`LADDER_ROW`), which must name one of the candidates; a workbook from FlexTool 4.8 or
    earlier has no such row and its *sheet_name* is the parameter name.  The name is the authoritative
    disambiguator: when two canonical params share the same outer-axes
    shape (``price_ladder_annual`` and ``price_ladder_cumulative`` both allow a 2d ``(tier,)`` Map, so do
    ``fee_above`` and ``fee_below``), matching on ``outer_axes`` alone would silently pick whichever the
    registry happens to list first, relabelling the parameter.  A workbook of an older data version names a
    parameter as that version did, and is written to a database of it, so the workbook's name is kept.

    Records that don't match the registry's facet vocabulary pass through
    unchanged.
    """
    from flextool.update_flextool.db_migration.common import renamed_to

    facet_targets = _registry_facet_targets()
    own_name = ladder_parameter or sheet_name

    # Bucket key: (entity_class, entity_byname, alternative, outer_index_tuple)
    # where outer_index_tuple is the (axis, value)... part of the row.
    BucketKey = tuple[str, tuple, str, tuple[tuple[str, str], ...]]
    buckets: dict[BucketKey, dict[str, Any]] = {}
    # Track which record-list positions belong to each bucket, so we can
    # drop them in one go.
    bucket_indices: dict[BucketKey, list[int]] = {}
    # Per (entity_class, entity_byname, alt) — track the outer-axes
    # signature so all rows in one group share the same canonical param.
    group_axes: dict[tuple[str, tuple, str], tuple[str, ...]] = {}

    drop_indices: set[int] = set()
    #: The first key that a ladder has twice.
    doubled: dict[tuple[str, tuple, str, str], str] = {}
    out: list[dict[str, Any]] = []

    for i, rec in enumerate(records):
        pname = rec.get("param_name") or ""
        ec = rec.get("entity_class") or ""
        targets = facet_targets.get((ec, pname))
        if not targets:
            continue
        # This record is a facet-leaf candidate.  We must still check that
        # the index axes line up with a registered shape.
        idx_pairs = _index_tuple(rec)
        outer_axes = tuple(axis for axis, _ in idx_pairs)
        # Pick the registered (canonical_name, outer_axes, fkeys) entry
        # whose outer_axes matches our observed axes.  The facet axes
        # never appear in the index tuple (they're separate columns), so
        # equality is exact.  The sheet's ladder row names the parameter; without one the sheet name picks
        # among them, and failing that only a single candidate parameter is unambiguous.
        candidates = [cand for cand in targets if cand[1] == outer_axes]
        if not candidates:
            # No registered shape matches; treat as a normal record.
            continue
        named = [cand for cand in candidates if (ec, cand[0]) == renamed_to(ec, own_name)]
        if named:
            match = (own_name, *named[0][1:])
        elif ladder_parameter:
            raise ValueError(
                f"The '{LADDER_ROW}' row names '{ladder_parameter}', but a ladder of entity class '{ec}' with the "
                f"index {', '.join(outer_axes) or '(none)'} can only be "
                f"{' or '.join(sorted({cand[0] for cand in candidates}))}.")
        elif len({cand[0] for cand in candidates}) == 1:
            match = candidates[0]
        else:
            raise ValueError(
                f"A ladder of entity class '{ec}' (index {', '.join(outer_axes)}) can belong to "
                f"{' or '.join(sorted({cand[0] for cand in candidates}))}: name the parameter in the sheet's "
                f"'{LADDER_ROW}' row (sheet '{sheet_name}').")

        canonical_name, _axes, fkeys = match
        alt = rec.get("alternative") or ""
        ent = rec.get("entity_byname") or ()
        group_key = (ec, ent, alt)
        prior = group_axes.get(group_key)
        if prior is not None and prior != outer_axes:
            # Same (entity, alt) carries TWO different outer-axes shapes.
            # The registry allows depth-2 and depth-3 to coexist on the
            # same entity (price_ladder_annual), but only one canonical
            # name per (entity, alt) — we refuse to merge silently in
            # that case.  Surface a warning and keep the records as-is.
            logger.warning(
                "Facet records for %s.%s under (%s, alt=%s) carry mixed "
                "index axes %s vs %s; skipping facet combination.",
                ec, canonical_name, ent, alt, prior, outer_axes,
            )
            continue
        group_axes[group_key] = outer_axes

        bkey: BucketKey = (ec, ent, alt, idx_pairs)
        bucket = buckets.get(bkey)
        if bucket is None:
            bucket = {
                "canonical_name": canonical_name,
                "facet_keys": fkeys,
                "facet_values": {},
                "template": rec,
            }
            buckets[bkey] = bucket
            bucket_indices[bkey] = []
        if pname in fkeys:
            if pname in bucket["facet_values"]:
                doubled.setdefault((ec, ent, alt, canonical_name), ", ".join(key for _axis, key in idx_pairs))
            bucket["facet_values"][pname] = rec.get("value")
            bucket_indices[bkey].append(i)
            drop_indices.add(i)

    if not buckets:
        return records

    # Group buckets by (entity_class, entity_byname, alt, canonical_name)
    # to build one Map per canonical record.
    GroupKey = tuple[str, tuple, str, str]
    grouped: dict[GroupKey, list[tuple[tuple[tuple[str, str], ...], dict[str, Any]]]] = (
        defaultdict(list)
    )
    for bkey, bucket in buckets.items():
        ec, ent, alt, idx_pairs = bkey
        gkey = (ec, ent, alt, bucket["canonical_name"])
        grouped[gkey].append((idx_pairs, bucket))

    # Emit one combined record per group.
    template_alt: dict[GroupKey, dict[str, Any]] = {}
    for gkey, entries in grouped.items():
        ec, ent, alt, canonical_name = gkey
        # Determine outer-axes signature (uniform across entries within a
        # group — group_axes guarantees it).
        sample_pairs = entries[0][0]
        outer_axes = tuple(axis for axis, _ in sample_pairs)

        # The rows' order (the database's, from the export), except that a level whose keys are all whole numbers
        # (the 1-based tiers) is put in numeric order, 1, 2, …, 10 (as _build_nested_map does).  A stable sort on
        # those levels only: a level of names (periods p5, p10) keeps its row order.
        numeric = [all(_natural_key(e[0][level][1])[0] == 0 for e in entries) for level in range(len(outer_axes))]
        entries.sort(key=lambda e: tuple(_natural_key(v) if numeric[i] else (0, 0) for i, (_, v) in enumerate(e[0])))

        # Build the nested Map.  Inner-leaf Map: facet -> value (axis=
        # "price" per the DB encoding hack).
        facet_keys_order = list(entries[0][1]["facet_keys"])
        # Canonical ordering: price, quantity
        if set(facet_keys_order) == {"price", "quantity"}:
            facet_keys_order = ["price", "quantity"]
        else:
            facet_keys_order.sort()

        def _leaf_map(facet_values: dict[str, Any]) -> MapValue:
            # The keys (price / quantity) say what they are: the level has the default label, which is not stored, as in
            # the canonical databases.
            return _map_value("x", facet_keys_order, [facet_values.get(k) for k in facet_keys_order])

        if len(outer_axes) == 1:
            # Depth-2 Map(tier -> facet_map)
            inner_indexes = [pairs[0][1] for pairs, _ in entries]
            inner_values = [_leaf_map(b["facet_values"]) for _, b in entries]
            top_map = _map_value(outer_axes[0], inner_indexes, inner_values)
        elif len(outer_axes) == 2:
            # Depth-3 Map(period -> Map(tier -> facet_map)).  Group by
            # first axis (period).
            from collections import defaultdict as _dd
            by_period: "dict[str, list[tuple[str, dict[str, Any]]]]" = _dd(list)
            for pairs, bucket in entries:
                p_val = pairs[0][1]
                t_val = pairs[1][1]
                by_period[p_val].append((t_val, bucket["facet_values"]))
            period_indexes = list(by_period.keys())  # insertion order
            period_values = []
            for p in period_indexes:
                inner_entries = by_period[p]
                tier_indexes = [t for t, _ in inner_entries]
                tier_values = [_leaf_map(fv) for _, fv in inner_entries]
                period_values.append(_map_value(outer_axes[1], tier_indexes, tier_values))
            top_map = _map_value(outer_axes[0], period_indexes, period_values)
        else:
            # Shouldn't happen for registered facet shapes.
            continue

        template = entries[0][1]["template"]
        combined = dict(template)
        combined["param_name"] = canonical_name
        combined["value"] = _Unusable(_twice(doubled[gkey])) if gkey in doubled else top_map
        combined["index_value"] = None
        combined["index_name"] = None
        combined.pop("extra_index_values", None)
        combined["data_type"] = "map"
        template_alt[gkey] = combined

    # Final output: original records minus dropped ones, plus combined.
    for i, rec in enumerate(records):
        if i in drop_indices:
            continue
        out.append(rec)
    out.extend(template_alt.values())
    return out


def _twice(key: str) -> str:
    return f"the key '{key}' stands twice, so FlexTool cannot tell which value to use"


def _build_nested_map(
    entries: list[tuple[tuple[tuple[str, str], ...], Any]],
) -> MapValue:
    """Build a depth-N nested ``MapValue`` from per-leaf ``(index_pairs, value)``.

    ``index_pairs`` is the left-to-right ``((axis0, val0), (axis1, val1),
    …)`` tuple for one leaf cell (length N == nesting depth).  All entries
    must share the same depth and the same per-level axis names.  Returns
    ``val0 -> (val1 -> … -> leaf)`` with each level's
    ``index_name`` set from its axis, preserving the first-seen order of
    keys at every level (numeric-aware so an integer axis stays
    ``1,2,…,10`` rather than the lexical ``1,10,…,2``).

    The leaf scalar values are inserted verbatim — the reader has already
    coerced them to the declared leaf dtype (e.g. ``float``).  ``ValueError`` for a leaf that is there twice.
    """
    # Recursive grouping on the first axis, preserving insertion order.
    def _recurse(
        rows: list[tuple[tuple[tuple[str, str], ...], Any]],
        above: tuple[str, ...] = (),
    ) -> MapValue:
        axis_name = rows[0][0][0][0]
        # Group rows by this level's value, keeping first-seen order.
        order: list[str] = []
        buckets: dict[str, list[tuple[tuple[tuple[str, str], ...], Any]]] = (
            defaultdict(list)
        )
        for pairs, val in rows:
            key = pairs[0][1]
            if key not in buckets:
                order.append(key)
            # Drop the consumed (this-level) pair for the recursion.
            buckets[key].append((pairs[1:], val))
        # Ordering policy: when EVERY key at this level is integer-like,
        # sort numerically so an integer axis stays 1,2,…,10,11 rather than
        # the lexical 1,10,11,…,2 a string sort yields.  Otherwise preserve
        # the first-seen (authoring / sheet-row) order — a genuine string
        # axis (e.g. branch names ``realized``, ``f1``) must NOT be
        # alphabetised, which would silently reorder it versus the source.
        if all(_natural_key(k)[0] == 0 for k in order):
            order.sort(key=_natural_key)
        indexes: list[str] = []
        values: list[Any] = []
        for key in order:
            child_rows = buckets[key]
            indexes.append(key)
            if child_rows and child_rows[0][0]:
                # Deeper levels remain — recurse.
                values.append(_recurse(child_rows, (*above, key)))
            else:
                # Leaf level — single value per key.
                if len(child_rows) > 1:
                    raise ValueError(_twice(", ".join((*above, key))))
                values.append(child_rows[0][1])
        return _map_value(axis_name, indexes, values)

    return _recurse(entries)


def _group_multi_index_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split out generic multi-index (nested-Map) records.

    A record carrying a non-empty ``extra_index_values`` describes ONE leaf
    of a depth-N nested float Map (the stochastic ``_s`` reader and the
    ladder reader both emit these).  Facet-leaf ladder records are already
    consumed upstream by :func:`_combine_facet_records`, so anything still
    carrying ``extra_index_values`` here is a GENERIC nested Map that has no
    other reconstruction path.

    Returns ``(passthrough, nested_map_records)``: ``passthrough`` keeps
    every record WITHOUT ``extra_index_values`` for the existing
    scalar/single-index grouper; ``nested_map_records`` are the rebuilt
    collapsed records (one per entity/param/alt group) with a nested Map
    ``value``.
    """
    passthrough: list[dict[str, Any]] = []
    # group key -> list of (index_pairs, value)
    groups: dict[tuple, list[tuple[tuple[tuple[str, str], ...], Any]]] = (
        defaultdict(list)
    )
    templates: dict[tuple, dict[str, Any]] = {}

    for rec in records:
        extra = rec.get("extra_index_values")
        if not extra or rec.get("index_value") is None:
            passthrough.append(rec)
            continue
        pairs = _index_tuple(rec)  # full left-to-right (axis, value) tuple
        if len(pairs) < 2:
            # Not genuinely multi-level after dropping empties — let the
            # single-index grouper handle it.
            passthrough.append(rec)
            continue
        key = (
            rec["entity_class"],
            rec["entity_byname"],
            rec["param_name"],
            rec["alternative"],
        )
        groups[key].append((pairs, rec["value"]))
        if key not in templates:
            templates[key] = rec

    nested: list[dict[str, Any]] = []
    load_params = _load_axis_parameters()
    for key, entries in groups.items():
        rec = dict(templates[key])
        rec["value"] = _made(_build_nested_map, entries)
        if (key[0], key[2]) in load_params and isinstance(rec["value"], MapValue):
            rec["value"] = _made(_float_load_levels, rec["value"])
        rec["index_value"] = None
        rec["index_name"] = None
        rec.pop("extra_index_values", None)
        rec["data_type"] = "map"
        nested.append(rec)

    return passthrough, nested


def _group_map_records(
    records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records into scalar records and grouped Map records.

    Scalar records have no ``index_value``.  Map records share the same
    (entity_class, entity_byname, param_name, alternative) key and are
    collected into a single Map value per group.

    Generic multi-index records (carrying ``extra_index_values`` — emitted
    by the stochastic ``_s`` reader) are first peeled off and rebuilt into
    depth-N nested Maps via :func:`_group_multi_index_records`; the
    remaining single-index records flow through the original logic below.

    Returns:
        (scalar_records, map_records) where each map_record is a dict with
        keys identical to an input record but ``value`` replaced by a
        :class:`~flextool.input_data.MapValue` or an :class:`~flextool.input_data.ArrayValue` of all the grouped index
        entries.
    """
    records, nested_maps = _group_multi_index_records(records)

    scalars: list[dict[str, Any]] = []
    # key -> list of (index_value, value) in insertion order
    map_groups: dict[tuple, list[tuple[str, Any]]] = defaultdict(list)
    # key -> first record (used as template for the collapsed record)
    map_templates: dict[tuple, dict[str, Any]] = {}

    for rec in records:
        if rec["param_name"] == ENTITY_EXISTENCE:
            scalars.append(rec)
            continue

        if rec.get("index_value") is not None:
            key = (
                rec["entity_class"],
                rec["entity_byname"],
                rec["param_name"],
                rec["alternative"],
            )
            map_groups[key].append((rec["index_value"], rec["value"]))
            if key not in map_templates:
                map_templates[key] = rec
        else:
            scalars.append(rec)

    # Build collapsed Map records
    collapsed: list[dict[str, Any]] = []
    float_index = _float_index_parameters()
    for key, entries in map_groups.items():
        indexes = [e[0] for e in entries]
        if (key[0], key[2]) in float_index:
            indexes = [_float_index(i) for i in indexes]
        values = [e[1] for e in entries]
        index_name = map_templates[key].get("index_name") or "index"
        rec = dict(map_templates[key])
        # When the source sheet's data type marks this parameter as an
        # array (e.g. ``"string (array)"`` / ``"boolean (array)"``), the
        # cells are array-expanded rows where the index cell holds the
        # array slot number OR the period token.  The value is an array
        # again, as ``model.solves``, ``solve.realized_periods`` and
        # friends must be, with the index name of the sheet.
        dtype = (rec.get("data_type") or "").lower()
        is_array_dtype = "(array)" in dtype or dtype.endswith(" array") or dtype == "array"
        if indexes == [EMPTY_MARKER] and values == [""] and "(" not in dtype:
            value = ""  # the marker in a text column without an index
        elif indexes and all(i == EMPTY_MARKER for i in indexes):
            # The marker of an empty Array or Map: an explicit empty override (solve.contains_solves = [],
            # solve.fixes = {}) is a value, not "no value", which would inherit a lower-ranked alternative's.
            if is_array_dtype:
                value = _array_value(index_name, [])
            else:
                value = _map_value(index_name, [], [])
        elif is_array_dtype:
            value = _made(_array_value, index_name, values)
        else:
            value = _made(_map_value, index_name, indexes, values)
        rec["value"] = value
        rec["index_value"] = None  # no longer individual
        collapsed.append(rec)

    collapsed.extend(nested_maps)
    return scalars, collapsed


# ---------------------------------------------------------------------------
# The changes for the writer of input data
# ---------------------------------------------------------------------------


def _values_of_records(sheet: SheetData) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The records of *sheet* as ``(scalars, maps)`` with one record per value, its ``value`` complete.

    The reader emits ``price`` / ``quantity`` as separate per-row records; the registry tells us they belong to a
    canonical Map-valued parameter (e.g. ``commodity.price_ladder_cumulative``).  They are combined BEFORE the generic
    Map grouper so that the resulting Map goes through as a single record."""
    return _group_map_records(
        _combine_facet_records(sheet.records, sheet.metadata.ladder_parameter, sheet.sheet_name))


def _key_of(rec: dict[str, Any]) -> tuple[str, tuple[str, ...], str, str | None]:
    return rec["entity_class"], rec["entity_byname"], rec["param_name"], rec["alternative"]


def _what(rec: dict[str, Any]) -> str:
    """The value of the record *rec* in a message, as the writer names it."""
    from flextool.input_derivation._validators._common import value_label   # here: it loads the engine

    cls, byname, parameter, alternative = _key_of(rec)
    if not alternative:
        return f"{cls} '{', '.join(byname)}', parameter '{parameter}'"
    return value_label(cls, parameter, StoredValue(byname, alternative, None, None))


def _of_values(sheet: SheetData) -> Iterator[dict[str, Any]]:
    """The records of the values of parameters in *sheet*, one for each value: constants first."""
    for records in _values_of_records(sheet):
        yield from (rec for rec in records if rec["param_name"] and rec["param_name"] not in (ENTITY_EXISTENCE, ENTITY_DESCRIPTION))


def sheet_values(sheet: SheetData) -> dict[tuple[str, tuple[str, ...], str, str], Any]:
    """The parameter values an import takes from *sheet*: ``{(class, entity_byname, parameter, alternative):
    value}``, the first where the sheet gives several.  ``ValueError`` for cells that make no value."""
    values: dict[tuple[str, tuple[str, ...], str, str], Any] = {}
    for rec in _of_values(sheet):
        if isinstance(rec["value"], _Unusable):
            raise ValueError(f"{_what(rec)}: {rec['value'].fault}")
        values.setdefault((rec["entity_class"], rec["entity_byname"], rec["param_name"], rec["alternative"]), rec["value"])
    return values


def workbook_changes(sheets: Iterable[SheetData]) -> Iterator[Change]:
    """The changes that write the *sheets*, each with its cell.  An item that several rows or sheets give comes once, as the
    first gives it: a parameter that is a constant or a map by period stands on two sheets, and workbooks of older versions
    have its constant on both.  A value or an activity that stands twice on one sheet, and not the same, is refused, like a key
    that stands twice in a map."""
    sheets = list(sheets)
    seen: set[tuple] = set()

    def is_new(*item: Any) -> bool:
        if item in seen:
            return False
        seen.add(item)
        return True

    of_data, scenarios = [], []
    for sheet in sheets:
        if is_alternative_sheet_data(sheet):        # in the workbook's order, with their descriptions
            yield from (AddAlternative(rec["alternative"], rec["value"] or "", Cell(sheet.sheet_name, *rec["cell"]))
                        for rec in sheet.records if is_new("alternative", rec["alternative"]))
        elif _is_scenario_sheet(sheet):
            scenarios.append(sheet)
        else:
            of_data.append(sheet)
    # A value that a sheet of plain entities gives counts before that of a sheet of links.
    for sheet in sorted(of_data, key=_is_multidimensional):
        name, records = sheet.sheet_name, sheet.records
        for alternative, cell in ((rec["alternative"], rec["cell"]) for rec in records if rec["alternative"]):
            if is_new("alternative", alternative):
                yield AddAlternative(alternative, where=Cell(name, *cell))
        dimensions = {ec.class_name: ec.dimensions for ec in sheet.metadata.entity_classes}
        entities = [(cls, byname, (row, 0)) for cls in dimensions for byname, row in zip(sheet.link_entities, sheet.link_rows)]
        entities += [(rec["entity_class"], rec["entity_byname"], rec["cell"]) for rec in records
                     if rec["entity_class"] and rec["entity_byname"]]
        for cls, byname, cell in entities:
            if not is_new("entity", cls, byname):
                continue
            of = dimensions.get(cls, ())
            # What a link is made of may have no sheet of its own.
            for of_cls, element in zip(of, byname) if len(of) > 1 and len(of) == len(byname) else ():
                if element and is_new("entity", of_cls, (element,)):
                    yield AddEntity(of_cls, (element,), where=Cell(name, *cell))
            yield AddEntity(cls, byname, where=Cell(name, *cell))
        values = list(_of_values(sheet))
        differ = _given_differently(name, [rec for rec in records if rec["param_name"] == ENTITY_EXISTENCE] + values)
        for rec in records:
            cls, byname, kind, alternative = _key_of(rec)
            where = Cell(name, *rec["cell"])
            if kind == ENTITY_DESCRIPTION:
                yield AddEntity(cls, byname, rec["value"], where)
            elif kind == ENTITY_EXISTENCE and is_new("activity", cls, byname, alternative):
                what = f"the activity of {cls} '{', '.join(byname)}'"
                if not alternative:
                    yield CannotWrite(what, _NO_ALTERNATIVE, where)
                elif fault := differ.get(_key_of(rec)):
                    yield CannotWrite(f"{what} (alternative '{alternative}')", fault, where)
                else:
                    yield SetActivity(cls, byname, alternative, bool(rec["value"]), where)
        for rec in values:
            if not is_new(*_key_of(rec)):
                continue
            where = Cell(name, *rec["cell"])
            if not rec["alternative"]:
                yield CannotWrite(_what(rec), _NO_ALTERNATIVE, where)
            elif fault := differ.get(_key_of(rec)):
                yield CannotWrite(_what(rec), fault, where)
            elif isinstance(rec["value"], _Unusable):
                yield CannotWrite(_what(rec), rec["value"].fault, where)
            else:
                yield SetValue(*_key_of(rec), rec["value"], where)
    for sheet in scenarios:
        yield from _scenario_changes(sheet, is_new)


def _given_differently(sheet: str, values: list[dict[str, Any]]) -> dict[tuple, str]:
    """Of the *values* and activities of one *sheet*, those that it gives twice and not the same: ``{key: what is wrong, with the
    cell of the first that differs}``."""
    first: dict[tuple, dict[str, Any]] = {}
    differ: dict[tuple, str] = {}
    for rec in values:
        given = first.setdefault(_key_of(rec), rec)
        if given is not rec and given["value"] != rec["value"]:
            differ.setdefault(_key_of(rec), f"the sheet gives it another value in cell {Cell(sheet, *rec['cell']).name}")
    return differ


_NO_ALTERNATIVE = "the row names no alternative"


# ---------------------------------------------------------------------------
# Scenario sheet handling
# ---------------------------------------------------------------------------


def _scenario_changes(sheet: SheetData, is_new: Callable[..., bool]) -> Iterator[Change]:
    """The scenarios of a scenario sheet (:func:`~flextool.process_inputs.read_self_describing_excel.parse_scenario_sheet`): a
    record has the scenario's name in ``entity_byname``, an alternative and its rank as ``value``, or the description."""
    stacks: dict[str, dict[str, int]] = {}
    descriptions: dict[str, str] = {}
    cells: dict[str, Cell] = {}
    for rec in sheet.records:
        (name, *_), alternative, where = rec["entity_byname"], rec["alternative"], Cell(sheet.sheet_name, *rec["cell"])
        stack = stacks.setdefault(name, {})
        cells.setdefault(name, where)
        if rec["param_name"] == SCENARIO_DESCRIPTION:
            if rec["value"]:
                descriptions[name] = rec["value"]
        elif alternative and alternative != ENTITY_EXISTENCE:
            stack.setdefault(alternative, rec["value"])
            if is_new("alternative", alternative):
                yield AddAlternative(alternative, where=where)
    for name, stack in stacks.items():
        yield SetScenario(name, sorted(stack, key=stack.__getitem__), descriptions.get(name), cells[name])


def _is_scenario_sheet(sheet: SheetData) -> bool:
    """Whether *sheet* is the scenario sheet: the reader gives it the one entity class ``scenario``
    (:func:`~flextool.process_inputs.read_self_describing_excel.parse_scenario_sheet`)."""
    return [ec.class_name for ec in sheet.metadata.entity_classes] == ["scenario"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def merge_behaviour_marker_values(stored: str, restored: str) -> str:
    """The value of a marker that is both in the database (*stored*) and in the workbook (*restored*).

    Two JSON objects are merged: list fields are unioned (stored items first, then the workbook's new ones),
    other fields take the workbook's value.  Otherwise the workbook's value wins.
    """
    try:
        old, new = json.loads(stored), json.loads(restored)
    except (TypeError, ValueError):
        return restored
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return restored
    merged = dict(old)
    for key, value in new.items():
        if isinstance(value, list) and isinstance(old.get(key), list):
            merged[key] = list(old[key]) + [item for item in value if item not in old[key]]
        else:
            merged[key] = value
    return json.dumps(merged)


def _extensions_with_data(sheets: Iterable[SheetData]) -> dict[str, list[str]]:
    """The extensions whose classes, parameters or value-list entries (a choice that a sheet gives) the *sheets* hold, with
    the names of these."""
    from flextool.update_flextool.extensions import items_by_extension

    classes: set[str] = set()
    definitions: set[tuple[str, str]] = set()
    choices: set[tuple[str, str, str]] = set()
    for sheet in sheets:
        for record in sheet.records:
            cls = record.get("entity_class")
            if not cls:
                continue
            classes.add(cls)
            if record.get("param_name") and record["param_name"] not in (ENTITY_EXISTENCE, ENTITY_DESCRIPTION):
                definitions.add((cls, record["param_name"]))
                if isinstance(record.get("value"), str):
                    choices.add((cls, record["param_name"], record["value"]))
        if sheet.link_entities:
            classes.update(ec.class_name for ec in sheet.metadata.entity_classes)
    return items_by_extension(classes, definitions, choices)


def import_sheets(sheets: list[SheetData], db_url: str, *, listed: Iterable[str] | None = None, new_target: bool = False,
                  **options: Any) -> None:
    """:func:`write_sheet_data_to_db` (with its *options*) into a database that also gets the extensions that the workbook lists
    (*listed*; ``None`` for a workbook from before the list) or has data of.

    - A database at this FlexTool's data version gets those it lacks, in the same commit (a database below data version 88 has
      every extension).
    - With *new_target* (the import plan built the database for this import, :mod:`workbook_import`) and a list in
      the workbook, a database at data version 88 or later leaves out the other extensions first: a workbook of an
      earlier data version than this FlexTool's is imported into the v25 template migrated up to its version, which
      has every extension, and gets its own extensions here.

    Prints one line per extension the database gets because of the workbook."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.extensions import leave_out_of_new, shipped_tags, with_dependencies

    needed = _extensions_with_data(sheets)
    listed = None if listed is None else set(listed) & set(shipped_tags().dependencies)
    wanted = set(needed) | (listed or set())
    got: frozenset[str] = frozenset()
    if new_target and listed is not None:
        got = leave_out_of_new(db_url, wanted) - with_dependencies(listed)
    if options.get("data_version") in (None, FLEXTOOL_DB_VERSION):
        options["extensions"] = wanted
    got |= write_sheet_data_to_db(sheets, db_url, **options)
    titles = shipped_tags().titles
    for name in sorted(got):
        if name in needed:
            why = "the workbook has data of " + ", ".join(needed[name])
        elif listed and name in listed:
            why = "the workbook lists it"
        else:
            why = "an extension the workbook uses needs it"
        print(f"Installed the extension {titles.get(name, name)} ({name}): {why}.")


def write_sheet_data_to_db(
    sheet_data_list: list[SheetData],
    db_url: str,
    purge_first: bool = True,
    keep_entities: bool = False,
    *,
    markers: Iterable[tuple[str, str]] = (),
    extensions: Collection[str] = (),
    data_version: int | None = None,
    write_rest: Callable[[InputWriteError], bool] = lambda refused: False,
) -> frozenset[str]:
    """Write parsed SheetData objects into an input database, in one commit or not at all.

    When the database refuses some of it (a parameter it does not have, an entity of an unknown class, a row without an
    alternative, ...), *write_rest* is asked, with an ``InputWriteError`` that lists what is refused, whether the rest is to be
    written.  If not, this error is raised, and nothing is written.

    Args:
        sheet_data_list: Output of :func:`read_self_describing_excel`.
        db_url: The database (a URL or a path).
        purge_first: Take the data of the database away (the classes and the parameters stay).  If not, a value or an activity
            that the database has is kept, with a warning in the log.
        keep_entities: Keep the entities when purging: those of a new database (like ``upDown``).
        markers: The behaviour-change markers of the workbook (:func:`read_behaviour_markers`) for the metadata.  A name stays
            unique: one that the database has is joined with it (:func:`merge_behaviour_marker_values`).
        extensions: Extensions that the database gets, if it lacks them.
        data_version: The version of a new database for an older workbook.

    Returns the extensions that the database got."""
    joined: dict[str, str] = {}
    for name, value in markers:
        joined[name] = merge_behaviour_marker_values(joined[name], value) if name in joined else value

    def changes() -> Iterator[Change]:
        if purge_first:
            yield RemoveAll(keep_entities)
        yield from workbook_changes(sheet_data_list)
        yield from (SetMetadata(name, value, merge_behaviour_marker_values) for name, value in joined.items())

    def write(without: Collection[Refusal] = ()) -> Written:
        return write_input(db_url, changes(), "Imported data from self-describing Excel", extensions=extensions,
                           keep_existing=not purge_first, without=without, data_version=data_version)

    try:
        written = write()
    except InputWriteError as exc:
        if not exc.refused:
            raise
        refused = InputWriteError(listing(exc)[0], exc.refused, exc.rest)
        if not write_rest(refused):
            raise refused from None
        written = write(exc.refused)        # (it stops if the database has changed so that more is refused now)
    for kept in written.kept:
        logger.warning("The database already has %s: kept, the workbook's is not imported.", kept)
    return frozenset(written.extensions)
