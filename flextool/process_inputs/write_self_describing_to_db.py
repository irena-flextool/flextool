"""Write SheetData objects (from read_self_describing_excel) to a SpineDB.

The writer uses a two-pass import strategy:
  1. First pass  — sheets with 1-dimensional entity classes (node, unit, …)
  2. Second pass — sheets with multi-dimensional entity classes (unit__inputNode, …)

This guarantees that base entities exist before relationship entities reference them.

Entity classes and parameter definitions are assumed to already exist in the
target database (initialized from the FlexTool template).  This module only
adds entities, alternatives, entity_alternatives, and parameter_values.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from typing import Any, Iterable

from spinedb_api import Asterisk, DatabaseMapping, SpineDBAPIError
from flextool.update_flextool.db_handle import open_database_mapping
from spinedb_api.exception import NothingToCommit

from flextool.input_data import ArrayValue, MapValue
from flextool.process_inputs.alternative_sheet import is_alternative_sheet_data, write_alternatives
from flextool.process_inputs.write_to_input_db import IncompleteImport, add_or_report
from flextool.process_inputs.read_self_describing_excel import (
    EMPTY_MARKER,
    ENTITY_DESCRIPTION,
    ENTITY_EXISTENCE,
    LADDER_ROW,
    NULL_MARKER,
    SCENARIO_DESCRIPTION,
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
    """The map of some rows, in their order.  The first index tells the type of the keys.  Where only some indexes of a
    float index are numbers, all keys are texts; with a number first the type stays ``float``, and a run refuses the map."""
    key_type = "float" if indexes and isinstance(indexes[0], float) else "str"
    if len(set(map(type, indexes))) > 1:
        indexes = [str(i) for i in indexes]
    return MapValue(index_name or "x", key_type, indexes, values)


def _array_value(rec: dict[str, Any], index_name: str, values: list) -> ArrayValue:
    """The array of the cells *values* of the record *rec*: of numbers when the first is one, else of texts."""
    if values and (values[0] is None or isinstance(values[0], float) and None in values):
        raise ValueError(f"The array {rec['entity_class']}.{rec['param_name']} of {_named(rec['entity_byname'])} in alternative "
                         f"{rec['alternative']!r} has a cell {NULL_MARKER}: an array cannot hold a null.")
    if values and not isinstance(values[0], float):
        return ArrayValue(index_name, "str", [str(v) for v in values])
    try:
        return ArrayValue(index_name, "float", [float(v) for v in values])
    except ValueError as exc:
        raise ValueError("Not all array's values are of the same type.") from exc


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
        combined["value"] = top_map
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
    coerced them to the declared leaf dtype (e.g. ``float``).
    """
    # Recursive grouping on the first axis, preserving insertion order.
    def _recurse(
        rows: list[tuple[tuple[tuple[str, str], ...], Any]],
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
                values.append(_recurse(child_rows))
            else:
                # Leaf level — single value per key.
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
        top_map = _build_nested_map(entries)
        if (key[0], key[2]) in load_params:
            top_map = _float_load_levels(top_map)
        rec = dict(templates[key])
        rec["value"] = top_map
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
                value = _array_value(rec, index_name, [])
            else:
                value = _map_value(index_name, [], [])
        elif is_array_dtype:
            value = _array_value(rec, index_name, values)
        else:
            value = _map_value(index_name, indexes, values)
        rec["value"] = value
        rec["index_value"] = None  # no longer individual
        collapsed.append(rec)

    collapsed.extend(nested_maps)
    return scalars, collapsed


# ---------------------------------------------------------------------------
# Core writing logic for one sheet
# ---------------------------------------------------------------------------


def _named(byname) -> str:
    """An entity's name for a message: its element names joined by ``/``."""
    return "/".join(map(str, byname)) if isinstance(byname, tuple) else str(byname)


def _add_entity(db: DatabaseMapping, class_name: str, byname: tuple[str, ...], problems: list[str],
                where: str) -> None:
    add_or_report(
        problems,
        lambda: db.add_entity(entity_class_name=class_name, entity_byname=byname),
        lambda: db.get_item("entity", entity_class_name=class_name, entity_byname=byname),
        f"{class_name} {_named(byname)} ({where})",
    )


def _add_alternative(db: DatabaseMapping, name: str, problems: list[str]) -> None:
    add_or_report(problems, lambda: db.add_alternative(name=name),
                  lambda: db.get_item("alternative", name=name), f"alternative {name!r}")


def _add_value(db: DatabaseMapping, rec: dict[str, Any], problems: list[str], sheet_name: str) -> None:
    """Add the parameter value of the record *rec*; one the database already has (``--no-purge``) is kept."""
    from flextool.input_writer.spine import stored_form  # here: it loads the engine, which purge_database does without

    keys = dict(entity_class_name=rec["entity_class"], entity_byname=rec["entity_byname"],
                parameter_definition_name=rec["param_name"], alternative_name=rec["alternative"])
    (value, type_), _ = stored_form(rec["value"], checked=False)
    what = (f"{rec['entity_class']}.{rec['param_name']} of {_named(rec['entity_byname'])} in alternative "
            f"{rec['alternative']!r}")
    add_or_report(
        problems,
        lambda: db.add_parameter_value(**keys, value=value, type=type_),
        lambda: rec["alternative"] is not None and db.get_item("parameter_value", **keys),
        f"{what} (sheet '{sheet_name}')",
        kept=f"The database already has {what}: kept, the workbook's value is not imported.",
    )


def _known_parameters(db: DatabaseMapping, records: list[dict[str, Any]],
                      unknown: dict[tuple[str, str], int]) -> list[dict[str, Any]]:
    """*records* without the values of a parameter the database does not define for their entity class (a
    misspelled column header): those are counted in *unknown* ``{(class, parameter): values}`` and reported once
    per column by :func:`_report_unknown_parameters`, not once per cell.  A class the database does not have is
    left to the entity's own error."""
    defined: dict[str, frozenset[str] | None] = {}
    kept = []
    for rec in records:
        name, cls = rec.get("param_name"), rec.get("entity_class")
        if not name or not cls or name in (ENTITY_EXISTENCE, ENTITY_DESCRIPTION):
            kept.append(rec)
            continue
        if cls not in defined:
            defined[cls] = (frozenset(d["name"] for d in db.find_parameter_definitions(entity_class_name=cls))
                            if db.get_item("entity_class", name=cls) else None)
        if defined[cls] is None or name in defined[cls]:
            kept.append(rec)
        else:
            unknown[(cls, name)] = unknown.get((cls, name), 0) + 1
    return kept


def _report_unknown_parameters(db: DatabaseMapping, unknown: dict[tuple[str, str], int], sheet_name: str,
                               problems: list[str]) -> None:
    """One problem per column of *sheet_name* whose header is not a parameter of its class, with the closest
    defined name: "sheet 'unit_c' column 'exisitng' is not a parameter of unit (did you mean 'existing'?); 29
    values not imported"."""
    from flextool.common_utils.did_you_mean import did_you_mean

    for (cls, name), count in unknown.items():
        names = [d["name"] for d in db.find_parameter_definitions(entity_class_name=cls)]
        problems.append(f"sheet '{sheet_name}' column '{name}' is not a parameter of {cls}{did_you_mean(name, names)}; "
                        f"{count} value{'' if count == 1 else 's'} not imported")


def _values_of_records(sheet: SheetData) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The records of *sheet* as ``(scalars, maps)`` with one record per value, its ``value`` complete.

    The reader emits ``price`` / ``quantity`` as separate per-row records; the registry tells us they belong to a
    canonical Map-valued parameter (e.g. ``commodity.price_ladder_cumulative``).  They are combined BEFORE the generic
    Map grouper so that the resulting Map goes through as a single record."""
    return _group_map_records(
        _combine_facet_records(sheet.records, sheet.metadata.ladder_parameter, sheet.sheet_name))


def sheet_values(sheet: SheetData) -> dict[tuple[str, tuple[str, ...], str, str], Any]:
    """The parameter values an import takes from *sheet*: ``{(class, entity_byname, parameter, alternative):
    value}``, the first where the sheet gives several (:func:`_write_sheet`)."""
    values: dict[tuple[str, tuple[str, ...], str, str], Any] = {}
    for records in _values_of_records(sheet):
        for rec in records:
            if rec["param_name"] and rec["param_name"] not in (ENTITY_EXISTENCE, ENTITY_DESCRIPTION):
                values.setdefault((rec["entity_class"], rec["entity_byname"], rec["param_name"], rec["alternative"]),
                                  rec["value"])
    return values


def _write_sheet(
    sheet: SheetData,
    db: DatabaseMapping,
    alternatives_added: set[str],
    entities_added: set[tuple[str, tuple[str, ...]]],
    entity_alts_added: set[tuple[str, tuple[str, ...], str]],
    param_values_added: set[tuple[str, tuple[str, ...], str, str]],
    problems: list[str],
) -> None:
    """Write a single SheetData into *db*.

    The caller-owned sets track what has already been added so that
    duplicates are silently skipped.  A write the database refuses is
    appended to *problems* (:func:`add_or_report`); an item the database
    already has is used as it is, and a value or an entity's activity it
    already has (an import with ``--no-purge``) is kept with a notice.

    ``param_values_added`` keys on
    ``(entity_class, entity_byname, param_name, alternative)`` — the unique
    identity of a Spine parameter_value.  A parameter that can be either
    constant or period-indexed (e.g. ``node.existing``) is split across a
    ``*_c`` constant sheet and a ``*_p`` periodic sheet by the exporter;
    older workbooks emitted the scalar value on BOTH.  The constant sheet is
    written first (pass-1 workbook order), so first-writer-wins keeps the
    correctly-typed float and silently drops the periodic-sheet duplicate
    instead of surfacing an alarming "already a parameter_value" warning.
    """
    # -- Link sheets (entity relationships only, no parameters) -------------
    if sheet.link_entities:
        for ec in sheet.metadata.entity_classes:
            for byname in sheet.link_entities:
                key = (ec.class_name, byname)
                if key not in entities_added:
                    entities_added.add(key)
                    _add_entity(db, ec.class_name, byname, problems, f"sheet '{sheet.sheet_name}'")
        if not sheet.records:
            return
        # A link sheet's records are its entity existence rows: written below like any sheet's.

    if not sheet.records:
        return

    # -- Alternatives -------------------------------------------------------
    for rec in sheet.records:
        alt = rec.get("alternative")
        if alt and alt not in alternatives_added:
            alternatives_added.add(alt)
            _add_alternative(db, alt, problems)

    # -- Entities -----------------------------------------------------------
    for rec in sheet.records:
        ec_name = rec.get("entity_class")
        byname = rec.get("entity_byname")
        if ec_name and byname:
            key = (ec_name, byname)
            if key not in entities_added:
                entities_added.add(key)
                _add_entity(db, ec_name, byname, problems, f"sheet '{sheet.sheet_name}'")

    scalars, maps = _values_of_records(sheet)
    unknown: dict[tuple[str, str], int] = {}
    scalars = _known_parameters(db, scalars, unknown)
    maps = _known_parameters(db, maps, unknown)
    _report_unknown_parameters(db, unknown, sheet.sheet_name, problems)

    # -- Entity existence (entity_alternative) ------------------------------
    for rec in scalars:
        if rec["param_name"] != ENTITY_EXISTENCE:
            continue
        ec_name = rec["entity_class"]
        byname = rec["entity_byname"]
        alt = rec["alternative"]
        active = bool(rec["value"])
        ea_key = (ec_name, byname, alt)
        if ea_key not in entity_alts_added:
            entity_alts_added.add(ea_key)
            add_or_report(
                problems,
                lambda: db.add_entity_alternative(entity_class_name=ec_name, entity_byname=byname,
                                                  alternative_name=alt, active=active),
                lambda: db.get_item("entity_alternative", entity_class_name=ec_name, entity_byname=byname,
                                    alternative_name=alt),
                f"activity of {ec_name} {_named(byname)} in alternative {alt!r} (sheet '{sheet.sheet_name}')",
                kept=f"The database already has the activity of {ec_name} {_named(byname)} in alternative "
                     f"{alt!r}: kept, the workbook's is not imported.",
            )

    # -- Entity descriptions ------------------------------------------------
    for rec in scalars:
        if rec["param_name"] != ENTITY_DESCRIPTION:
            continue
        add_or_report(  # also an entity the template already has
            problems,
            lambda: db.update_entity(entity_class_name=rec["entity_class"], entity_byname=rec["entity_byname"],
                                     description=rec["value"]),
            lambda: False,
            f"description of {rec['entity_class']} {_named(rec['entity_byname'])} (sheet '{sheet.sheet_name}')",
        )

    # -- Scalar parameter values --------------------------------------------
    for rec in scalars:
        if rec["param_name"] in (ENTITY_EXISTENCE, ENTITY_DESCRIPTION):
            continue
        if not rec["param_name"]:
            continue  # entity-only record — no param to write
        pv_key = (
            rec["entity_class"], rec["entity_byname"],
            rec["param_name"], rec["alternative"],
        )
        if pv_key in param_values_added:
            continue  # already written by a sibling sheet (constant wins)
        param_values_added.add(pv_key)
        _add_value(db, rec, problems, sheet.sheet_name)

    # -- Map parameter values -----------------------------------------------
    for rec in maps:
        pv_key = (
            rec["entity_class"], rec["entity_byname"],
            rec["param_name"], rec["alternative"],
        )
        if pv_key in param_values_added:
            continue  # already written by a sibling sheet
        param_values_added.add(pv_key)
        _add_value(db, rec, problems, sheet.sheet_name)


# ---------------------------------------------------------------------------
# Ensure 0-dimensional entities referenced by multi-dim sheets
# ---------------------------------------------------------------------------


def _ensure_dimension_entities(
    data_sheets_nd: list[SheetData],
    db: DatabaseMapping,
    entities_added: set[tuple[str, tuple[str, ...]]],
    problems: list[str],
) -> None:
    """Create any missing 0-dim entities referenced as dimensions in multi-dim sheets.

    Entity classes like ``reserve``, ``upDown``, ``model``, ``group``, ``commodity``
    may have entities that only appear as dimension elements in multi-dimensional
    relationship entities (e.g. ``reserve__upDown__unit__node``).  They never get
    their own sheet, so they would be missing after pass 1.

    This function scans all multi-dim SheetData records *and* link_entities and
    adds the missing 0-dim entities before pass 2 creates the relationships.
    """
    for sheet in data_sheets_nd:
        for ec in sheet.metadata.entity_classes:
            if len(ec.dimensions) <= 1:
                continue

            # From regular records
            for rec in sheet.records:
                if rec.get("entity_class") != ec.class_name:
                    continue
                byname = rec.get("entity_byname")
                if not byname or len(byname) != len(ec.dimensions):
                    continue
                for dim_name, elem_name in zip(ec.dimensions, byname):
                    if not elem_name:
                        continue
                    key = (dim_name, (elem_name,))
                    if key not in entities_added:
                        entities_added.add(key)
                        _add_entity(db, dim_name, (elem_name,), problems,
                                    f"a member of {ec.class_name} on sheet '{sheet.sheet_name}'")

            # From link_entities
            for byname in sheet.link_entities:
                if len(byname) != len(ec.dimensions):
                    continue
                for dim_name, elem_name in zip(ec.dimensions, byname):
                    if not elem_name:
                        continue
                    key = (dim_name, (elem_name,))
                    if key not in entities_added:
                        entities_added.add(key)
                        _add_entity(db, dim_name, (elem_name,), problems,
                                    f"a member of {ec.class_name} on sheet '{sheet.sheet_name}'")


# ---------------------------------------------------------------------------
# Scenario sheet handling
# ---------------------------------------------------------------------------


def _write_scenarios(
    sheet: SheetData,
    db: DatabaseMapping,
    alternatives_added: set[str],
    problems: list[str],
) -> None:
    """Handle a scenario sheet.

    Scenario sheets have records where entity_class == 'scenario'.
    Record structure (from parse_scenario_sheet):
      entity_class: 'scenario'
      entity_byname: ('scenario_name',)
      param_name: row label (e.g. 'base_alternative', 'alternative_1')
      alternative: the alternative name
      value: rank (int)
    """
    if not sheet.records:
        return

    # Group records by scenario name → list of (alternative_name, rank); the description row's texts
    scenario_alts: dict[str, list[tuple[str, int]]] = defaultdict(list)
    descriptions: dict[str, str] = {}

    for rec in sheet.records:
        scenario_name = rec.get("entity_byname")
        if scenario_name and isinstance(scenario_name, tuple):
            scenario_name = scenario_name[0]

        if not scenario_name:
            continue

        if rec.get("param_name") == SCENARIO_DESCRIPTION:
            if rec["value"]:
                descriptions[scenario_name] = rec["value"]
            scenario_alts.setdefault(scenario_name, [])
            continue

        # The 'alternative' field holds the actual alternative name
        alt_name = rec.get("alternative")
        value = rec.get("value")

        if not alt_name or alt_name == ENTITY_EXISTENCE:
            continue

        if isinstance(value, (int, float)):
            rank = int(value)
        else:
            rank = 0

        scenario_alts[scenario_name].append((alt_name, rank))

    # Write scenarios and their alternatives
    for scenario_name, alt_ranks in scenario_alts.items():
        description = descriptions.get(scenario_name)

        def add_scenario(name=scenario_name, description=description):
            if db.get_scenario_item(name=name):  # (an import without purging into a database that has it)
                if description:
                    db.update_scenario(name=name, description=description)
            else:
                db.add_scenario(name=name, description=description)

        add_or_report(problems, add_scenario, lambda: False, f"scenario {scenario_name!r}")

        # Sort by rank before adding
        alt_ranks.sort(key=lambda x: x[1])
        # Ranks from 1, as the Spine DB editor and the other importers number them.
        for rank, (alt_name, _original_rank) in enumerate(alt_ranks, start=1):
            # Ensure the alternative exists
            if alt_name not in alternatives_added:
                alternatives_added.add(alt_name)
                _add_alternative(db, alt_name, problems)
            add_or_report(
                problems,
                lambda: db.add_scenario_alternative(scenario_name=scenario_name, alternative_name=alt_name,
                                                    rank=rank),
                lambda: db.get_item("scenario_alternative", scenario_name=scenario_name, alternative_name=alt_name),
                f"alternative {alt_name!r} at rank {rank} of scenario {scenario_name!r}",
            )


def _is_scenario_sheet(sheet: SheetData) -> bool:
    """Whether *sheet* is the scenario sheet: the reader gives it the one entity class ``scenario``
    (:func:`~flextool.process_inputs.read_self_describing_excel.parse_scenario_sheet`)."""
    return [ec.class_name for ec in sheet.metadata.entity_classes] == ["scenario"]


# ---------------------------------------------------------------------------
# Purge helper
# ---------------------------------------------------------------------------


def purge_database(db: DatabaseMapping, keep_entities: bool = False,
                   message: str = "Purged database before import") -> None:
    """Remove the data from the database before an import (the workbook and the FlexTool 2 importers): the
    parameter values, alternatives and scenarios, and the entities unless *keep_entities* (a fresh template's
    structural entities such as ``upDown``); the entity classes and parameter definitions stay.  One commit with
    *message* (none when there was nothing to remove)."""
    try:
        db.remove_parameter_value(id=Asterisk)
        if not keep_entities:
            db.remove_entity(id=Asterisk)
        db.remove_alternative(id=Asterisk)
        db.remove_scenario(id=Asterisk)
        db.commit_session(message)
    except NothingToCommit:
        pass
    except SpineDBAPIError as exc:
        raise RuntimeError(f"Failed to purge database: {exc}") from exc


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


def settle_workbook_extensions(db_url: str, sheet_data_list: list[SheetData], listed: Iterable[str] | None,
                               *, new_target: bool = False) -> frozenset[str]:
    """Give the database *db_url* the extensions that the workbook lists (*listed*: the workbook's installed list,
    ``None`` for a workbook from before the list) or whose classes, parameters or value-list entries (a choice its
    sheets give) its sheets hold.

    - A database at this FlexTool's data version gets those it lacks (installed; a database below data version 88
      has every extension).
    - With *new_target* (the import plan built the database for this import, :mod:`workbook_import`) and a list in
      the workbook, a database at data version 88 or later leaves out the other extensions: a workbook of an
      earlier data version than this FlexTool's is imported into the v25 template migrated up to its version, which
      has every extension, and gets its own extensions here.

    Prints one line per extension the database gets because of the workbook; returns the extensions installed or
    kept so."""
    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool.data_version import db_data_version
    from flextool.update_flextool.extensions import (
        FIRST_VERSION, install_into, items_by_extension, read_installed, remove_from_new, shipped_tags,
        with_dependencies,
    )

    classes: set[str] = set()
    definitions: set[tuple[str, str]] = set()
    choices: set[tuple[str, str, str]] = set()
    for sheet in sheet_data_list:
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
    needed = items_by_extension(classes, definitions, choices)
    known = set(shipped_tags().dependencies)
    listed = None if listed is None else set(listed) & known
    if not needed and not listed and not (new_target and listed is not None):
        return frozenset()
    with open_database_mapping(db_url, create=False) as db:
        version = db_data_version(db, db_url)
        if version < FIRST_VERSION:
            return frozenset()
        have = read_installed(db)
        wanted = set(needed) | (listed or set())
        added = install_into(db, wanted - have) if version == FLEXTOOL_DB_VERSION and wanted - have else frozenset()
        kept = removed = frozenset()
        if new_target and listed is not None:
            removed = remove_from_new(db, have - with_dependencies(wanted))
            kept = (have - removed) - with_dependencies(listed)
        if added or removed:
            db.commit_session("The extensions of the workbook: " + (", ".join(sorted(read_installed(db))) or "none"))
    titles = shipped_tags().titles
    for name in sorted(added | kept):
        if name in needed:
            why = "the workbook has data of " + ", ".join(needed[name])
        elif listed and name in listed:
            why = "the workbook lists it"
        else:
            why = "an extension the workbook uses needs it"
        print(f"Installed the extension {titles.get(name, name)} ({name}): {why}.")
    return added | kept


def restore_behaviour_markers(db_url: str, markers: list[tuple[str, str]]) -> None:
    """Write behaviour-change markers read from a workbook back into the
    database metadata (see :func:`read_behaviour_markers`).

    Markers are matched by name, so a name stays unique: a marker the
    database already has (e.g. written by the import's own upgrade) is
    updated with :func:`merge_behaviour_marker_values`, and any duplicates
    of that name are removed."""
    if not markers:
        return
    with open_database_mapping(db_url, create=False) as db:
        changed = False
        for name, value in markers:
            same = [md for md in db.get_items("metadata") if md["name"] == name]
            if not same:
                db.add_item("metadata", name=name, value=value)
                changed = True
                continue
            merged = same[0]["value"]
            for md in same[1:]:
                merged = merge_behaviour_marker_values(merged, md["value"])
            merged = merge_behaviour_marker_values(merged, value)
            if merged != same[0]["value"]:
                db.update_item("metadata", id=same[0]["id"], value=merged)
                changed = True
            if len(same) > 1:
                db.remove_items("metadata", *[md["id"] for md in same[1:]])
                changed = True
        if changed:
            db.commit_session("Restored behaviour-change markers from the workbook")


def write_sheet_data_to_db(
    sheet_data_list: list[SheetData],
    db_url: str,
    purge_first: bool = True,
    keep_entities: bool = False,
) -> None:
    """Write parsed SheetData objects into a SpineDB.

    Everything the database accepts is written and committed.  Then, when the database refused any of it (a
    parameter the schema does not have, an entity of an unknown class, a row without an alternative, ...),
    :class:`~flextool.process_inputs.write_to_input_db.IncompleteImport` is raised listing each refused item.

    Uses a two-pass strategy so that 1-dimensional entities are created
    before multi-dimensional (relationship) entities that reference them.

    Args:
        sheet_data_list: Output of :func:`read_self_describing_excel`.
        db_url: SQLAlchemy-style database URL, e.g.
            ``sqlite:///path/to/db.sqlite``.
        purge_first: If True, remove existing data from the database
            before writing (keeps entity classes and parameter definitions).
        keep_entities: If True (and purge_first is True), keep existing
            entities during purge.  Useful when importing into a fresh
            template DB that has structural entities (like upDown).
    """
    with open_database_mapping(db_url, create=False, upgrade=True) as db:
        if purge_first:
            purge_database(db, keep_entities=keep_entities)

        # Tracking sets to avoid duplicate add calls
        alternatives_added: set[str] = set()
        entities_added: set[tuple[str, tuple[str, ...]]] = set()
        entity_alts_added: set[tuple[str, tuple[str, ...], str]] = set()
        param_values_added: set[tuple[str, tuple[str, ...], str, str]] = set()
        problems: list[str] = []

        # Separate the alternative and scenario sheets from data sheets
        scenario_sheets: list[SheetData] = []
        data_sheets_1d: list[SheetData] = []
        data_sheets_nd: list[SheetData] = []

        # Pass 0: the alternatives, in the workbook's order, with their descriptions
        for sheet in sheet_data_list:
            if is_alternative_sheet_data(sheet):
                write_alternatives(sheet, db, alternatives_added, problems)

        for sheet in sheet_data_list:
            if is_alternative_sheet_data(sheet):
                continue
            if _is_scenario_sheet(sheet):
                scenario_sheets.append(sheet)
            elif _is_multidimensional(sheet):
                data_sheets_nd.append(sheet)
            else:
                data_sheets_1d.append(sheet)

        # Pass 1: 1-dimensional entity classes
        for sheet in data_sheets_1d:
            logger.info(
                "Pass 1 — writing sheet '%s' (%d records, %d links)",
                sheet.sheet_name, len(sheet.records), len(sheet.link_entities),
            )
            _write_sheet(
                sheet, db, alternatives_added, entities_added,
                entity_alts_added, param_values_added, problems,
            )

        # Pass 1.5: ensure 0-dim entities referenced by multi-dim sheets
        _ensure_dimension_entities(data_sheets_nd, db, entities_added, problems)

        # Pass 2: multi-dimensional entity classes
        for sheet in data_sheets_nd:
            logger.info(
                "Pass 2 — writing sheet '%s' (%d records, %d links)",
                sheet.sheet_name, len(sheet.records), len(sheet.link_entities),
            )
            _write_sheet(
                sheet, db, alternatives_added, entities_added,
                entity_alts_added, param_values_added, problems,
            )

        # Pass 3: scenario sheets
        for sheet in scenario_sheets:
            logger.info(
                "Writing scenario sheet '%s' (%d records)",
                sheet.sheet_name, len(sheet.records),
            )
            _write_scenarios(sheet, db, alternatives_added, problems)

        # Commit everything
        try:
            db.commit_session("Imported data from self-describing Excel")
            logger.info("Successfully committed all imported data")
        except NothingToCommit:
            logger.info("No new data to commit")
        except SpineDBAPIError as exc:
            raise RuntimeError(f"Failed to commit imported data: {exc}") from exc
    if problems:
        raise IncompleteImport.listing(problems)
