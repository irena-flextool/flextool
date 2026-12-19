"""The output-level unit summaries (per result key, per variant, per written table), the metadata rows and the
datapackage resource of a table.

Part of :mod:`flextool.process_outputs._output_meta` (see the package docstring).
"""
from __future__ import annotations

from flextool.process_outputs._output_meta._transforms import (
    ColumnMeta,
    OUTPUT_TRANSFORM,
    Semantics,
)
from flextool.process_outputs._output_meta._units import (
    FooterUnits,
    UNITLESS,
    UNIT_CONTEXT_FILE,
    display_unit,
    resolve_columns,
    summarise_units,
)


def result_key_summary(result_key: str) -> "tuple[str, str, str] | None":
    """Output-level ``(unit, semantics, tooltip)`` for a result key.

    For a uniform output this is its transform's fields; for a mixed-unit
    table the unit lists the distinct measure units and semantics is
    ``"mixed"``.  Returns ``None`` for an undeclared output or a pure
    membership/index set (nothing to annotate).  Intended for UI hovers
    (e.g. the result viewer's plot-tree tooltip), where ``result_key`` is the
    plot variant's key.
    """
    spec = OUTPUT_TRANSFORM.get(result_key)
    if spec is None:
        return None
    if isinstance(spec, dict):
        measures = [t for t in spec.values() if t.semantics is not Semantics.DIMENSION]
        sems = sorted({t.semantics.value for t in measures})
        if not sems:
            return None
        # A unitless column counts as ``per unit``, as on the workbook's ``Units`` sheet; a table of only
        # unitless columns gets the ``ratio`` sentinel of a uniform unitless output.
        units = (summarise_units([t.unit or UNITLESS for t in measures])
                 if any(t.unit for t in measures) else "")
        return (units or "ratio",
                "mixed" if len(sems) > 1 else sems[0],
                "Mixed-unit table — units vary by column.")
    if spec.semantics is Semantics.DIMENSION:
        return None
    return (spec.unit or "ratio", spec.semantics.value, spec.tooltip)


def result_variant_summary(
    result_key: str, variant_letter: str
) -> "tuple[str, str, str] | None":
    """Variant-adjusted ``(unit, semantics, tooltip)`` for a plot variant.

    The ``a`` (sum-over-periods → total) and ``w`` (weekly chunk
    aggregation) plot variants are *on-the-fly* aggregations layered on the
    same base ``result_key`` as the ``p``/``h`` variants — they have no
    output of their own in :data:`OUTPUT_TRANSFORM`.  So their unit and
    semantics differ from the base summary and must be derived here:

    * ``'a'`` — the variant totals the base over the whole horizon.  An
      annual-rate base unit (suffix ``/a``, e.g. ``M CUR/a``, ``MWh/a``)
      becomes the absolute total (``M CUR``, ``MWh``); a base unit without
      ``/a`` (e.g. a discounted ``M CUR``) is already absolute and stays as
      is.  Semantics become ``"total"`` (a horizon total, *not* annual).
    * ``'w'`` — weekly chunk aggregation keeps the base/``h`` unit unchanged;
      semantics become ``"weekly"``.
    * any other letter (``'p'``, ``'h'``, …) — the base summary unchanged.

    Returns ``None`` when the base output is undeclared or a pure
    membership/index set (i.e. when :func:`result_key_summary` returns
    ``None``), so callers can skip it exactly as they do for the base.
    Pure and GUI-free; the single source for variant-aware UI hovers and
    plot value-axis units.
    """
    base = result_key_summary(result_key)
    if base is None:
        return None
    unit, semantics, desc = base
    if variant_letter == 'a':
        if unit and unit.endswith('/a'):
            unit = unit[:-2]
        return (unit, "total", desc)
    if variant_letter == 'w':
        return (unit, "weekly", desc)
    return base


def written_variant_summary(parquet_dir, result_key: str, variant_letter: str) -> "tuple[str, str, str] | None":
    """:func:`result_variant_summary` with the units the run wrote into the footer of *result_key*'s parquet in
    the scenario folder *parquet_dir* (columns and row units joined, :func:`summarise_units`), when the folder has
    a :data:`UNIT_CONTEXT_FILE` (some node is not MWh); ``None`` otherwise, so the caller shows the static
    summary.  For the ``a`` variant each unit drops its ``/a``.  The GUI hover of a result whose units follow
    the nodes."""
    import os

    base = result_variant_summary(result_key, variant_letter)
    if base is None or not os.path.exists(os.path.join(str(parquet_dir), UNIT_CONTEXT_FILE)):
        return None
    written = FooterUnits(parquet_dir).table(result_key)
    if written is None:
        return None
    columns, rows = written
    units = [u for u in columns.values() if u]
    if rows:
        units.extend(u for per_row in rows.values() for u in per_row.values() if u)
    if variant_letter == 'a':
        units = [u[:-2] if u.endswith('/a') else u for u in units]
    text = summarise_units(units)
    return (text, base[1], base[2]) if text else None


def output_metadata_rows(output_key: str, columns, *, ctx=None, rows=None) -> list[dict[str, str]]:
    """Flat ``[{output, column, unit, semantics, tooltip, formula}, …]`` rows
    for the *measure* columns of one output (dimension columns dropped).

    Single source for the tabular renderers that list metadata in a side
    table (the Excel ``_output_metadata`` sheet).  Returns ``[]`` for an
    undeclared output or a pure membership/index set.  *ctx* and *rows* as in :func:`resolve_columns`.
    """
    resolved = resolve_columns(output_key, columns, ctx=ctx, rows=rows)
    meta = None if resolved is None else {m.name: m for m in resolved}
    if not meta:
        return []
    rows: list[dict[str, str]] = []
    for col in columns:
        cm = meta.get(str(col))
        if cm is None or cm.semantics is Semantics.DIMENSION:
            continue
        rows.append({
            "output": output_key,
            "column": cm.name,
            "unit": display_unit(cm),
            "semantics": cm.semantics.value,
            "tooltip": cm.tooltip,
            "long": cm.long,
            "formula": cm.formula,
        })
    return rows


def _joined_label(texts: list[str]) -> str:
    """The field name a Frictionless reader derives from the header-row cells *texts* of one column: the
    cells joined with ``|``, where a cell equal to the one above it is skipped (Frictionless's reading of a
    merged header cell, so ``solve, "", "", ""`` gives ``solve|``)."""
    parts = texts[:1]
    for text in texts[1:]:
        if text != parts[-1]:
            parts.append(text)
    return "|".join(parts)


def datapackage_resource(
    output_key: str, path: str, index_names, measure_columns, *, header=None, ctx=None, rows=None,
) -> dict:
    """A Frictionless ``tabular-data-resource`` describing one written CSV.

    ``index_names`` are the (reset-to-column) dimension levels and
    ``measure_columns`` the value columns — together the CSV's header.  Each
    field carries its ``type`` and, for measures, the derived ``unit`` /
    semantics / description / formula (under ``flextool:`` keys so the
    descriptor stays valid Frictionless).  Always returns a resource (an
    undeclared output simply yields string/dimension fields), so the sidecar
    documents the full ``output_csv/`` tree, declared or not.

    ``header`` is the list of column labels as written to the CSV (index
    columns first, a tuple per column when the file has several header rows).
    When given, the field names are the written header: the labels of a
    column joined with ``|`` the way Frictionless joins them (see :func:`_joined_label`; with ``flextool:header`` = the label list) and a
    ``dialect`` with ``headerRows`` / ``headerJoin`` for a multi-row header,
    so a Frictionless reader derives the same field names from the file.  Header rows that are blank in
    every column (a wide table with no value columns) are ``commentRows`` and left out of the names.  *ctx* and
    *rows* as in :func:`resolve_columns` (a row-keyed table's field unit joins the units of its rows).
    """
    resolved = resolve_columns(output_key, measure_columns, ctx=ctx, rows=rows) or []
    meta = {i: m for i, m in enumerate(resolved)}
    n_index = len(list(index_names))
    fields: list[dict] = []
    seen: set[str] = set()

    def _dimension_field(name: str) -> dict:
        return {"name": name, "type": "string", "flextool:semantics": "dimension"}

    def _measure_field(name: str, cm: ColumnMeta) -> dict:
        spec: dict = {
            "name": name,
            "type": "number",
            "flextool:semantics": cm.semantics.value,
        }
        if cm.unit:
            spec["unit"] = cm.unit
        # Frictionless `description` carries the longer form when present.
        if cm.long or cm.tooltip:
            spec["description"] = cm.long or cm.tooltip
        if cm.formula:
            spec["flextool:formula"] = cm.formula
        if cm.docs:
            spec["flextool:docs"] = cm.docs
        return spec

    header_rows: list[int] = [1]
    blank_rows: list[int] = []
    if header is not None:
        labels = [c if isinstance(c, tuple) else (c,) for c in header]
        n_header_rows = max((len(t) for t in labels), default=1)
        all_texts = [["" if v is None else str(v) for v in label] + [""] * (n_header_rows - len(label))
                     for label in labels]
        # A header row that is blank in every column (a wide table written without value columns) is not
        # a header row to a reader: Frictionless would skip it as a blank row and take the next data row
        # as the header.  It is described as a comment row, and the field names leave it out.
        kept = [i for i in range(n_header_rows) if i == 0 or any(t[i] for t in all_texts)]
        header_rows = [i + 1 for i in kept]
        blank_rows = [i + 1 for i in range(n_header_rows) if i not in kept]
        for pos, full in enumerate(all_texts):
            texts = [full[i] for i in kept]
            name = _joined_label(texts)
            cm = meta.get(pos - n_index) if pos >= n_index else None
            if cm is None or cm.semantics is Semantics.DIMENSION:
                spec = _dimension_field(name)
            else:
                spec = _measure_field(name, cm)
            if len(header_rows) > 1:
                spec["flextool:header"] = texts
            fields.append(spec)
    else:
        for name in index_names:
            if name is None:
                continue
            key = str(name)
            if key in seen:
                continue
            seen.add(key)
            fields.append(_dimension_field(key))

        for i, col in enumerate(measure_columns):
            name = str(col)
            if name in seen:
                continue
            seen.add(name)
            cm = meta.get(i)
            if cm is None or cm.semantics is Semantics.DIMENSION:
                fields.append(_dimension_field(name))
                continue
            fields.append(_measure_field(name, cm))

    resource = {
        "name": output_key.replace("_", "-").strip("-").lower() or "resource",
        "path": path,
        "profile": "tabular-data-resource",
        "schema": {"fields": fields},
    }
    if len(header_rows) > 1:
        resource["dialect"] = {"headerRows": header_rows, "headerJoin": "|"}
    if blank_rows:
        resource.setdefault("dialect", {})["commentRows"] = blank_rows
    return resource
