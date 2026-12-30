"""In-memory implementation of the :class:`InputSource` Protocol.

Used by unit tests for processing-layer Param helpers.  The caller
supplies hand-crafted entity / parameter frames already in the
post-resolution shape — no SpineDB, no scenario filtering, no default
fill is applied by the reader (:meth:`InMemoryReader.parameter_default` gives the shipped one; the caller is responsible for shaping
the data exactly as a real source would have produced it).

Every Direct / Projection / Derived helper takes an :class:`InputSource`,
so test coverage does not require standing up sqlite or generating
fixtures.
"""
from __future__ import annotations

from typing import Any, Mapping

import polars as pl

from flextool.input_data import MapValue
from flextool.update_flextool.extensions import shipped_definition_default


class InMemoryReader:
    """Trivial dict-backed :class:`InputSource`.

    Parameters
    ----------
    entities : Mapping[str, pl.DataFrame]
        ``{entity_class_name: frame}``.  Frame schema follows
        :meth:`InputSource.entities`: one ``[name]`` column for 0-dim
        classes; one column per dim (named after the dim class) for
        n-relationship classes.
    parameters : Mapping[tuple[str, str], pl.DataFrame]
        ``{(entity_class, parameter_name): frame}``.  Frame schema
        follows :meth:`InputSource.parameter`.
    startup_arcs : pl.DataFrame | None
        Optional ``(unit, node, method)`` frame returned by :meth:`startup_arcs`.  Without it the arcs come
        from the ``("unit__inputNode", "startup_input_method")`` frame, if given.  No arc is hidden: the
        caller leaves the ``startup_only`` arcs out of the entity and parameter frames, as the database
        readers would.

    Lookups raise :class:`KeyError` on unknown classes / parameters.
    """

    def __init__(
        self,
        entities: Mapping[str, pl.DataFrame],
        parameters: Mapping[tuple[str, str], pl.DataFrame],
        startup_arcs: pl.DataFrame | None = None,
    ):
        # Defensive copy: the caller may mutate their inputs after
        # constructing us.  Polars frames are cheap to wrap.
        self._entities: dict[str, pl.DataFrame] = dict(entities)
        self._parameters: dict[tuple[str, str], pl.DataFrame] = dict(parameters)
        self._startup_arcs = startup_arcs

    # ------------------------------------------------------------------
    # InputSource Protocol

    def entities(self, entity_class: str) -> pl.DataFrame:
        try:
            return self._entities[entity_class]
        except KeyError:
            raise KeyError(
                f"InMemoryReader: unknown entity_class {entity_class!r}"
            ) from None

    def parameter(self, entity_class: str, parameter_name: str) -> pl.DataFrame:
        key = (entity_class, parameter_name)
        try:
            return self._parameters[key]
        except KeyError:
            raise KeyError(
                f"InMemoryReader: unknown parameter "
                f"({entity_class!r}, {parameter_name!r})"
            ) from None

    def parameter_in_map_order(self, entity_class: str, parameter_name: str) -> pl.DataFrame:
        """Mirror of :meth:`SpineDbReader.parameter_in_map_order`: the frame as given (the caller's row order is
        the values' own order)."""
        return self.parameter(entity_class, parameter_name)

    def parameter_default(self, entity_class: str, parameter_name: str) -> Any:
        """FlexTool's shipped default: the only one a database that runs can have (``_database_checks.check_defaults``)."""
        return shipped_definition_default(entity_class, parameter_name)

    def startup_arcs(self) -> pl.DataFrame:
        """``(unit, node, method)`` (Utf8) of the arcs with ``startup_input_method`` ``startup_and_input`` or
        ``startup_only``: the frame given to the constructor, else the rows of the
        ``("unit__inputNode", "startup_input_method")`` frame with one of those values."""
        schema = {"unit": pl.Utf8, "node": pl.Utf8, "method": pl.Utf8}
        if self._startup_arcs is not None:
            return self._startup_arcs.select(*(pl.col(c).cast(pl.Utf8) for c in schema))
        frame = self._parameters.get(("unit__inputNode", "startup_input_method"))
        if frame is None or frame.height == 0:
            return pl.DataFrame(schema=schema)
        return (frame.filter(pl.col("value").is_in(["startup_and_input", "startup_only"]))
                .select(pl.col("unit").cast(pl.Utf8), pl.col("node").cast(pl.Utf8),
                        pl.col("value").cast(pl.Utf8).alias("method"))
                .sort("unit", "node"))

    def parameter_explicit(self, entity_class: str,
                            parameter_name: str) -> pl.DataFrame:
        """Mirror of :meth:`SpineDbReader.parameter_explicit`.

        InMemoryReader holds frames the caller passed in directly — the
        Protocol treats those frames as already containing only
        explicit values (no default broadcast).  So this is identical
        to :meth:`parameter` for the in-memory case.
        """
        return self.parameter(entity_class, parameter_name)

    def parameter_shape_info(self, entity_class: str,
                              parameter_name: str) -> "list[str | None]":
        """Raw per-level ``index_name`` labels for the
        parameter.

        InMemoryReader callers author frames already in the post-
        resolution shape (column names like ``period`` / ``t`` / etc.)
        — no DB-level metadata is held.  We infer the labels from the
        frame's column names: any column named ``period`` →
        ``"period"``; any column named ``t`` / ``time`` → ``"time"``;
        anything else is propagated as-is so the resolver can flag it.

        The frame's entity-dim columns are excluded by walking the
        registered entities frame for the same class.
        """
        df = self.parameter(entity_class, parameter_name)
        try:
            ent_df = self.entities(entity_class)
            ent_cols = set(ent_df.columns)
        except KeyError:
            ent_cols = {"name"}
        out: list[str | None] = []
        for c in df.columns:
            if c in ent_cols or c == "value":
                continue
            if c == "period":
                out.append("period")
            elif c in ("t", "time"):
                out.append("time")
            else:
                # Unknown column → caller raises; pass through raw.
                out.append(c)
        return out

    def parameter_index_label_paths(self, entity_class: str,
                                    parameter_name: str) -> "set[tuple[str | None, ...]]":
        """Mirror of :meth:`SpineDbReader.parameter_index_label_paths`: the
        frame's index columns (non-entity, non-value) as one label path."""
        if self.parameter(entity_class, parameter_name).height == 0:
            return set()
        return {tuple(self.parameter_shape_info(entity_class, parameter_name))}

    def _entity_columns(self, entity_class: str) -> list[str]:
        try:
            cols = list(self.entities(entity_class).columns)
        except KeyError:
            cols = []
        return cols or ["name"]

    def parameter_entity_label_paths(self, entity_class: str, parameter_name: str,
                                     ) -> "dict[tuple[str, ...], tuple[str | None, ...]]":
        """Mirror of :meth:`SpineDbReader.parameter_entity_label_paths`: per entity, the names of the index
        columns its rows populate (non-null), in column order; the deepest row's when they differ."""
        df = self.parameter(entity_class, parameter_name)
        ent_cols = [c for c in self._entity_columns(entity_class) if c in df.columns]
        idx_cols = [c for c in df.columns if c not in ent_cols and c != "value"]
        out: dict[tuple[str, ...], tuple[str | None, ...]] = {}
        for row in df.select(ent_cols + idx_cols).iter_rows(named=True):
            ent = tuple(str(row[c]) for c in ent_cols)
            path = tuple(c for c in idx_cols if row[c] is not None)
            if len(path) >= len(out.get(ent, ())):
                out[ent] = path
        return out

    def explicit_values(self, entity_class: str, parameter_name: str) -> "dict[tuple[str, ...], Any]":
        """Mirror of :meth:`SpineDbReader.explicit_values`: the value of each entity made of its rows, a map with a level
        per index column that is set in them (the column's name is the index name, ``time`` for ``t``)."""
        df = self.parameter(entity_class, parameter_name)
        ent_cols = [c for c in self._entity_columns(entity_class) if c in df.columns]
        idx_cols = [c for c in df.columns if c not in ent_cols and c != "value"]

        def value(rows: "list[dict]", levels: "list[str]") -> Any:
            if not levels:
                return rows[0]["value"]
            branches: "dict[str, list[dict]]" = {}
            for row in rows:
                branches.setdefault(str(row[levels[0]]), []).append(row)
            return MapValue("time" if levels[0] == "t" else levels[0], "str", list(branches),
                            [value(below, levels[1:]) for below in branches.values()])

        rows_of: "dict[tuple[str, ...], list[dict]]" = {}
        for row in df.iter_rows(named=True):
            rows_of.setdefault(tuple(str(row[c]) for c in ent_cols), []).append(row)
        return {ent: value(rows, [c for c in idx_cols if any(row[c] is not None for row in rows)])
                for ent, rows in rows_of.items()}

    def without_entities(self, entity_class: str, parameter_name: str,
                         entities) -> "InMemoryReader":
        """Mirror of :meth:`SpineDbReader.without_entities`: a copy whose ``(entity_class, parameter_name)``
        frame lacks the rows of ``entities`` (class-dim value tuples).  Index columns that only those rows
        populated are dropped, as a database without those values would not have them."""
        df = self.parameter(entity_class, parameter_name)
        if not entities:
            return self
        ent_cols = [c for c in self._entity_columns(entity_class) if c in df.columns]
        drop = pl.DataFrame([list(e) for e in sorted(entities)], schema=ent_cols, orient="row")
        kept = (df.with_row_index("__row")
                .join(df.select(pl.col(c).cast(pl.Utf8) for c in ent_cols).with_row_index("__row")
                      .join(drop, on=ent_cols, how="semi").select("__row"), on="__row", how="anti")
                .drop("__row"))
        empty = [c for c in kept.columns
                 if c not in ent_cols and c != "value" and kept.get_column(c).null_count() == kept.height]
        params = dict(self._parameters)
        params[(entity_class, parameter_name)] = kept.drop(empty)
        return InMemoryReader(self._entities, params, startup_arcs=self._startup_arcs)

    def outer_keys(self, entity_class: str, parameter_name: str, entities):
        """Mirror of :meth:`SpineDbReader.outer_keys`: the values of each entity's first index column."""
        df = self.parameter(entity_class, parameter_name)
        ent_cols = [c for c in self._entity_columns(entity_class) if c in df.columns]
        paths = self.parameter_entity_label_paths(entity_class, parameter_name)
        keys: "dict[tuple[str, ...], list[str]]" = {tuple(e): [] for e in entities}
        for row in df.iter_rows(named=True):
            ent = tuple(str(row[c]) for c in ent_cols)
            if ent in keys and row[paths[ent][0]] is not None:
                keys[ent].append(str(row[paths[ent][0]]))
        return (([ent], ks) for ent, ks in keys.items())

    def with_index_names(self, entity_class: str, parameter_name: str,
                         names: "dict[tuple[str, ...], tuple[str, ...]]") -> "InMemoryReader":
        """Mirror of :meth:`SpineDbReader.with_index_names`: a copy whose ``(entity_class, parameter_name)`` frame has the
        index values of the entities of *names* in the columns ``period`` / ``t`` of their levels' names."""
        df = self.parameter(entity_class, parameter_name)
        ent_cols = [c for c in self._entity_columns(entity_class) if c in df.columns]
        idx_cols = [c for c in df.columns if c not in ent_cols and c != "value"]
        paths = self.parameter_entity_label_paths(entity_class, parameter_name)
        column = {"period": "period", "time": "t", "t": "t"}
        keys: "dict[str, list]" = {"period": [], "t": []}
        for row in df.select(ent_cols + idx_cols).iter_rows(named=True):
            ent = tuple(str(row[c]) for c in ent_cols)
            level_of = {column.get(n, n): row[c] for n, c in zip(names.get(ent, paths[ent]), paths[ent])}
            for axis, cells in keys.items():
                cells.append(None if level_of.get(axis) is None else str(level_of[axis]))
        used = [pl.Series(axis, cells, dtype=pl.Utf8) for axis, cells in keys.items() if any(c is not None for c in cells)]
        params = dict(self._parameters)
        params[(entity_class, parameter_name)] = df.select(ent_cols).with_columns(used).with_columns(df.get_column("value"))
        return InMemoryReader(self._entities, params, startup_arcs=self._startup_arcs)

    def parameter_shape_variants(self, entity_class: str,
                                  parameter_name: str,
                                  ) -> "set[tuple[str, ...]]":
        """Spec fix_map_reading.md §3.2 — distinct per-row classified axis
        paths for a PERIOD_TIME_PARAMS parameter, inferred from the
        frame's null patterns.

        InMemoryReader callers author frames already in post-resolution
        shape (columns ``period`` / ``t`` / ``time``).  Each row's variant
        is the tuple of canonical axes whose column is non-null, in
        canonical order (period before time).  Returns an empty set for
        non-PERIOD_TIME keys so the resolver falls back to its combined
        allow-list check.
        """
        from flextool.engine.input._param_shapes import PERIOD_TIME_PARAMS
        if (entity_class, parameter_name) not in PERIOD_TIME_PARAMS:
            return set()
        df = self.parameter(entity_class, parameter_name)
        has_period = "period" in df.columns
        tcol = "t" if "t" in df.columns else (
            "time" if "time" in df.columns else None
        )
        if not has_period and tcol is None:
            # Scalar-only frame (or no period/time columns).
            return {()} if df.height > 0 else set()
        sel_cols = ([c for c in ("period",) if has_period]
                    + ([tcol] if tcol is not None else []))
        variants: set[tuple[str, ...]] = set()
        for row in df.select(sel_cols).iter_rows(named=True):
            path: list[str] = []
            if has_period and row.get("period") is not None:
                path.append("period")
            if tcol is not None and row.get(tcol) is not None:
                path.append("time")
            variants.add(tuple(path))
        return variants

    # ------------------------------------------------------------------
    # Diagnostics

    def __repr__(self) -> str:
        return (
            f"InMemoryReader(classes={len(self._entities)}, "
            f"params={len(self._parameters)}, "
            f"defaults={len(self._defaults)})"
        )

