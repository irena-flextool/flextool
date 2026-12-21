""":class:`SpineDBBackend` — EAV → in-memory polars materialiser.

The Backend opens a :class:`spinedb_api.DatabaseMapping`, applies a
scenario filter, reads the parameter values once into a ``(class,
parameter)`` index, and exposes per-spec materialiser methods that each
return a canonical :class:`polars.DataFrame`.

Scope
-----

The Backend holds the three spec-driven flatteners of the legacy
``input_writer``:

* :meth:`parameter_defaults` — replaces ``write_default_values``
* :meth:`entities` — replaces ``write_entity``
* :meth:`parameter_values` — replaces ``write_parameter``

Orchestration consumes Backend output via the Provider.

Hard rules
----------

* **No disk writes anywhere in the Backend.**  Every method returns a
  polars frame.
* **No disk read fallbacks.**  The Backend reads SpineDB, full stop.

Note on :class:`flextool.engine.input._spinedb_reader.SpineDbReader`
--------------------------------------------------------------------

The pre-existing ``SpineDbReader`` (used by the native cascade LP
build path) is a sibling abstraction over the same EAV schema, but with a
different consumer contract — it returns per-(entity_class,
parameter_name) frames in the canonical-axis schema used by the
``_axis_enums``-driven LP build path, not the spec-driven tabular
``input/*.csv`` layout the input_writer historically emitted.  Both
abstractions coexist; the Backend serves the ``input_writer`` spec
contract, ``SpineDbReader`` continues to serve the fast-path.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Container, Iterable

import polars as pl

from flextool.spinedb_backend._axis_enums import (
    AxisContract,
    cast_against_contract,
    load_axis_contract,
)
from flextool.sqlite_url import sqlite_url_string


#: Classes with entities the input derivation does not see: the ``unit__inputNode`` arcs with
#: ``startup_input_method`` ``startup_only`` (not an arc of the model: the unit only takes start-up energy from the
#: node; the engine reads it through ``SpineDbReader.startup_arcs``).  Entities switched off by an entity alternative
#: are dropped by the scenario filter itself.
_HIDING_CLASSES: frozenset[str] = frozenset({"unit__inputNode"})




class SpineDBBackend:
    """In-memory SpineDB materialiser for the input_writer spec contract.

    Opens the database and applies the scenario filter once.  Each materialiser
    method returns a polars frame matching the canonical CSV schema
    that the legacy ``input/*.csv`` files used (column names in
    ``spec["header"]`` order).

    Parameters
    ----------
    db_url : str
        SpineDB URL.  Bare paths are auto-prefixed with ``sqlite:///``.
    scenario_name : str | None
        Scenario filter name.  ``None`` disables filtering (matches the
        ``write_input`` semantics: when no scenario is supplied the DB
        is consumed as-is).

    Notes
    -----
    The Backend holds an open :class:`spinedb_api.DatabaseMapping` only
    inside the ``with``-block.  Use it as a context manager:

    .. code-block:: python

        with SpineDBBackend(db_url, scenario) as backend:
            frame = backend.entities(
                classes=("commodity",),
                header=("commodity",),
            )
    """

    # Class-level defaults so ``__new__`` paths (e.g.
    # ``flextool.input_derivation.run`` bypasses ``__init__`` and attaches
    # ``_db`` / ``_api`` manually) still expose the
    # attributes the axis-enum cast code reads.  ``_scenario_name`` defaults to
    # ``None`` (unfiltered backend); callers that *do* want a scenario
    # filter should construct via ``__init__``.
    _scenario_name: str | None = None
    _db_url: str = ""
    # Lazy cache for parameter_value rows, keyed by
    # ``(entity_class_name, parameter_definition_name)``.  Populated by
    # :meth:`_get_parameter_value_index` on first ``parameter_values``
    # call.  Replaces ~100 individual ``find_parameter_values(class=,
    # param=)`` calls (each ~1.85s under spinedb-api's scenario filter on
    # large databases) with one bulk ``find_parameter_values()`` call
    # plus a Python partition (~22ms total) — a ~60x speed-up.
    _parameter_value_index: dict | None = None
    # Lazy cache of the hidden ``startup_only`` arc ids (:meth:`_hidden_entity_ids`).  Lifetime is tied to
    # ``_open`` / ``close`` of this Backend instance (single scenario filter).
    _hidden_entity_ids_cache: frozenset[int] | None = None

    def __init__(
        self,
        db_url: str,
        scenario_name: str | None = None,
    ) -> None:
        url = str(db_url)
        if "://" not in url:
            url = sqlite_url_string(url)
        self._db_url = url
        self._scenario_name = scenario_name
        self._db: Any | None = None
        self._open()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _open(self) -> None:
        """Open the DB and apply the scenario filter.

        spinedb-api now requires the ``DatabaseMapping`` to be inside a
        ``with`` block before ``self.query()`` works — the underlying
        ``Session`` is only created in ``__enter__``.  Pre-v56 code
        could call ``scenario_filter_from_dict`` against a freshly
        constructed ``DatabaseMapping``; modern spinedb-api raises
        ``SpineDBAPIError("session is None; did you forget to use the
        DB map inside a 'with' block?")``.  We therefore enter the
        mapping's context here and keep it open for the lifetime of
        this Backend — :meth:`close` exits the context.  The
        ``_context_open_count`` machinery in ``DatabaseMapping`` lets
        nested call sites (e.g. ``fetch_all`` → internal ``with self``)
        re-enter without closing prematurely.
        """
        import spinedb_api as api  # late import: keeps cold-import cheap
        from flextool.update_flextool.db_handle import database_mapping

        self._api = api
        db = database_mapping(self._db_url)
        # Enter the mapping's context so ``self._session`` is created.
        # Required by ``scenario_filter_from_dict`` (which calls
        # ``db.query()`` while building the filter's subqueries) and by
        # downstream ``find_*`` calls.  Matched by :meth:`close`.
        db.__enter__()
        # No ``fetch_all`` before the filter: installing the scenario filter
        # resets the mapping's cache, so the first filtered read fetches anyway.
        if self._scenario_name:
            scen_config = api.filters.scenario_filter.scenario_filter_config(
                self._scenario_name,
            )
            api.filters.scenario_filter.scenario_filter_from_dict(db, scen_config)
        self._db = db

    def close(self) -> None:
        """Close the underlying DB connection.  Idempotent."""
        if self._db is not None:
            # Exit the mapping's context manager entered by :meth:`_open`,
            # so the Session that was created in ``__enter__`` is closed.
            try:
                self._db.__exit__(None, None, None)
            except Exception:
                pass
            try:
                self._db.connection.close()
            except Exception:
                pass
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None
        self._parameter_value_index = None
        self._hidden_entity_ids_cache = None

    def __enter__(self) -> "SpineDBBackend":
        if self._db is None:
            self._open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Diagnostic properties
    # ------------------------------------------------------------------

    @property
    def db_url(self) -> str:
        return self._db_url

    @property
    def scenario_name(self) -> str | None:
        return self._scenario_name

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return (
            f"SpineDBBackend(db_url={self._db_url!r}, "
            f"scenario_name={self._scenario_name!r})"
        )

    # ------------------------------------------------------------------
    # Raw EAV accessors — for input_derivation consumers
    # ------------------------------------------------------------------

    def find_entities(self, *, entity_class_name: str) -> list:
        """Return all entity rows of *entity_class_name*.

        Thin passthrough over the underlying
        :meth:`spinedb_api.DatabaseMapping.find_entities`, exposed so
        consumers in :mod:`flextool.input_derivation` (DC power flow,
        process method, commodity ladder) can perform DB-driven
        derivations without reaching past the Backend boundary.  The
        ``startup_only`` arcs of :data:`_HIDING_CLASSES` are left out.
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        entities = list(
            self._db.find_entities(entity_class_name=entity_class_name)
        )
        if entity_class_name in _HIDING_CLASSES:
            disabled_ids = self._hidden_entity_ids(entity_class_name)
            if disabled_ids:
                entities = [e for e in entities if e["id"] not in disabled_ids]
        return entities

    def _hidden_entity_ids(self, entity_class_name: str) -> frozenset[int]:
        """Entity IDs of *entity_class_name* the input derivation does not see: for ``unit__inputNode`` the arcs
        whose ``startup_input_method`` is ``startup_only`` under the active scenario filter (lazy-cached).  Before
        v79 the definition does not exist: no arc is hidden."""
        if entity_class_name != "unit__inputNode":
            return frozenset()
        if self._hidden_entity_ids_cache is not None:
            return self._hidden_entity_ids_cache
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        try:
            pv_rows = self._db.find_parameter_values(
                entity_class_name="unit__inputNode",
                parameter_definition_name="startup_input_method",
            )
        except Exception:  # noqa: BLE001 — pre-v79 DBs lack the pdef
            pv_rows = []
        result = frozenset(pv["entity_id"] for pv in pv_rows
                           if pv.get("type") == "str" and pv.get("parsed_value") == "startup_only")
        self._hidden_entity_ids_cache = result
        return result

    def find_parameter_values(
        self,
        *,
        entity_class_name: str,
        parameter_definition_name: str,
    ) -> list:
        """Return all parameter-value rows for *(entity_class_name,
        parameter_definition_name)*.

        Same role as :meth:`find_entities`: a Backend-owned passthrough
        so :mod:`flextool.input_derivation` derivations don't have to
        re-implement the DB access layer.
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._db.find_parameter_values(
            entity_class_name=entity_class_name,
            parameter_definition_name=parameter_definition_name,
        )

    def find_parameter_definitions(self, **kwargs: Any) -> list:
        """The parameter definitions matching *kwargs* (a passthrough, as :meth:`find_parameter_values`)."""
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._db.find_parameter_definitions(**kwargs)

    def find_list_values(self, **kwargs: Any) -> list:
        """The value-list members matching *kwargs* (a passthrough, as :meth:`find_parameter_values`)."""
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._db.find_list_values(**kwargs)

    def parameter_value_items(
        self,
        entity_class_name: str,
        parameter_definition_name: str,
    ) -> list:
        """Scenario-filtered parameter-value items of *(entity_class_name,
        parameter_definition_name)* from the bulk per-backend index (built
        once, see :meth:`_get_parameter_value_index`); empty when absent.

        Unlike :meth:`find_parameter_values` this does not issue a filtered
        query per call.  The items are spinedb-api's own: a caller that
        reads ``item["parsed_value"]`` owns evicting the cached parse
        (``_validators._common._parsed_then_evict``), or decodes the value
        without caching it (:func:`decode_value`).
        """
        return self._get_parameter_value_index().get(
            (entity_class_name, parameter_definition_name), [],
        )

    @property
    def api(self):
        """Expose the underlying :mod:`spinedb_api` module.

        Several derivations need ``api.convert_map_to_table`` /
        ``api.parameter_value.from_database_to_dimension_count`` to
        flatten nested Spine maps.  Re-exposing the same module the
        Backend imported avoids a duplicate import in every derivation
        site (and keeps that import path single-sourced).
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        return self._api

    # ==================================================================
    # Materialiser methods — fully filled in by Items 2-4 of the work
    # plan.  Each method returns a polars DataFrame; the caller is
    # responsible for placing it in the Provider under the canonical
    # frame key.
    # ==================================================================

    # ------------------------------------------------------------------
    # parameter_defaults — Item 2
    # ------------------------------------------------------------------

    def parameter_defaults(
        self,
        *,
        cl_pars: Iterable[tuple[str, str]],
        header: str,
        filter_in_type: Iterable[str] | None = None,
        only_value: bool = False,
        axis_enums: dict[str, pl.Enum] | None = None,
        contract: AxisContract | None = None,
    ) -> pl.DataFrame:
        """Materialise the default-value rows for one ``_DEFAULT_VALUES_SPECS`` entry.

        Returns a polars frame.

        Parameters
        ----------
        cl_pars : iterable of (entity_class, parameter_name) tuples
            The parameter-definition (class, name) pairs to materialise.
        header : str
            Comma-separated header for the canonical CSV layout.  The
            frame's columns are derived from this header so downstream
            consumers see byte-identical schemas.
        filter_in_type : iterable of str, optional
            Restrict to parameter definitions whose ``default_type`` is
            in this set.  ``None`` accepts every supported scalar type.
        only_value : bool, default False
            When True the frame contains a single column (the value
            only).  Used by the ``db_version`` spec where the canonical
            CSV is a one-column scalar dump.
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        cl_pars = list(cl_pars)
        cols = [c.strip() for c in header.split(",")]
        filter_set = (
            set(filter_in_type) if filter_in_type is not None else None
        )

        api = self._api
        # ``find_parameter_definitions`` returns ALL definitions; filter
        # locally by (class, name) to mirror write_default_values exactly.
        definitions = self._db.find_parameter_definitions()
        rows: list[list[str]] = []
        # Origin breadcrumbs parallel to ``rows`` — each entry
        # is a dict captured at row-emit time so a downstream
        # FlexDataIntegrityError can name the parameter / class that
        # generated the offending row.
        row_origins: list[dict[str, Any]] = []
        from flextool.engine.input._solve_state import FlexToolConfigError

        for cl_par in cl_pars:
            for definition in definitions:
                if (
                    definition["entity_class_name"] != cl_par[0]
                    or definition["name"] != cl_par[1]
                ):
                    continue
                if (
                    filter_set is not None
                    and definition["default_type"] not in filter_set
                ):
                    continue
                dtype = definition["default_type"]
                if dtype in ("str", "float", "bool"):
                    raw = api.from_database(
                        definition["default_value"], dtype,
                    )
                    formatted = str(raw)
                    if only_value:
                        rows.append([formatted])
                    else:
                        rows.append([
                            definition["entity_class_name"],
                            definition["name"],
                            formatted,
                        ])
                    row_origins.append({
                        "parameter": definition["name"],
                        "entity": definition["entity_class_name"],
                        "scenario": self._scenario_name,
                    })
                else:
                    raise FlexToolConfigError(
                        "Default_value found in a parameter definition not "
                        "of supported default type\nParameter: "
                        + definition.get("parameter_definition_name", definition["name"])
                    )

        frame = _rows_to_frame(rows, cols)
        return self._maybe_cast(frame, _list_origin(row_origins), axis_enums, contract)

    # ------------------------------------------------------------------
    # entities — Item 3
    # ------------------------------------------------------------------

    def entities(
        self,
        *,
        classes: Iterable[str],
        header: str,
        entity_dimens: Iterable[Iterable[int]] | None = None,
        axis_enums: dict[str, pl.Enum] | None = None,
        contract: AxisContract | None = None,
    ) -> pl.DataFrame:
        """Materialise the entity rows for one ``_ENTITY_SPECS`` entry as a polars frame.

        Parameters
        ----------
        classes : iterable of str
            The SpineDB entity-class names to union over.  Each class
            contributes its full entity set; the result is the
            row-concatenation (in class-iteration order).
        header : str
            Comma-separated header for the canonical CSV layout.
        entity_dimens : iterable of iterable of int, optional
            Per-class re-ordering / projection of the
            ``entity_byname`` tuple — list of integer index lists, one
            per class.  Used to disambiguate multi-dimensional
            entity-class joins where the same dim appears more than
            once (e.g. ``connection__node__node``).  ``None`` keeps the
            byname tuple as-is.
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        classes_list = list(classes)
        dimens_list: list[list[int] | None]
        if entity_dimens is None:
            dimens_list = [None] * len(classes_list)
        else:
            dimens_list = [list(d) if d is not None else None
                           for d in entity_dimens]
        cols = [c.strip() for c in header.split(",")]

        rows: list[list[str]] = []
        row_origins: list[dict[str, Any]] = []
        for i, ent_class in enumerate(classes_list):
            dim_proj = dimens_list[i] if i < len(dimens_list) else None
            # The startup_only arcs are not entities of the model.
            disabled_ids: frozenset[int] = frozenset()
            if ent_class in _HIDING_CLASSES:
                disabled_ids = self._hidden_entity_ids(ent_class)
            for entity in self._db.find_entities(entity_class_name=ent_class):
                if disabled_ids and entity["id"] in disabled_ids:
                    continue
                byname = entity["entity_byname"]
                if dim_proj is None:
                    rows.append(list(byname))
                else:
                    rows.append([byname[x] for x in dim_proj])
                row_origins.append({
                    "parameter": None,
                    "entity": "->".join(str(b) for b in byname),
                    "scenario": self._scenario_name,
                    "entity_class": ent_class,
                })
        frame = _rows_to_frame(rows, cols)
        return self._maybe_cast(frame, _list_origin(row_origins), axis_enums, contract)

    # ------------------------------------------------------------------
    # parameter_values — Item 4
    # ------------------------------------------------------------------

    def parameter_values(self, **spec: Any) -> pl.DataFrame:
        """Materialise the parameter-value rows for one ``_PARAMETER_SPECS`` entry (the keywords of
        :class:`_ValueSpec`); :meth:`parameter_values_many` of that one spec."""
        return self.parameter_values_many([spec])[0]

    def parameter_values_many(self, specs: Iterable[dict[str, Any]]) -> list[pl.DataFrame]:
        """Materialise the parameter-value frames of several ``_PARAMETER_SPECS`` entries, in their order.

        Each spec is the keywords of :class:`_ValueSpec`: its ``(class, parameter)`` pairs, header, the type /
        value / index filters and the ``no_value`` / ``no_entity`` / ``param_print`` / ``param_loc`` /
        ``dimens`` shaping flags.  Every ``(class, parameter)`` is read once for all the specs that use it, each
        value decoded once (:func:`decode_value`; spinedb-api's own parse cache on the item is left untouched,
        so no parsed series outlives its row), and the rows are built column by column.  A frame's rows follow
        its spec's ``cl_pars`` order, then the database order of the values; every cell is the ``str()`` of
        the value, index or name (``""`` for a missing one).

        ``filter_in_index`` is the mirror of ``filter_out_index``: a map is kept only when its outer
        ``index_name`` equals it (a scalar / array value is unaffected).

        Errors are raised as one spec after the other would meet them: the first failing spec in *specs*,
        its first failing value in ``cl_pars`` then database order.  A value that does not decode is a
        ``FlexToolConfigError`` naming its class, entity, alternative and parameter; a type no spec writes
        (duration, date-time, time pattern) is refused without being decoded.
        """
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        from flextool.engine.input._solve_state import FlexToolConfigError

        prepared = [_ValueSpec(**spec) for spec in specs]
        users: dict[tuple[str, str], list[tuple[_ValueSpec, int]]] = {}
        for vs in prepared:
            for pos, cl_par in enumerate(vs.cl_pars):
                users.setdefault((cl_par[0], cl_par[1]), []).append((vs, pos))
        index = self._get_parameter_value_index()
        for (ent_class, param_name), readers in users.items():
            bucket = index.get((ent_class, param_name), ())
            # The values of the hidden startup_only arcs are dropped, so they do not come back through their
            # other parameter values.
            if ent_class in _HIDING_CLASSES:
                disabled_ids = self._hidden_entity_ids(ent_class)
                if disabled_ids:
                    bucket = [p for p in bucket if p["entity_id"] not in disabled_ids]
            for i_item, item in enumerate(bucket):
                ptype = item["type"]
                if ptype is None:
                    continue
                decoded: tuple[Any, int] | BaseException | None = None
                for vs, pos in readers:
                    if vs.types and ptype not in vs.types:
                        continue
                    if vs.error is not None and vs.error[:2] < (pos, i_item):
                        continue  # the spec fails at an earlier value: nothing after it is read
                    if decoded is None:
                        # Only the types a spec writes out are decoded; any other is refused unread.
                        decoded = (None, 0)
                        if ptype in _WRITTEN_TYPES:
                            try:
                                decoded = decode_value(item["value"], ptype)
                            except Exception as exc:  # noqa: BLE001 — becomes the spec's input error, in order
                                decoded = _unreadable_value_error(item, exc)
                    if isinstance(decoded, BaseException):
                        vs.fail(pos, i_item, decoded)
                        continue
                    try:
                        vs.add(pos, i_item, item, ptype, *decoded)
                    except Exception as exc:  # noqa: BLE001 — raised below in the spec's value order
                        vs.fail(pos, i_item, exc)
            # The part of this parameter is complete: move its rows to polars before the next parameter is read.
            for vs, pos in readers:
                vs.flush(pos)
        for vs in prepared:
            if vs.error is not None:
                error = vs.error[2]
                if isinstance(error, FlexToolConfigError):
                    logging.error(str(error))
                raise error
        frames = []
        for vs in prepared:
            frame = vs.frame()
            frames.append(self._maybe_cast(frame, vs.origin_of, vs.axis_enums, vs.contract))
        return frames

    # ------------------------------------------------------------------
    # Internal parameter_value cache
    # ------------------------------------------------------------------

    def _get_parameter_value_index(self) -> dict:
        """Build (lazily) and return ``{(class, param): [param_rows]}``.

        ``find_parameter_values(entity_class_name=, parameter_definition_name=)``
        is ~1.85s per call under spinedb-api's scenario filter on large
        fixtures — proportional to the in-memory parameter_value table,
        not to the filter-selectivity.  A bulk ``find_parameter_values()``
        with no filter args returns *all* (scenario-filtered) rows in
        ~2.8s on the same fixture and partitions in ~22ms.  For the
        ``input_derivation.run`` call shape (~100 individual filtered
        calls per backend instance), the bulk-then-partition pattern
        is ~60x faster.

        The cache is invalidated by ``close()``.  It is rebuilt
        per-backend-instance, so callers that mutate the underlying
        ``DatabaseMapping`` mid-flight (no current caller does this)
        would see stale data — flag this if it ever becomes relevant.
        """
        if self._parameter_value_index is not None:
            return self._parameter_value_index
        if self._db is None:
            raise RuntimeError("SpineDBBackend is closed")
        all_params = self._db.find_parameter_values()
        index: dict = {}
        for p in all_params:
            key = (p["entity_class_name"], p["parameter_definition_name"])
            bucket = index.get(key)
            if bucket is None:
                index[key] = [p]
            else:
                bucket.append(p)
        self._parameter_value_index = index
        return index

    # ------------------------------------------------------------------
    # Internal cast helper
    # ------------------------------------------------------------------

    def _maybe_cast(
        self,
        frame: pl.DataFrame,
        origin_of: Callable[[int], dict[str, Any] | None],
        axis_enums: dict[str, pl.Enum] | None,
        contract: AxisContract | None,
    ) -> pl.DataFrame:
        """Cast *frame* against the axis contract when *axis_enums* is
        non-None.

        Origin breadcrumbs: on a cast failure the offending column / token
        is identified by scanning the frame, and ``origin_of`` (row index →
        the origin dict of that row: parameter, entity, map index) names the
        first row holding it in the raised :class:`FlexDataIntegrityError`.

        When *axis_enums* is None the method is a no-op (callers that
        don't opt in see Utf8 frames).
        """
        if axis_enums is None:
            return frame
        if contract is None:
            contract = load_axis_contract()
        # First pass: identify bad (column, token) before raising so
        # we can find its row's origin.
        bad_col: str | None = None
        bad_token: str | None = None
        for col in frame.columns:
            axis = contract.column_to_axis(col)
            if axis is None:
                continue
            dtype = axis_enums.get(axis.name)
            if dtype is None:
                continue
            vocab = set(dtype.categories.to_list())
            for v in frame[col].to_list():
                if v is None or v == "":
                    continue
                if v not in vocab:
                    bad_col = col
                    bad_token = str(v)
                    break
            if bad_col is not None:
                break

        origin_for_error: dict[str, Any] = {"scenario": self._scenario_name}
        if bad_col is not None:
            # The row that introduced the bad token names the right breadcrumb.
            row = next(i for i, v in enumerate(frame[bad_col].to_list()) if v == bad_token)
            origin = origin_of(row)
            if origin is not None:
                origin_for_error = {**origin, "scenario": origin.get("scenario", self._scenario_name)}
        return cast_against_contract(
            frame,
            contract=contract,
            axis_enums=axis_enums,
            origin=origin_for_error,
            backend=self,
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _rows_to_frame(rows: list[list[Any]], cols: list[str]) -> pl.DataFrame:
    """Build an all-Utf8 polars frame from string-row data.

    The legacy CSVs are pure text — every cell is the result of
    ``str(value)`` or a raw entity name.  Reading them
    back yields :class:`polars.Utf8` columns; we materialise the
    frames with the same schema so downstream consumers see byte-
    identical bytes when the Provider is snapshotted to disk.

    A row with fewer cells than ``cols`` is padded with empty strings;
    rows with more cells are truncated.  In practice every row already
    matches ``len(cols)`` — the defensive padding documents the
    invariant.
    """
    schema = {c: pl.Utf8 for c in cols}
    if not rows:
        return pl.DataFrame(schema=schema)
    n = len(cols)
    norm: list[list[str]] = []
    for r in rows:
        if len(r) == n:
            norm.append([_to_str(x) for x in r])
        elif len(r) < n:
            norm.append([_to_str(x) for x in r] + [""] * (n - len(r)))
        else:
            norm.append([_to_str(x) for x in r[:n]])
    # Build column-oriented dict for cheap pl.DataFrame construction.
    data: dict[str, list[str]] = {c: [] for c in cols}
    for r in norm:
        for c, v in zip(cols, r):
            data[c].append(v)
    return pl.DataFrame(data, schema=schema)


def _to_str(x: Any) -> str:
    """Coerce a row cell to its CSV-form string.  Already-strings pass
    through; everything else goes via ``str(...)``.
    """
    if isinstance(x, str):
        return x
    if x is None:
        return ""
    return str(x)


def _list_origin(row_origins: list[dict[str, Any]]) -> Callable[[int], dict[str, Any] | None]:
    """``origin_of`` for :meth:`SpineDBBackend._maybe_cast` over a list of row origins parallel to the rows."""
    return lambda row: row_origins[row] if row < len(row_origins) else None


def decode_value(raw: Any, value_type: str, *, map_ranks: Container[int] | None = None) -> tuple[Any, int]:
    """``(parsed value, dimension count)`` of a parameter value's database form, with one JSON decode.

    The parsed value equals spinedb-api's ``from_database(raw, value_type)``; the dimension count equals
    ``from_database_to_dimension_count`` (a map's stored ``rank``, else its nesting depth; 1 for an array or a
    time series, 0 for a scalar).  Unlike an item's ``parsed_value`` nothing is cached on the item.  With
    ``map_ranks`` a map whose stored rank is not in it is not built: its value is ``None``."""
    from spinedb_api.parameter_value import RANK_1_TYPES, Map, from_database, from_dict, load_db_value, map_dimensions

    if value_type != Map.TYPE:
        return from_database(raw, value_type), (1 if value_type in RANK_1_TYPES else 0)
    parsed = load_db_value(raw, value_type)
    rank = parsed.get("rank")
    if rank is not None and map_ranks is not None and rank not in map_ranks:
        return None, rank
    value = from_dict(parsed)
    return value, (rank if rank is not None else map_dimensions(value))


#: Rows a column accumulator of :class:`_ValueSpec` holds as Python lists before it moves them to a polars chunk
#: (bounds the in-flight Python objects of the multi-million-row parameters, such as ``profile`` on large models;
#: every accumulator is also moved to polars when its ``(class, parameter)`` has been read).
_ROWS_FLUSH_THRESHOLD = 200_000

#: The value types a spec can write out (and so the only ones decoded); any other type is refused.
_WRITTEN_TYPES = frozenset(("map", "array", "time_series", "str", "float", "bool"))

_MAP_DIM_TYPES = ("1d_map", "2d_map", "3d_map", "4d_map", "5d_map")
_STORAGE_BINDING_METHODS = (
    "bind_within_solve_blended_weights",
    "bind_intraperiod_blocks",
    "bind_within_solve",
    "bind_within_period",
    "bind_within_timeblock",
    "bind_forward_only",
)


class _Part:
    """The rows of one ``(class, parameter)`` of a :class:`_ValueSpec`, as column lists of text plus the polars
    chunks already flushed, and (axis-enum callers only) the origin of each run of rows."""

    __slots__ = ("columns", "chunks", "origins", "height")

    def __init__(self, n_cols: int) -> None:
        self.columns: list[list[str]] = [[] for _ in range(n_cols)]
        self.chunks: list[pl.DataFrame] = []
        #: ``(rows, origin dict, map index per row or None)`` per added value.
        self.origins: list[tuple[int, dict[str, Any], list[str] | None]] = []
        self.height = 0


class _ValueSpec:
    """One ``_PARAMETER_SPECS`` entry prepared for :meth:`SpineDBBackend.parameter_values_many`: the filters,
    the shaping flags and the rows read so far (one :class:`_Part` per ``cl_pars`` entry).

    The rules are those of the legacy ``write_parameter``: a ``filter_in_type`` holds at most one ``Nd_map``
    (it admits maps of that dimension count); a map of dimension count 1 gives ``(index, value)`` rows, a
    deeper one the rows of ``convert_map_to_table`` (padded with ``None``, its leaf as text); an array or time
    series gives one row per element after the entity's names only; a scalar one row.  ``first_cols`` (the
    entity's names, with ``dimens`` re-ordering them and ``param_print`` / ``param_loc`` / ``no_entity`` adding
    the parameter name) precede the index and value cells.  A row shorter than the header is padded with
    ``""``, a longer one truncated."""

    def __init__(
        self,
        *,
        cl_pars: Iterable[tuple[str, str]],
        header: str,
        filter_in_type: Iterable[str] | None = None,
        filter_out_index: str | None = None,
        filter_in_index: str | None = None,
        filter_in_value: Any = None,
        no_value: bool = False,
        param_print: bool = False,
        dimens: Iterable[int] | None = None,
        param_loc: int | None = None,
        no_entity: bool | None = None,
        axis_enums: dict[str, pl.Enum] | None = None,
        contract: AxisContract | None = None,
    ) -> None:
        self.cl_pars = [tuple(cl_par) for cl_par in cl_pars]
        self.cols = [c.strip() for c in header.split(",")]
        self.types: list[str] | None = None
        self.map_dim: int | None = None
        #: ``(cl_pars position, value position, error)`` of the first value the spec fails on; ``(-1, -1, ...)``
        #: for a spec that fails before reading (nothing is read for it).
        self.error: tuple[int, int, BaseException] | None = None
        if filter_in_type is not None:
            self.types = [t for t in filter_in_type if t not in _MAP_DIM_TYPES]
            map_dims = [t for t in filter_in_type if t in _MAP_DIM_TYPES]
            if len(map_dims) > 1:
                self.error = (-1, -1, _config_error(
                    "Trying to have two different dimensionalities in the same parameter to be written out"))
            elif map_dims:
                self.map_dim = int(map_dims[0][0])
                self.types.append("map")
        self.filter_out_index = filter_out_index
        self.filter_in_index = filter_in_index
        self.filter_in_value = filter_in_value
        self.no_value = no_value
        self.param_print = param_print
        self.dimens = list(dimens) if dimens is not None else None
        self.param_loc = param_loc
        self.no_entity = no_entity
        self.axis_enums = axis_enums
        self.contract = contract
        self.parts = [_Part(len(self.cols)) for _ in self.cl_pars]

    # -- reading ---------------------------------------------------------------------------------------------------

    def add(self, pos: int, i_item: int, item: Any, ptype: str, value: Any, rank: int) -> None:
        """Add the rows of one parameter-value *item* (its decoded *value* and dimension count *rank*) read for
        ``cl_pars[pos]``; *i_item* is the item's position among that parameter's values."""
        entity_byname = list(item["entity_byname"])
        if self.dimens is not None:
            tmp: list[Any] = [None] * len(entity_byname)
            for i, dim in enumerate(self.dimens):
                tmp[dim] = entity_byname[i]
            entity_byname = tmp
        pname = item["parameter_definition_name"]
        if self.param_print:
            if self.param_loc is not None:
                first_cols = []
                for i, byname in enumerate(entity_byname):
                    if i == self.param_loc:
                        first_cols.append(pname)
                    first_cols.append(byname)
            elif self.no_entity:
                first_cols = [pname]
            else:
                first_cols = entity_byname + [pname]
        else:
            first_cols = entity_byname

        map_index: list[str] | None
        if ptype == "map":
            if self.filter_out_index and value.index_name == self.filter_out_index:
                return
            if self.filter_in_index and value.index_name != self.filter_in_index:
                return
            if self.types and self.map_dim is not None and self.map_dim != rank:
                return
            if rank <= 1:
                indexes = list(map(str, value.indexes))
                values = list(map(str, value.values))
                height = min(len(indexes), len(values))
                if height < len(indexes):
                    indexes = indexes[:height]
                tail = [indexes] if self.no_value else [indexes, values[:height]]
                map_index = indexes
            else:
                table = _api_module().convert_map_to_table(value)
                height = len(table)
                width = len(table[0]) - (1 if self.no_value else 0) if table else 0
                tail = [[_to_str(row[j]) for row in table] for j in range(width)]
                if not self.no_value and table:
                    tail[-1] = [str(row[-1]) for row in table]
                map_index = ["->".join(str(x) for x in row[:-1]) for row in table]
            self._emit(pos, item, first_cols, tail, height, map_index)
        elif ptype in ("array", "time_series"):
            if item["entity_class_name"] == "node" and pname == "storage_binding_method":
                self.fail(pos, i_item, _config_error(_storage_binding_array_message(item, value)))
                return
            values = list(map(str, value.values))
            self._emit(pos, item, entity_byname, [values], len(values), [str(i) for i in range(len(values))])
        elif ptype in ("str", "float", "bool"):
            if self.filter_in_value is not None:
                # A set/frozenset → membership test (v58 enum gating, e.g. flow_aggregator ∈ {dispatch_plots_only,
                # both}); a scalar → exact match.
                if isinstance(self.filter_in_value, (set, frozenset)):
                    if value not in self.filter_in_value:
                        return
                elif value != self.filter_in_value:
                    return
            self._emit(pos, item, first_cols, [] if self.no_value else [[str(value)]], 1, None)
        else:
            supported = self.types if self.types else ["bool", "str", "float", "array", "time_series", "map"]
            self.fail(pos, i_item, _config_error(
                f"Input data found in a parameter not of supported type."
                f"\nEntity: {','.join(map(str, entity_byname))}"
                f"\nParameter: {pname}"
                f"\nSupported types: {supported}"
                f"\nParameter type: {ptype}"))

    def fail(self, pos: int, i_item: int, error: BaseException) -> None:
        """Keep the error of the first failing value in the spec's order (``cl_pars`` position, then value
        position): the spec raises the error the legacy one-spec-at-a-time loop met first."""
        if self.error is None or (pos, i_item) < self.error[:2]:
            self.error = (pos, i_item, error)

    def _emit(self, pos: int, item: Any, first_cols: list[Any], tail: list[list[str]], height: int,
              map_index: list[str] | None) -> None:
        """Append *height* rows: the constant *first_cols* cells, then the *tail* columns, fitted to the header."""
        if height == 0:
            return
        part = self.parts[pos]
        n_first = len(first_cols)
        for j, column in enumerate(part.columns):
            if j < n_first:
                column.extend([_to_str(first_cols[j])] * height)
            elif j - n_first < len(tail):
                column.extend(tail[j - n_first])
            else:
                column.extend([""] * height)
        part.height += height
        if self.axis_enums is not None:
            origin = {"parameter": item["parameter_definition_name"],
                      "entity": "->".join(str(b) for b in item["entity_byname"])}
            part.origins.append((height, origin, map_index))
        if part.height >= _ROWS_FLUSH_THRESHOLD:
            self.flush(pos)

    def flush(self, pos: int) -> None:
        """Move the rows of ``cl_pars[pos]`` held as text lists to a polars chunk."""
        part = self.parts[pos]
        if part.height == 0:
            return
        part.chunks.append(pl.DataFrame(dict(zip(self.cols, part.columns)), schema=self._schema()))
        part.columns = [[] for _ in self.cols]
        part.height = 0

    def _schema(self) -> dict[str, Any]:
        return {c: pl.Utf8 for c in self.cols}

    # -- the result ------------------------------------------------------------------------------------------------

    def frame(self) -> pl.DataFrame:
        """The spec's all-Utf8 frame: the parts in ``cl_pars`` order."""
        chunks: list[pl.DataFrame] = []
        for pos, part in enumerate(self.parts):
            self.flush(pos)
            chunks.extend(part.chunks)
        if not chunks:
            return pl.DataFrame(schema=self._schema())
        return chunks[0] if len(chunks) == 1 else pl.concat(chunks)

    def origin_of(self, row: int) -> dict[str, Any] | None:
        """The origin (parameter, entity, map index) of row *row* of :meth:`frame` (axis-enum callers only)."""
        for part in self.parts:
            for height, origin, map_index in part.origins:
                if row < height:
                    return origin if map_index is None else {**origin, "map_index": map_index[row]}
                row -= height
        return None


def _config_error(message: str) -> Exception:
    from flextool.engine.input._solve_state import FlexToolConfigError

    return FlexToolConfigError(message)


def _unreadable_value_error(item: Any, exc: Exception) -> Exception:
    """The input error of a parameter value whose stored form does not decode (*exc* is spinedb-api's error)."""
    error = _config_error(
        "Input data found in a parameter could not be read."
        f"\nEntity class: {item['entity_class_name']}"
        f"\nEntity: {','.join(map(str, item['entity_byname']))}"
        f"\nAlternative: {item['alternative_name']}"
        f"\nParameter: {item['parameter_definition_name']}"
        f"\nParameter type: {item['type']}"
        f"\nReason: {exc}")
    error.__cause__ = exc
    return error


def _storage_binding_array_message(item: Any, value: Any) -> str:
    """The refusal of an array-valued ``storage_binding_method`` (a storage's, read as its node's through the
    storage view).  The 2026-04 list-valued design (now reverted) flattened arrays into one row per element, which
    the additive logic downstream (``calc_storage_vre.py``, the constraint emitter) turned into double-counted
    state-change residuals; single-valued is the contract."""
    try:
        arr_values = list(value.values)
    except Exception:  # noqa: BLE001 — the message is the point; an unreadable array shows as []
        arr_values = []
    arr_repr = "[" + ", ".join(repr(v) for v in arr_values) + "]"
    ent_str = "->".join(str(b) for b in item["entity_byname"])
    return (
        "storage.storage_binding_method must be a single "
        "string, not an array.\n"
        f"Offending entity: {ent_str}\n"
        f"Array contents: {arr_repr}\n"
        f"Allowed single-string values: {list(_STORAGE_BINDING_METHODS)}\n"
        "Pick `bind_within_solve_blended_weights` if the storage "
        "uses representative-period blended weights, "
        "otherwise pick the dominant non-RP method from "
        "your array.\n"
        "Run the v52->v53 migration tool "
        "to convert existing databases "
        "automatically."
    )


def _api_module():
    import spinedb_api as api  # late import: keeps cold-import cheap

    return api


__all__ = ["SpineDBBackend"]
