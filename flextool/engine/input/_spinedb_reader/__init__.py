"""Production :class:`InputSource` implementation backed by SpineDB.

Wraps :class:`spinedb_api.DatabaseMapping`, applies a scenario filter
once at construction, and exposes per-(entity_class, parameter_name)
polars frames on demand.

Lazy-evaluation pattern
-----------------------
The constructor materialises three eager caches: the per-class entity
universe, the per-(class, parameter) row list, and the per-(class,
parameter) default.  Subsequent :meth:`parameter` calls walk the
cached rows once, build the result with :class:`polars.LazyFrame`
chains (default broadcast / left-join / cast), and ``.collect()`` once
at the boundary.  Callers receive eager DataFrames (the API contract);
internal composition stays lazy so polars can fuse / optimise the
chain.

The value unrolling (parsed value -> rows, period / time placement, the axis cast, materialisation) is the
:class:`~._unroll._ValueUnroll` mixin in ``_unroll``.
"""
from __future__ import annotations

import copy
import weakref
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import polars as pl

from flextool.engine.input import _db_reader
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._spinedb_reader._unroll import (
    _ValueUnroll, first_branch, holds_nothing, keys_digest, level_keys, renamed_levels, same_keys,
)
from flextool.spinedb_backend._axis_enums import (
    AxisContract,
    load_axis_contract,
)
from flextool.sqlite_url import sqlite_url_string

# Late imports of spinedb_api at construction time keep the import
# graph free of an unconditional dependency for users who only consume
# CSVs.


# ---------------------------------------------------------------------------
# SpineDbReader


class SpineDbReader(_ValueUnroll):
    """Read flextool input data directly from a SpineDB scenario.

    Parameters
    ----------
    db_url : str
        Spine sqlite URL.  Bare paths are auto-prefixed with
        ``sqlite:///``.
    scenario : str
        Scenario name to apply via
        :func:`spinedb_api.filters.scenario_filter.apply_scenario_filter_to_subqueries`.

    The constructor opens the DB, applies the filter, and pre-builds
    three caches:

    * ``_entities[class_id]``: list of (entity_id, name, element_name_list).
    * ``_param_rows[(class_id, pdef_id)]``: list of (entity_id, value, type).
    * ``_param_defs[(class_id, pdef_name)]``: pdef row + parsed default.

    The DB is closed at construction time after the caches are built —
    no DB handle is held across calls.
    """

    # ------------------------------------------------------------------
    # Construction

    def __init__(
        self,
        db_url: str,
        scenario: str,
        *,
        axis_enums: dict[str, pl.Enum] | None = None,
        contract: AxisContract | None = None,
    ):
        url = str(db_url)
        if "://" not in url:
            url = sqlite_url_string(url)
        self._db_url = url
        self._scenario = scenario
        # Cast-on-emit: when ``axis_enums`` is supplied, every
        # frame returned by entities / parameter / parameter_explicit is
        # cast against the contract before return.  ``None`` keeps
        # Utf8 dim columns.
        self._axis_enums = axis_enums
        # The contract is needed unconditionally now: even when callers
        # don't opt into the axis-enum cast on dim columns, the
        # value-column dtype contract (parameter_value_dtypes) still
        # applies so Map leaves can be normalised to Float64 / Utf8 /
        # Boolean regardless of how the cells were authored in Spine.
        if contract is None:
            contract = load_axis_contract()
        self._contract = contract
        # Dedupe the "keys hit neither vocabulary" classification WARNING
        # to one per (entity_class, parameter_name) (spec §3.1).
        self._pt_classify_warned: set[tuple[str, str]] = set()
        # Memo of the parameter frames (:meth:`parameter`, :meth:`parameter_in_map_order`,
        # :meth:`parameter_explicit`, :meth:`parameter_for_entities`), keyed by (kind, class id, parameter
        # definition id, entity names or None).  A frame is a pure function of the caches below, the axis enums,
        # the contract and the scenario; the caches change after construction only for the ``solve`` class
        # (:meth:`register_derived_solve`, :meth:`remove_solve_values`), which drop that class's frames, so a
        # memoised frame stays valid for the reader's lifetime (one reader serves every roll of a run).  Callers
        # share the frame: never mutate it in place.
        self._frame_memo: dict[tuple, pl.DataFrame] = {}
        # The :meth:`without_entities` views of this reader: they share its row and entity caches, so a change
        # of those drops the affected frames of every view too (:meth:`_forget_class_frames`).
        self._views: "weakref.WeakSet[SpineDbReader]" = weakref.WeakSet()
        # Memo of :meth:`run_memo` (solve-agnostic derived values, same lifetime argument).
        self._run_memo: dict[tuple, Any] = {}

        # Build caches once.
        from spinedb_api import from_database
        from flextool.spinedb_backend._time_series_maps import read_time_series_as_maps
        from flextool.update_flextool.db_handle import open_database_mapping
        from spinedb_api.filters.scenario_filter import (
            apply_scenario_filter_to_subqueries,
        )

        with open_database_mapping(url) as db:
            _db_reader.check_defaults(db)
            read_time_series_as_maps(db)   # Spine time series are read as time maps
            apply_scenario_filter_to_subqueries(db, scenario)

            # Class id ↔ name map.
            self._class_id_to_name: dict[int, str] = {}
            self._class_name_to_id: dict[str, int] = {}
            for c in db.query(db.entity_class_sq).all():
                self._class_id_to_name[c.id] = c.name
                self._class_name_to_id[c.name] = c.id

            # Class dim names (from wide subquery).  None for 0-dim.
            self._class_dim_names: dict[int, list[str] | None] = {}
            for c in db.query(db.wide_entity_class_sq).all():
                if c.dimension_name_list:
                    self._class_dim_names[c.id] = c.dimension_name_list.split(",")
                else:
                    self._class_dim_names[c.id] = None

            # Per-class entities (via wide_entity_sq for element_name_list).
            self._entities_by_class: dict[int, list[tuple[int, str, list[str] | None]]] = (
                defaultdict(list)
            )
            for e in db.query(db.wide_entity_sq).all():
                if e.element_name_list:
                    elements = e.element_name_list.split(",")
                else:
                    elements = None
                self._entities_by_class[e.class_id].append(
                    (e.id, e.name, elements)
                )

            # Parameter definitions (cached eagerly, parsed defaults).
            self._pdef_by_class_name: dict[tuple[int, str], dict] = {}
            for p in db.query(db.wide_parameter_definition_sq).all():
                default_val = from_database(p.default_value, p.default_type)
                self._pdef_by_class_name[(p.entity_class_id, p.name)] = {
                    "id": p.id,
                    "name": p.name,
                    "default_value": default_val,
                    "default_type": p.default_type,
                    "value_list_id": p.parameter_value_list_id,
                }

            # Per-(class_id, pdef_id) value rows.  We load eagerly,
            # parsing values via ``from_database`` once, so per-call
            # ``parameter()`` is pure polars assembly.
            self._param_rows: dict[tuple[int, int], list[tuple[int, Any]]] = (
                defaultdict(list)
            )
            # An empty map of a parameter with a shape entry holds no number: it is a null (no value for its entity),
            # so that it cannot tell the shape of the other entities' values.
            from flextool.engine.input._param_shapes import PARAM_ALLOWED_SHAPES
            shaped = {pdef["id"] for (cls_id, name), pdef in self._pdef_by_class_name.items()
                      if (self._class_id_to_name.get(cls_id), name) in PARAM_ALLOWED_SHAPES}
            # The null entries of the time-structure parameters are no entries, as ``SolveConfig`` and
            # ``TimelineConfig`` read them (a null time step length stops the run there).
            time_structure = {self._class_name_to_id.get(cls) for cls in ("model", "solve", "timeset")}
            for r in db.query(db.parameter_value_sq).all():
                v = from_database(r.value, r.type)
                if r.entity_class_id in time_structure:
                    v = _db_reader.without_nulls(v)
                if r.parameter_definition_id in shaped and holds_nothing(v):
                    v = None
                self._param_rows[(r.entity_class_id, r.parameter_definition_id)] \
                    .append((r.entity_id, v))

            # entity_id → (class_id, name) for joining.
            self._entity_by_id: dict[int, tuple[int, str]] = {}
            for cls_id, ents in self._entities_by_class.items():
                for eid, name, _ in ents:
                    self._entity_by_id[eid] = (cls_id, name)

            self._add_shipped_fallback()
            self._hide_startup_only_arcs()
            self._apply_storage_view()

    def _add_shipped_fallback(self) -> None:
        """Add the entity classes and parameter definitions of the shipped schema that the database lacks (an
        extension it does not have installed, :mod:`flextool.update_flextool.extensions`): a class without
        entities, a definition with the shipped default and no values, under negative ids that never collide with
        database ids.  The run then reads the database as a full one in which those parameters are unset."""
        from spinedb_api import to_database

        from flextool.update_flextool.extensions import (
            shipped_classes,
            shipped_definition_default,
            shipped_definitions,
        )

        next_id = -1
        for cls, dims in shipped_classes().items():
            if cls in self._class_name_to_id:
                continue
            self._class_id_to_name[next_id] = cls
            self._class_name_to_id[cls] = next_id
            self._class_dim_names[next_id] = list(dims) if dims else None
            next_id -= 1
        for cls, name in shipped_definitions():
            cls_id = self._class_name_to_id[cls]
            if (cls_id, name) in self._pdef_by_class_name:
                continue
            default = shipped_definition_default(cls, name)
            self._pdef_by_class_name[(cls_id, name)] = {
                "id": next_id,
                "name": name,
                "default_value": default,
                "default_type": None if default is None else to_database(default)[1],
                "value_list_id": None,
            }
            next_id -= 1

    def _apply_storage_view(self) -> None:
        """Project the ``storage`` class into the node vocabulary the engine reads (:mod:`._storage_projection`);
        the view is kept as :attr:`storage_view`."""
        from flextool.engine.input._storage_projection import apply_storage_view

        apply_storage_view(self)

    #: The unit__inputNode parameters a hidden ``startup_only`` arc keeps (read through :meth:`startup_arcs` and
    #: ``params._direct.p_startup_energy_from_source``).
    STARTUP_ARC_PARAMETERS: tuple[str, ...] = ("startup_input_method", "startup_energy")

    def _hide_startup_only_arcs(self) -> None:
        """Hide the ``unit__inputNode`` arcs whose ``startup_input_method`` is ``startup_only``.

        Such an arc is not an arc of the model: the unit only takes start-up energy from the node, through the
        units started.  Like an entity switched off by an entity alternative, it is dropped from the entity list and
        from every parameter value of the class, so no arc consumer (process topology, method fork, conversion,
        capacity, input shares, ramps, profiles, user constraints, reserves) sees it.  Its ``startup_input_method`` /
        ``startup_energy`` values stay (:data:`STARTUP_ARC_PARAMETERS`), with the arc's (unit, node) kept in
        ``_hidden_elements`` so their frames name the unit and the node (:meth:`_entity_dim_values`).
        :meth:`startup_arcs` lists every arc with a start-up role (``startup_and_input`` arcs stay ordinary arcs).
        """
        self._hidden_elements: dict[tuple[int, str], list[str]] = {}
        self._hidden_by_id: dict[int, list[str]] = {}
        self._startup_arcs: list[tuple[str, str, str]] = []
        cls_id = self._class_name_to_id.get("unit__inputNode")
        if cls_id is None:
            return
        pdef = self._pdef_by_class_name.get((cls_id, "startup_input_method"))
        if pdef is None:
            return
        default = pdef["default_value"]
        explicit = {eid: v for eid, v in self._param_rows.get((cls_id, pdef["id"]), [])}
        hidden: set[int] = set()
        for eid, name, elements in self._entities_by_class.get(cls_id, []):
            method = explicit.get(eid, default)
            if method not in ("startup_and_input", "startup_only") or not elements or len(elements) != 2:
                continue
            self._startup_arcs.append((elements[0], elements[1], str(method)))
            if method == "startup_only":
                hidden.add(eid)
                self._hidden_elements[(cls_id, name)] = list(elements)
                self._hidden_by_id[eid] = list(elements)
        self._startup_arcs.sort()
        if not hidden:
            return
        self._entities_by_class[cls_id] = [row for row in self._entities_by_class[cls_id] if row[0] not in hidden]
        keep = {self._pdef_by_class_name[(cls_id, n)]["id"] for n in self.STARTUP_ARC_PARAMETERS
                if (cls_id, n) in self._pdef_by_class_name}
        for (cls_id_key, pdef_id_key), rows in list(self._param_rows.items()):
            if cls_id_key != cls_id or pdef_id_key in keep:
                continue
            filtered = [r for r in rows if r[0] not in hidden]
            if filtered:
                self._param_rows[(cls_id_key, pdef_id_key)] = filtered
            else:
                del self._param_rows[(cls_id_key, pdef_id_key)]

    def startup_arcs(self) -> pl.DataFrame:
        """``(unit, node, method)`` (Utf8) of the ``unit__inputNode`` arcs whose ``startup_input_method`` is
        ``startup_and_input`` or ``startup_only``, sorted; the ``startup_only`` arcs are hidden from
        :meth:`entities` and :meth:`parameter` (:meth:`_hide_startup_only_arcs`)."""
        rows = getattr(self, "_startup_arcs", [])
        return pl.DataFrame({"unit": [r[0] for r in rows], "node": [r[1] for r in rows],
                             "method": [r[2] for r in rows]},
                            schema={"unit": pl.Utf8, "node": pl.Utf8, "method": pl.Utf8})

    # ------------------------------------------------------------------
    # Public diagnostics

    @property
    def db_url(self) -> str:
        return self._db_url

    @property
    def scenario(self) -> str:
        return self._scenario

    def __repr__(self) -> str:
        return f"SpineDbReader(db_url={self._db_url!r}, scenario={self._scenario!r})"

    # ------------------------------------------------------------------
    # Solves FlexTool makes from another solve (the realization solve, the solves of a 2-D period map)

    #: The ``solve`` parameters the engine-automatic realization solve ``<solve>__realized_dispatch`` does NOT take
    #: from its parent (:func:`_orchestration._guards._spawn_realized_dispatch_siblings`): it is a deterministic,
    #: fixed-capacity, monolithic dispatch over the parent's realized window, so it cannot invest, branch,
    #: decompose, contain solves or spawn a realization solve of its own.  Every other parameter row of the parent
    #: is copied (the realized window ``realized_periods``, the timesets, ``years_represented``, ``solve_mode``,
    #: ``new_stepduration``, the solver, ``scaling``, ...).
    #:
    #: The SolveConfig half of the same rule is ``_solve_config.REALIZATION_SOLVE_DROPS`` (in SolveConfig field
    #: names); the two are pinned against each other by ``tests/engine/test_realized_dispatch_coherence.py``.
    REALIZATION_SOLVE_DROPPED_PARAMS: tuple[str, ...] = (
        "invest_periods",
        "realized_invest_periods",
        "plans_to_lower_solve_periods",
        "stochastic_branches",
        "invest_solve_branching_method",
        "decomposition",
        "benders_max_iter",
        "benders_tolerance",
        "benders_in_out_weight",
        "contains_solves",
        "dispatch_realization_method",
        # Never run (item 236); SolveConfig does not copy it either.
        "solver_precommand",
    )

    def register_derived_solve(
        self,
        parent_name: str,
        new_name: str,
        *,
        drop: Iterable[str] = (),
        replace: "dict[str, Any] | None" = None,
    ) -> None:
        """Register *new_name* as a ``solve`` entity whose parameter values are those of *parent_name*.

        A solve FlexTool makes from another one (the realization solve, a solve of a 2-D period map) must be a
        real solve for the per-solve override chain (:func:`_solve_in_spine` -> ``True``): the reader-side
        lookups filter by the active solve's name, and a name that is not a ``solve`` entity reads nothing (the
        synthetic ``<base>_<anchor>`` fallback covers only the period lists).

        Every ``solve`` parameter row of the parent is deep-copied under a fresh entity id, except the
        parameters in *drop* (no row) and in *replace* (``{parameter: parsed value}``; ``None`` = no row).
        The caches touched: ``_entities_by_class[solve_cls]`` (so :meth:`entities` lists it),
        ``_entity_by_id`` (the fresh id maps back to *new_name*, so value-join / unroll paths name it) and
        ``_param_rows``.  Idempotent: a second call for a registered name is a no-op.  Raises
        :class:`FlexToolConfigError` when the ``solve`` class, *parent_name* or a parameter of *drop* /
        *replace* is absent.
        """
        solve_cls = self._class_name_to_id.get("solve")
        if solve_cls is None:
            raise FlexToolConfigError(
                "register_derived_solve: no 'solve' entity class in the DB."
            )
        replace = dict(replace or {})
        drop = set(drop)
        pdef_ids: dict[str, int] = {}
        for (cls_id, name), pdef in self._pdef_by_class_name.items():
            if cls_id == solve_cls:
                pdef_ids[name] = pdef["id"]
        unknown = sorted((drop | set(replace)) - set(pdef_ids))
        if unknown:
            raise FlexToolConfigError(
                f"register_derived_solve: no 'solve' parameter {unknown} in the DB."
            )
        ents = self._entities_by_class.get(solve_cls, [])
        parent_eid: int | None = None
        for eid, name, _elems in ents:
            if name == new_name:
                return  # already registered — idempotent no-op
            if name == parent_name:
                parent_eid = eid
        if parent_eid is None:
            raise FlexToolConfigError(
                f"register_derived_solve: parent solve {parent_name!r} "
                f"not found in the 'solve' entity class."
            )
        self._forget_class_frames(solve_cls)
        # Fresh, deterministic entity id (never collides with an existing).
        new_eid = max(self._entity_by_id) + 1
        self._entities_by_class[solve_cls].append((new_eid, new_name, None))
        self._entity_by_id[new_eid] = (solve_cls, new_name)
        for pname, pdef_id in pdef_ids.items():
            if pname in drop:
                continue
            key = (solve_cls, pdef_id)
            if pname in replace:
                if replace[pname] is not None:
                    self._param_rows.setdefault(key, []).append((new_eid, replace[pname]))
                continue
            for eid, val in self._param_rows.get(key, []):
                if eid == parent_eid:
                    self._param_rows[key].append((new_eid, copy.deepcopy(val)))
                    break

    def remove_solve_values(self, solve_name: str, parameters: Iterable[str]) -> None:
        """Remove the values of *parameters* of the ``solve`` entity *solve_name* from the reader.

        Used for a solve whose 2-D period maps FlexTool has split into solves of their own: the solve itself
        does not run, and its 2-D rows would put a map next to the split solves' period arrays in one
        parameter frame."""
        solve_cls = self._class_name_to_id.get("solve")
        if solve_cls is None:
            return
        self._forget_class_frames(solve_cls)
        eids = {eid for eid, name, _elems in self._entities_by_class.get(solve_cls, []) if name == solve_name}
        for pname in parameters:
            pdef = self._pdef_by_class_name.get((solve_cls, pname))
            if pdef is None:
                continue
            key = (solve_cls, pdef["id"])
            rows = [r for r in self._param_rows.get(key, []) if r[0] not in eids]
            if rows:
                self._param_rows[key] = rows
            else:
                self._param_rows.pop(key, None)

    # ------------------------------------------------------------------
    # Entity columns: ``[name]`` for 0-dim classes; one column per dim
    # (named after the dim class) for n-dim relationships.  Repeated
    # dim classes get a 1-based suffix.

    def _entity_columns(self, class_id: int) -> list[str]:
        """Resolve the column names for the given class's entity frame.

        For 0-dim classes returns ``["name"]``.  For n-dim relationships
        returns the dim-class names, with repeats disambiguated by a
        ``_N`` suffix (e.g. ``connection__node__node`` →
        ``["connection", "node_1", "node_2"]``).
        """
        dims = self._class_dim_names.get(class_id)
        if dims is None:
            return ["name"]
        # Disambiguate duplicates.
        seen: dict[str, int] = defaultdict(int)
        cols: list[str] = []
        # First pass: count occurrences.
        counts: dict[str, int] = defaultdict(int)
        for d in dims:
            counts[d] += 1
        # Second pass: emit, suffixing only those with multiplicity > 1.
        for d in dims:
            if counts[d] > 1:
                seen[d] += 1
                cols.append(f"{d}_{seen[d]}")
            else:
                cols.append(d)
        return cols

    # ------------------------------------------------------------------
    # InputSource Protocol — entities

    def entities(self, entity_class: str) -> pl.DataFrame:
        cls_id = self._class_name_to_id.get(entity_class)
        if cls_id is None:
            # Unknown class — empty frame with a sensible schema.
            return pl.DataFrame(schema={"name": pl.Utf8})
        cols = self._entity_columns(cls_id)
        rows = self._entities_by_class.get(cls_id, [])
        if not rows:
            return pl.DataFrame(schema={c: pl.Utf8 for c in cols})
        if len(cols) == 1:
            frame = (
                pl.DataFrame({cols[0]: [name for _, name, _ in rows]},
                             schema={cols[0]: pl.Utf8})
                .sort(cols)
            )
            return self._maybe_cast_frame(
                frame,
                entity_class=entity_class,
                parameter_name=None,
            )
        # Multi-dim: split element_name_list into N columns.
        data: dict[str, list[str]] = {c: [] for c in cols}
        for _, _ent_name, elements in rows:
            if elements is None or len(elements) != len(cols):
                # Defensive: skip malformed rows rather than crash.
                continue
            for c, v in zip(cols, elements):
                data[c].append(v)
        schema = {c: pl.Utf8 for c in cols}
        frame = pl.DataFrame(data, schema=schema).sort(cols)
        return self._maybe_cast_frame(
            frame,
            entity_class=entity_class,
            parameter_name=None,
        )

    # ------------------------------------------------------------------
    # InputSource Protocol — parameter

    def parameter_default(self, entity_class: str, parameter_name: str) -> Any:
        cls_id = self._class_name_to_id.get(entity_class)
        if cls_id is None:
            return None
        pdef = self._pdef_by_class_name.get((cls_id, parameter_name))
        if pdef is None:
            return None
        return pdef["default_value"]

    # ------------------------------------------------------------------
    # Raw per-level index_name labels for a parameter.
    #
    # Used by :func:`flextool.engine.input._param_shapes.resolve_param_shape`
    # to validate the parameter's shape against an explicit allow-list
    # (per the user's directive "read from database the dimensionality
    # of the parameter" + "read the dimension index label from the
    # database").
    #
    # Returns the list of raw ``Map.index_name`` labels per nesting
    # depth: empty list for scalars; one entry per Map level for
    # n-dim Maps.  Labels are returned exactly as the DB authored them
    # (no normalisation, no canonical default substitution) so the
    # caller can detect "wrong index_name" and raise loudly.
    #
    # ``TimeSeries`` / ``Array`` collapse to a single canonical label
    # (``"time"`` / ``""`` respectively) — neither is valid for the
    # registry-routed parameters today, but rejecting them with an
    # accurate label is better than silently treating them as a Map.
    def parameter_shape_info(self, entity_class: str,
                              parameter_name: str) -> "list[str | None]":
        cls_id = self._class_name_to_id.get(entity_class)
        if cls_id is None:
            raise KeyError(f"unknown entity_class {entity_class!r}")
        pdef = self._pdef_by_class_name.get((cls_id, parameter_name))
        if pdef is None:
            raise KeyError(
                f"unknown parameter ({entity_class!r}, {parameter_name!r})"
            )
        rows = self._param_rows.get((cls_id, pdef["id"]), [])

        # Spec fix_map_reading.md §3.2 — for PERIOD_TIME_PARAMS keys return
        # the canonical-order union of the per-row classified axes
        # (``["period"]`` / ``["time"]`` / ``["period", "time"]``) via the
        # shared classifier, so the resolver sees every row's semantics
        # rather than just the deepest row's raw label.  Falls back to the
        # legacy deepest-wins path when classification is not possible
        # (no enums + silent labels, etc.).
        if self._period_time_placement(entity_class, parameter_name, rows):
            non_null = [(eid, v) for eid, v in rows if v is not None]
            if non_null:
                rows_axes = self._classify_pt_rows(
                    non_null, entity_class, parameter_name,
                )
                if rows_axes is not None:
                    union: list[str | None] = []
                    if any("period" in path for path in rows_axes):
                        union.append("period")
                    if any("time" in path for path in rows_axes):
                        union.append("time")
                    return union

        # Probe the deepest-nested row to capture the widest schema.
        # Spine schema invariant: all rows for a parameter under a
        # scenario share the same shape, but we're defensive in case
        # a fixture mixes shapes (the resolver caller will raise on
        # ambiguity downstream).
        deepest: list[str | None] = []
        for _eid, v in rows:
            cand = self._index_name_path(v)
            if len(cand) > len(deepest):
                deepest = cand
        if deepest:
            return deepest
        # No explicit rows — inspect the parameter's default_value (the
        # schema default may itself be a Map).  Otherwise treat as
        # scalar (depth 0).
        default = pdef["default_value"]
        if default is not None:
            return self._index_name_path(default)
        return []

    def parameter_shape_variants(self, entity_class: str,
                                  parameter_name: str,
                                  ) -> "set[tuple[str, ...]]":
        """Return the distinct per-row classified axis paths for a
        PERIOD_TIME_PARAMS parameter (spec fix_map_reading.md §3.2).

        Each element is a tuple of canonical axis labels
        (``("period",)`` / ``("time",)`` / ``("period", "time")`` /
        ``()`` for scalar).  Returns an empty set for parameters that are
        not PERIOD_TIME_PARAMS keys, or when classification is not
        possible (no enums + silent labels) — in both cases the resolver
        falls back to its combined-shape allow-list check.
        """
        cls_id = self._class_name_to_id.get(entity_class)
        if cls_id is None:
            raise KeyError(f"unknown entity_class {entity_class!r}")
        pdef = self._pdef_by_class_name.get((cls_id, parameter_name))
        if pdef is None:
            raise KeyError(
                f"unknown parameter ({entity_class!r}, {parameter_name!r})"
            )
        rows = self._param_rows.get((cls_id, pdef["id"]), [])
        if not self._period_time_placement(entity_class, parameter_name, rows):
            return set()
        non_null = [(eid, v) for eid, v in rows if v is not None]
        if not non_null:
            # No explicit rows — the parameter resolves from its default.
            default = pdef["default_value"]
            if default is None:
                return set()
            axes = self._classify_pt_path(
                default,
                entity_class=entity_class,
                entity_name="<default>",
                parameter_name=parameter_name,
            )
            if any(a is None for a in axes):
                return set()
            return {tuple("time" if a == "t" else "period" for a in axes)}
        rows_axes = self._classify_pt_rows(
            non_null, entity_class, parameter_name,
        )
        if rows_axes is None:
            return set()
        return set(rows_axes)

    def parameter_index_label_paths(self, entity_class: str,
                                    parameter_name: str) -> "set[tuple[str | None, ...]]":
        """The distinct raw ``index_name`` paths of the parameter's explicit values (the default's when it
        has none); ``()`` for a scalar.  Walks the raw labels only, so it never raises on a label the
        period / time classifier rejects (e.g. ``branch`` of a stochastic-time map)."""
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        rows = self._param_rows.get((cls_id, pdef["id"]), [])
        values = [v for _eid, v in rows if v is not None]
        if not values and pdef["default_value"] is not None:
            values = [pdef["default_value"]]
        return {tuple(self._index_name_path(v)) for v in values}

    def parameter_entity_label_paths(self, entity_class: str, parameter_name: str,
                                     ) -> "dict[tuple[str, ...], tuple[str | None, ...]]":
        """The raw ``index_name`` path of each entity's explicit value (entity = its class-dim value tuple,
        ``(name,)`` for a 0-dim class); ``()`` for a scalar.  Like :meth:`parameter_index_label_paths` it walks
        the raw labels only, so it never raises on a label the period / time classifier rejects; it tells the
        resolver which entities author a stochastic-time (depth 3) value."""
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        dims_of = self._dims_by_entity_id(cls_id)
        out: dict[tuple[str, ...], tuple[str | None, ...]] = {}
        for eid, v in self._param_rows.get((cls_id, pdef["id"]), []):
            if v is None or eid not in dims_of:
                continue
            out[dims_of[eid]] = tuple(self._index_name_path(v))
        return out

    def _dims_by_entity_id(self, cls_id: int) -> dict[int, tuple[str, ...]]:
        """Entity id -> its class-dim value tuple (``(name,)`` for a 0-dim class), the hidden ``startup_only`` arcs
        included (their start-up values are kept, :meth:`_hide_startup_only_arcs`)."""
        dims_of = {eid: tuple(elements) if elements else (name,)
                   for eid, name, elements in self._entities_by_class.get(cls_id, [])}
        for eid, elements in getattr(self, "_hidden_by_id", {}).items():
            if self._entity_by_id[eid][0] == cls_id:
                dims_of[eid] = tuple(elements)
        return dims_of

    def _period_time_placement(self, entity_class: str, parameter_name: str,
                               rows: "list[tuple[int, Any]]") -> bool:
        """Whether the rows of ``entity_class.parameter_name`` are placed by the period / time classifier: a
        :data:`._param_shapes.PERIOD_TIME_PARAMS` key, unless it is a :data:`._param_shapes.LADDER_PARAMS` key whose
        rows are all ladders (a tier level named ``tier``; read positionally like the commodity ladders).  Ladder
        and period / time rows of one parameter cannot share a frame: the fee reader reads each kind on its own view
        (:func:`._param_shapes.resolve_ladder_param`), so meeting both here raises."""
        from flextool.engine.input._param_shapes import LADDER_PARAMS, PERIOD_TIME_PARAMS, is_ladder_path
        key = (entity_class, parameter_name)
        if key not in PERIOD_TIME_PARAMS:
            return False
        if key not in LADDER_PARAMS:
            return True
        ladder = [is_ladder_path(tuple(self._index_name_path(v))) for _eid, v in rows if v is not None]
        if not any(ladder):
            return True
        if all(ladder):
            return False
        raise FlexToolConfigError(
            f"{entity_class}.{parameter_name}: internal error -- fee ladders and period / time values read in one "
            "frame; read the parameter through resolve_ladder_param.")

    def _forget_class_frames(self, cls_id: int) -> None:
        """Drop the memoised parameter frames of class *cls_id* (its entities or values are about to change)."""
        for key in [k for k in self._frame_memo if k[1] == cls_id]:
            del self._frame_memo[key]
        for view in list(self._views):
            view._forget_class_frames(cls_id)

    def without_entities(self, entity_class: str, parameter_name: str,
                         entities: "Iterable[tuple[str, ...]]") -> "SpineDbReader":
        """A view of this reader in which ``entities`` (class-dim value tuples) have no value of
        ``entity_class.parameter_name``: a shallow copy whose value rows lack theirs for that one parameter.

        Every other cache is shared (they are not keyed on parameter rows); the two memos are fresh, as their
        values were built from the full rows.  The resolver reads a parameter whose stochastic-time entities
        come from the solve's emit through such a view (:func:`._param_shapes.resolve_param_shape`).
        """
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        drop = {tuple(e) for e in entities}
        dims_of = self._dims_by_entity_id(cls_id)
        key = (cls_id, pdef["id"])
        return self._view_with_rows(key, [(eid, v) for eid, v in self._param_rows.get(key, [])
                                          if dims_of.get(eid) not in drop])

    def outer_keys(self, entity_class: str, parameter_name: str,
                   entities: "Iterable[tuple[str, ...]]") -> "Iterator[tuple[list[tuple[str, ...]], list[str]]]":
        """``(entities, keys)`` for each distinct key list among the maps of *entities* (class-dim value tuples): the keys of
        the first level as text, straight from the values, with no frame.  One list exists at a time."""
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        dims_of, wanted = self._dims_by_entity_id(cls_id), set(entities)
        alike: "dict[Any, tuple[list[tuple[str, ...]], Any]]" = {}
        digest = last = None
        for eid, v in self._param_rows.get((cls_id, pdef["id"]), []):
            if dims_of.get(eid) in wanted:
                if last is None or not same_keys(v, last):
                    digest = keys_digest(v)
                alike.setdefault(digest, ([], v))[0].append(dims_of[eid])
                last = v
        return ((same, level_keys(v)) for same, v in alike.values())

    def with_index_names(self, entity_class: str, parameter_name: str,
                         names: "dict[tuple[str, ...], tuple[str, ...]]") -> "SpineDbReader":
        """A view of this reader in which the map of each entity of *names* (class-dim value tuples) has these index names,
        one per level; the maps of this reader keep theirs (:func:`._param_shapes._unnamed.named_view`)."""
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        dims_of = self._dims_by_entity_id(cls_id)
        key = (cls_id, pdef["id"])
        return self._view_with_rows(key, [(eid, renamed_levels(v, names[dims_of[eid]]) if dims_of.get(eid) in names else v)
                                          for eid, v in self._param_rows.get(key, [])])

    def _view_with_rows(self, key: "tuple[int, int]", rows: "list[tuple[int, Any]]") -> "SpineDbReader":
        """A shallow copy whose value rows of the (class id, definition id) *key* are *rows*, with memos of its own."""
        view = copy.copy(self)
        view._param_rows = defaultdict(list, self._param_rows)
        view._param_rows[key] = rows
        view._run_memo = {}
        view._frame_memo = {}
        view._views = weakref.WeakSet()
        self._views.add(view)
        return view

    def run_memo(self, key: tuple, factory: Callable[[], Any]) -> Any:
        """``factory()``, memoised on the reader for its lifetime under ``key``.

        For values derived from this reader's parameter data that do not depend on the solve, so that
        callers running in every roll of a run (one reader serves every roll) compute them once.  The
        caller guarantees that the value is solve-agnostic (e.g. it classifies silent Map labels against
        the cascade-wide axis vocabulary, not a solve's ``dt``).
        """
        if key not in self._run_memo:
            self._run_memo[key] = factory()
        return self._run_memo[key]

    @staticmethod
    def _index_name_path(v: Any) -> "list[str | None]":
        """Walk *v*'s nesting and return raw ``Map.index_name`` labels
        per depth level.  Used by :meth:`parameter_shape_info`.

        Differs from :meth:`_discover_index_cols` in that it returns
        the raw DB labels (``None`` / empty when unset) instead of the
        canonical defaults — that's the whole point of the shape
        resolver path.
        """
        from spinedb_api.parameter_value import (
            Map, TimeSeries, Array,
        )
        out: list[str | None] = []
        cur = v
        while True:
            if isinstance(cur, Map):
                out.append(cur.index_name if cur.index_name else None)
                if len(cur.values) == 0:
                    break
                cur = first_branch(cur)
                continue
            if isinstance(cur, TimeSeries):
                out.append("time")
                break
            if isinstance(cur, Array):
                out.append("")
                break
            break
        return out

    def parameter_explicit(self, entity_class: str,
                             parameter_name: str) -> pl.DataFrame:
        """Like :meth:`parameter` but suppresses default-broadcast rows.

        Returns ONLY entities that have a row in the parameter_value
        table for the active scenario — i.e. an explicit override.  The
        Spine schema default never appears.

        Useful for helpers that mirror flextool's preprocessing
        ``p_unit.get(name, None)`` semantic, where "absent" must remain
        distinguishable from "present with the default value".
        """
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        key = ("explicit", cls_id, pdef["id"], None)
        hit = self._frame_memo.get(key)
        if hit is None:
            hit = self._frame_memo[key] = self._explicit_frame(cls_id, pdef, entity_class, parameter_name)
        return hit

    def _explicit_frame(self, cls_id: int, pdef: dict, entity_class: str, parameter_name: str) -> pl.DataFrame:
        """The :meth:`parameter_explicit` frame (not memoised)."""
        ent_cols = self._entity_columns(cls_id)
        rows = self._param_rows.get((cls_id, pdef["id"]), [])
        columns, index_cols, leaf_dtype = self._unroll_rows(
            rows, ent_cols, parameter_name, entity_class=entity_class,
        )
        if not columns or not columns["value"]:
            schema_in = {c: pl.Utf8 for c in ent_cols}
            for ic in index_cols:
                schema_in[ic] = pl.Utf8
            schema_in["value"] = leaf_dtype or pl.Float64
            return self._maybe_cast_frame(
                pl.DataFrame(schema=schema_in),
                entity_class=entity_class,
                parameter_name=parameter_name,
            )
        overrides = {"value": leaf_dtype} if leaf_dtype is not None else None
        # ``strict=False`` preserves the tolerance of the pre-columnar
        # ``pl.DataFrame(list_of_dicts)`` constructor for heterogeneous
        # Map-index columns (e.g. solve.invest_periods with mixed
        # String / Int64 indexes across entities).
        frame = self._finalize(
            pl.DataFrame(columns, schema_overrides=overrides, strict=False).lazy(),
            ent_cols + index_cols,
        )
        return self._maybe_cast_frame(
            frame,
            entity_class=entity_class,
            parameter_name=parameter_name,
        )

    def parameter(self, entity_class: str, parameter_name: str) -> pl.DataFrame:
        return self._memo_frame("parameter", entity_class, parameter_name)

    def parameter_in_map_order(self, entity_class: str, parameter_name: str) -> pl.DataFrame:
        """:meth:`parameter` with each entity's rows in the order of its own value (the keys of a Map, the items of
        an Array) instead of sorted by the index columns.  An ordered index (the steps of a timeline, the periods
        of a solve's map) is a list: its labels need not sort as text in that order (``t9`` before ``t10``)."""
        return self._memo_frame("map_order", entity_class, parameter_name)

    def parameter_for_entities(self, entity_class: str, parameter_name: str,
                               entity_names: Iterable[str]) -> pl.DataFrame:
        """:meth:`parameter` restricted to the entities named in
        *entity_names*: only their values are unrolled, so a few small
        values of a parameter whose other entities hold long time series
        cost a few small unrolls, not the whole table.

        The frame is built from the named entities' rows alone, so its
        index columns are discovered from those rows only (the same frame
        :meth:`parameter` returns when no other entity has a value).
        """
        return self._memo_frame("entities", entity_class, parameter_name, frozenset(entity_names))

    def _memo_frame(self, kind: str, entity_class: str, parameter_name: str,
                    names: "frozenset[str] | None" = None) -> pl.DataFrame:
        """The frame of :meth:`parameter` (*kind* ``"parameter"``), :meth:`parameter_in_map_order`
        (``"map_order"``) or :meth:`parameter_for_entities` (``"entities"``, *names*), memoised in
        ``_frame_memo`` (see ``__init__``)."""
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        key = (kind, cls_id, pdef["id"], names)
        hit = self._frame_memo.get(key)
        if hit is not None:
            return hit
        rows = self._param_rows.get((cls_id, pdef["id"]), [])
        if names is not None:
            rows = [r for r in rows if self._entity_by_id[r[0]][1] in names]
        frame = self._parameter_frame(cls_id, pdef, rows, entity_class, parameter_name,
                                      entity_names=names, map_order=kind == "map_order")
        self._frame_memo[key] = frame
        return frame

    def _class_and_pdef(self, entity_class: str,
                        parameter_name: str) -> tuple[int, dict]:
        cls_id = self._class_name_to_id.get(entity_class)
        if cls_id is None:
            raise KeyError(f"unknown entity_class {entity_class!r}")
        pdef = self._pdef_by_class_name.get((cls_id, parameter_name))
        if pdef is None:
            raise KeyError(
                f"unknown parameter ({entity_class!r}, {parameter_name!r})"
            )
        return cls_id, pdef

    def _parameter_frame(self, cls_id: int, pdef: dict,
                         rows: list[tuple[int, Any]], entity_class: str,
                         parameter_name: str, *,
                         entity_names: "frozenset[str] | None" = None,
                         map_order: bool = False,
                         ) -> pl.DataFrame:
        """Assemble the :meth:`parameter` frame from *rows*; a scalar
        default is broadcast over the class's entities, or over
        *entity_names* only when given.  With *map_order* an indexed
        value keeps its own order (:meth:`parameter_in_map_order`)."""
        ent_cols = self._entity_columns(cls_id)
        default = pdef["default_value"]

        # Step 1 — unroll each row into per-column lists.  The shape
        # depends on the value's runtime type (scalar / Map / TimeSeries
        # / Array).  We don't know up-front whether the parameter is
        # "scalar across all rows"; we infer per-row.
        columns, index_cols, leaf_dtype = self._unroll_rows(
            rows, ent_cols, parameter_name, entity_class=entity_class,
        )

        # Step 2 — assemble the per-parameter LazyFrame.  Empty rows
        # collapse to a 0-row frame with the correct schema.
        if not columns or not columns["value"]:
            schema_in = {c: pl.Utf8 for c in ent_cols}
            for ic in index_cols:
                schema_in[ic] = pl.Utf8
            schema_in["value"] = leaf_dtype or pl.Float64
            v_lf = pl.DataFrame(schema=schema_in).lazy()
        else:
            overrides = {"value": leaf_dtype} if leaf_dtype is not None else None
            # ``strict=False`` preserves pre-columnar tolerance of mixed
            # Map-index types (see ``parameter_explicit``).
            v_lf = pl.DataFrame(
                columns, schema_overrides=overrides, strict=False,
            ).lazy()

        # Step 3 — apply the §4.5 default policy lazily.
        index_sort = ent_cols if map_order else ent_cols + index_cols
        if default is None:
            # None-skip: return rows as-is.
            frame = self._finalize(v_lf, index_sort, maintain_order=map_order)
            return self._maybe_cast_frame(
                frame,
                entity_class=entity_class,
                parameter_name=parameter_name,
            )

        if not index_cols:
            # Scalar-default + scalar-parameter → broadcast.  Build the
            # entities frame from the raw cache (not via self.entities())
            # so the join keys stay Utf8 — casting happens once at the
            # end against the joined frame.
            E = self._entities_frame_raw(cls_id, ent_cols,
                                         names=entity_names).lazy()
            joined = (E.join(v_lf, on=ent_cols, how="left")
                       .with_columns(pl.col("value").fill_null(default)))
            frame = self._finalize(joined, ent_cols)
            return self._maybe_cast_frame(
                frame,
                entity_class=entity_class,
                parameter_name=parameter_name,
            )

        # Scalar-default + indexed-parameter → return overrides only;
        # the default is consumed via parameter_default() upstream.
        frame = self._finalize(v_lf, index_sort, maintain_order=map_order)
        return self._maybe_cast_frame(
            frame,
            entity_class=entity_class,
            parameter_name=parameter_name,
        )

    def _entities_frame_raw(
        self, cls_id: int, cols: list[str],
        names: "frozenset[str] | None" = None,
    ) -> pl.DataFrame:
        """Internal — build the raw Utf8 entities frame for *cls_id*
        without going through :meth:`entities` (which would cast).

        Used by :meth:`parameter` to keep the join keys Utf8 so the
        join is a String/String op (polars 1.40 won't auto-coerce
        Utf8↔Enum on join keys); the final frame is cast once before
        return.
        """
        rows = self._entities_by_class.get(cls_id, [])
        if names is not None:
            rows = [row for row in rows if row[1] in names]
        if not rows:
            return pl.DataFrame(schema={c: pl.Utf8 for c in cols})
        if len(cols) == 1:
            return (
                pl.DataFrame({cols[0]: [name for _, name, _ in rows]},
                             schema={cols[0]: pl.Utf8})
                .sort(cols)
            )
        data: dict[str, list[str]] = {c: [] for c in cols}
        for _, _ent_name, elements in rows:
            if elements is None or len(elements) != len(cols):
                continue
            for c, v in zip(cols, elements):
                data[c].append(v)
        return pl.DataFrame(
            data, schema={c: pl.Utf8 for c in cols},
        ).sort(cols)
