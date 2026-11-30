"""Production :class:`InputSource` implementation backed by SpineDB.

Wraps :class:`spinedb_api.DatabaseMapping`, applies a scenario filter
once at construction, and exposes per-(entity_class, parameter_name)
polars frames on demand.  See ``audit/db_direct_param_map.md §5`` for
the binding spec.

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
"""
from __future__ import annotations

import copy
import logging
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.spinedb_backend._axis_enums import (
    AxisContract,
    FlexDataIntegrityError,
    cast_against_contract,
    load_axis_contract,
)
from flextool.sqlite_url import sqlite_url_string

_LOGGER = logging.getLogger(__name__)

# Test seam (spec fix_map_reading.md §4 golden snapshot): when False, the
# per-row period/time placement (§3.1) is bypassed and PERIOD_TIME_PARAMS
# keys fall through to the legacy positional unroll.  Always True in
# production; the golden snapshot test flips it to capture the legacy
# baseline and assert the new path is byte-identical for single-shape /
# non-registry parameters.
_PERIOD_TIME_PLACEMENT_ENABLED = True

# Late imports of spinedb_api at construction time keep the import
# graph free of an unconditional dependency for users who only consume
# CSVs.


# ---------------------------------------------------------------------------
# Helpers


def _coerce_index(idx: Any) -> Any:
    """Coerce a single index into a Python type polars likes.

    ``Map.indexes`` returns ``numpy.str_`` (and equivalent numpy
    scalar types); polars happily accepts these but constructing a
    :class:`pl.DataFrame` mixed-source from them is more reliable when
    they're plain Python.  Datetimes (``numpy.datetime64`` from
    :class:`TimeSeries`) get returned to polars as-is — polars converts
    them on construction.
    """
    if isinstance(idx, np.str_):
        return str(idx)
    if isinstance(idx, np.generic):
        # numpy.float64 / int64 / bool_ → Python scalar.
        return idx.item()
    return idx


def _coerce_value(v: Any) -> Any:
    """Coerce a leaf value into a Python type with reasonable polars
    dtype inference.  Strings stay strings; numeric numpy scalars become
    Python floats / ints; booleans stay booleans; everything else
    passes through (polars will reject blob-like values via the schema
    check downstream).
    """
    if isinstance(v, np.str_):
        return str(v)
    if isinstance(v, np.generic):
        return v.item()
    return v


# Default canonical column names per spec §4.2.  Used when a `Map.index_name`
# is empty / generic.  Probed in order of nesting depth so the topmost
# (period) gets the first slot.
_DEFAULT_INDEX_NAMES = ("period", "tier", "branch", "t", "sub_index")
#: Index columns of a parameter whose levels are read under fixed names whatever the authored ``index_name`` (by
#: depth): the part-load curve's load level is the non-dim float column ``load`` (never an axis column, so a float
#: key is never cast or trimmed against an axis vocabulary); level 1 of a curve per period is ``period``.  The
#: authored names are checked first (``_param_shapes._label_path_problem``).
_FIXED_INDEX_COLS: dict[str, dict[int, tuple[str, ...]]] = {
    "piecewise_linear_efficiency": {1: ("load",), 2: ("period", "load")},
}


# ---------------------------------------------------------------------------
# SpineDbReader


class SpineDbReader:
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
        # Phase 2 cast-on-emit: when ``axis_enums`` is supplied, every
        # frame returned by entities / parameter / parameter_explicit is
        # cast against the contract before return.  ``None`` keeps the
        # pre-Phase-2 behaviour (Utf8 dim columns) so callers that
        # haven't opted in yet see no change.
        self._axis_enums = axis_enums
        # The contract is needed unconditionally now: even when callers
        # don't opt into the Phase-2 axis-enum cast on dim columns, the
        # value-column dtype contract (parameter_value_dtypes) still
        # applies so Map leaves can be normalised to Float64 / Utf8 /
        # Boolean regardless of how the cells were authored in Spine.
        if contract is None:
            contract = load_axis_contract()
        self._contract = contract
        # Dedupe the "keys hit neither vocabulary" classification WARNING
        # to one per (entity_class, parameter_name) (spec §3.1).
        self._pt_classify_warned: set[tuple[str, str]] = set()
        # Memo of :meth:`parameter_for_entities` frames requested with
        # ``cache=True``, keyed by (class, parameter, entity names).  The
        # caches below are immutable after construction for every class
        # but ``solve`` (``register_derived_solve``), which never asks for
        # a cached frame, so a memoised frame stays valid for the reader's
        # lifetime (one reader serves every roll of a run).
        self._entity_subset_memo: dict[
            tuple[str, str, frozenset[str]], pl.DataFrame
        ] = {}
        # Memo of :meth:`run_memo` (solve-agnostic derived values, same lifetime argument).
        self._run_memo: dict[tuple, Any] = {}

        # Build caches once.
        from spinedb_api import from_database
        from flextool.update_flextool.db_handle import open_database_mapping
        from spinedb_api.filters.scenario_filter import (
            apply_scenario_filter_to_subqueries,
        )

        with open_database_mapping(url) as db:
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
            for r in db.query(db.parameter_value_sq).all():
                v = from_database(r.value, r.type)
                self._param_rows[(r.entity_class_id, r.parameter_definition_id)] \
                    .append((r.entity_id, v))

            # entity_id → (class_id, name) for joining.
            self._entity_by_id: dict[int, tuple[int, str]] = {}
            for cls_id, ents in self._entities_by_class.items():
                for eid, name, _ in ents:
                    self._entity_by_id[eid] = (cls_id, name)

            # v56 Batch F — drop is_enabled="no" entities of the three
            # gated classes from the caches.  Mirrors
            # :meth:`flextool.spinedb_backend._backend.SpineDBBackend.
            # _disabled_entity_ids` so the cascade direct-param path
            # (``InputSource.entities`` / ``InputSource.parameter`` via
            # this reader) sees the same effective entity set as the
            # input_derivation Backend.
            _IS_ENABLED_CLASSES = (
                "constraint",
                "reserve__upDown__unit__node",
                "reserve__upDown__connection__node",
            )
            for gated_cls_name in _IS_ENABLED_CLASSES:
                gated_cls_id = self._class_name_to_id.get(gated_cls_name)
                if gated_cls_id is None:
                    continue
                is_enabled_pdef = self._pdef_by_class_name.get(
                    (gated_cls_id, "is_enabled"),
                )
                if is_enabled_pdef is None:
                    continue
                disabled_ids: set[int] = set()
                for eid, v in self._param_rows.get(
                    (gated_cls_id, is_enabled_pdef["id"]), [],
                ):
                    if v == "no":
                        disabled_ids.add(eid)
                if not disabled_ids:
                    continue
                # Drop disabled entities from the per-class entity list.
                self._entities_by_class[gated_cls_id] = [
                    row for row in self._entities_by_class[gated_cls_id]
                    if row[0] not in disabled_ids
                ]
                # Drop disabled entities from every parameter_value row
                # cache of the same class.  Walk every (cls_id, pdef_id)
                # key whose cls_id matches; rebuild the row list without
                # the disabled entries.
                for (cls_id_key, pdef_id_key), rows in list(
                    self._param_rows.items(),
                ):
                    if cls_id_key != gated_cls_id:
                        continue
                    filtered = [
                        r for r in rows if r[0] not in disabled_ids
                    ]
                    if filtered:
                        self._param_rows[(cls_id_key, pdef_id_key)] = (
                            filtered
                        )
                    else:
                        # Empty buckets behave the same as missing
                        # buckets for ``parameter()`` (it uses
                        # ``.get(..., [])``); keep the cache compact.
                        del self._param_rows[(cls_id_key, pdef_id_key)]
                # Drop disabled entries from the entity_id → (cls, name)
                # map so downstream joiners can't accidentally re-emit
                # them.
                for did in disabled_ids:
                    self._entity_by_id.pop(did, None)

            self._hide_startup_only_arcs()
            self._apply_storage_view()

    def _apply_storage_view(self) -> None:
        """Project the ``storage`` class into the node vocabulary the engine reads (:mod:`._storage_view`).

        The node gets ``node_type`` storage and, under its node names (:data:`~._storage_view.NODE_PARAMETERS`), the
        storage's parameter definitions (their defaults; :data:`~._storage_view.EXPLICIT_ONLY` without one) and value
        rows; ``storage__profile`` becomes the class ``node__profile`` and ``group__storage`` the class
        ``group__storage_node``; each storage's state node is the class ``storage__state_node`` and its internal
        entities ``storage__internal_entity`` (read by the outputs).  The view is kept as :attr:`storage_view`.  A database without the class (no
        storages) gets an empty view.
        """
        from flextool.engine.input._storage_view import (
            EXPLICIT_ONLY, GROUP_STORAGE_NODE, NODE_PARAMETERS, PROFILE_CLASS, STORAGE_INTERNAL_ENTITY,
            STORAGE_STATE_NODE, StorageView, build_storage_view,
        )

        sid = self._class_name_to_id.get("storage")
        nid = self._class_name_to_id.get("node")
        if sid is None or nid is None:
            self.storage_view = StorageView()
            return
        ids = {"entity": max(self._entity_by_id, default=0), "pdef": max(
            (p["id"] for p in self._pdef_by_class_name.values()), default=0),
            "class": max(self._class_id_to_name, default=0)}

        def next_id(kind: str) -> int:
            ids[kind] += 1
            return ids[kind]

        def explicit(cls_id: int, name: str) -> dict[int, Any]:
            pdef = self._pdef_by_class_name.get((cls_id, name))
            return {} if pdef is None else dict(self._param_rows.get((cls_id, pdef["id"]), []))

        def default(cls_id: int, name: str):
            pdef = self._pdef_by_class_name.get((cls_id, name))
            return None if pdef is None else pdef["default_value"]

        def rows_of(cls_name: str) -> list[tuple[int, str, list[str] | None]]:
            cid = self._class_name_to_id.get(cls_name)
            return [] if cid is None else self._entities_by_class.get(cid, [])

        storage_name = {eid: name for eid, name, _ in self._entities_by_class.get(sid, [])}
        node_eid = {name: eid for eid, name, _ in self._entities_by_class.get(nid, [])}
        node_type_default = default(nid, "node_type") or "balance"
        node_types = {name: str(node_type_default) for name in node_eid}
        node_types.update({self._entity_by_id[eid][1]: str(v) for eid, v in explicit(nid, "node_type").items()
                           if eid in self._entity_by_id})
        method_default = default(sid, "storage_method")
        methods = {name: str(method_default) for name in storage_name.values() if method_default is not None}
        methods.update({storage_name[eid]: str(v) for eid, v in explicit(sid, "storage_method").items()
                        if eid in storage_name})
        view = build_storage_view(
            storages=storage_name.values(),
            links=[tuple(el) for _, _, el in rows_of("storage__node") if el],
            methods=methods, node_types=node_types,
            unit_sizes={storage_name[eid]: v for eid, v in explicit(sid, "unit_size_energy").items()
                        if eid in storage_name},
            label_paths={pname: {storage_name[eid]: tuple(self._index_name_path(v))
                                 for eid, v in self._param_rows.get((sid, pdef["id"]), []) if eid in storage_name}
                         for (cls_key, pname), pdef in self._pdef_by_class_name.items() if cls_key == sid},
            warn=False)
        self.storage_view = view
        node_of_eid = {eid: node_eid[view.node_of[name]] for eid, name in storage_name.items()
                       if name in view.node_of}
        # The storage parameters, on the node.
        for s_name, n_name in NODE_PARAMETERS.items():
            spdef = self._pdef_by_class_name.get((sid, s_name))
            if spdef is None:
                continue
            npdef_id = next_id("pdef")
            keep_default = n_name not in EXPLICIT_ONLY
            self._pdef_by_class_name[(nid, n_name)] = {
                "id": npdef_id, "name": n_name,
                "default_value": spdef["default_value"] if keep_default else None,
                "default_type": spdef["default_type"] if keep_default else None,
                "value_list_id": spdef["value_list_id"]}
            rows = [(node_of_eid[eid], v) for eid, v in self._param_rows.get((sid, spdef["id"]), [])
                    if eid in node_of_eid]
            if rows:
                self._param_rows[(nid, npdef_id)] = rows
        # node_type storage on the storages' nodes.
        tpdef = self._pdef_by_class_name.get((nid, "node_type"))
        if tpdef is not None and node_of_eid:
            storage_eids = set(node_of_eid.values())
            key = (nid, tpdef["id"])
            self._param_rows[key] = ([(eid, v) for eid, v in self._param_rows.get(key, [])
                                      if eid not in storage_eids]
                                     + [(eid, "storage") for eid in sorted(storage_eids)])
        # The profile links and the group memberships, as classes of their own.
        storage_of_name = {name: node for name, node in view.node_of.items()}
        for src, dst, dims in ((PROFILE_CLASS[0], PROFILE_CLASS[1], ["node", "profile"]),
                               ("group__storage", GROUP_STORAGE_NODE, ["group", "node"])):
            src_id = self._class_name_to_id.get(src)
            cid = next_id("class")
            self._class_name_to_id[dst] = cid
            self._class_id_to_name[cid] = dst
            self._class_dim_names[cid] = dims
            ents: list[tuple[int, str, list[str]]] = []
            eid_map: dict[int, int] = {}
            for eid, _name, el in ([] if src_id is None else self._entities_by_class.get(src_id, [])):
                if not el:
                    continue
                if src == PROFILE_CLASS[0]:
                    node = storage_of_name.get(el[0])
                    elements = None if node is None else [node, el[1]]
                else:
                    node = storage_of_name.get(el[1])
                    elements = None if node is None else [el[0], node]
                if elements is None:
                    continue
                new_eid = next_id("entity")
                ents.append((new_eid, "__".join(elements), elements))
                self._entity_by_id[new_eid] = (cid, "__".join(elements))
                eid_map[eid] = new_eid
            self._entities_by_class[cid] = ents
            if src_id is None:
                continue
            for (cls_key, name), spdef in list(self._pdef_by_class_name.items()):
                if cls_key != src_id:
                    continue
                npdef_id = next_id("pdef")
                self._pdef_by_class_name[(cid, name)] = {**spdef, "id": npdef_id}
                rows = [(eid_map[eid], v) for eid, v in self._param_rows.get((src_id, spdef["id"]), [])
                        if eid in eid_map]
                if rows:
                    self._param_rows[(cid, npdef_id)] = rows
        # The state node and the internal entities of each storage, for the outputs (classes of their own).
        for cls, dims, pairs in (
                (STORAGE_STATE_NODE, ["storage", "node"], sorted(view.state_node_of().items())),
                (STORAGE_INTERNAL_ENTITY, ["storage", "entity"],
                 [(name, e) for name, parts in sorted(view.internal_of.items()) for e in parts])):
            cid = next_id("class")
            self._class_name_to_id[cls] = cid
            self._class_id_to_name[cid] = cls
            self._class_dim_names[cid] = dims
            ents = []
            for elements in pairs:
                new_eid = next_id("entity")
                ents.append((new_eid, "__".join(elements), list(elements)))
                self._entity_by_id[new_eid] = (cid, "__".join(elements))
            self._entities_by_class[cid] = ents

    #: The unit__inputNode parameters a hidden ``startup_only`` arc keeps (read through :meth:`startup_arcs` and
    #: ``params._direct.p_startup_energy_from_source``).
    STARTUP_ARC_PARAMETERS: tuple[str, ...] = ("startup_input_method", "startup_energy")

    def _hide_startup_only_arcs(self) -> None:
        """Hide the ``unit__inputNode`` arcs whose ``startup_input_method`` is ``startup_only``.

        Such an arc is not an arc of the model: the unit only takes start-up energy from the node, through the
        units started.  Like an ``is_enabled = no`` entity, it is dropped from the entity list and from every
        parameter value of the class, so no arc consumer (process topology, method fork, conversion, capacity,
        input shares, ramps, profiles, user constraints, reserves) sees it.  Its ``startup_input_method`` /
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
        "fix_storage_periods",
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
    # Δ.17c — raw per-level index_name labels for a parameter.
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
        from flextool.engine.input._param_shapes import PERIOD_TIME_PARAMS
        if (entity_class, parameter_name) in PERIOD_TIME_PARAMS:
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
        from flextool.engine.input._param_shapes import PERIOD_TIME_PARAMS
        if (entity_class, parameter_name) not in PERIOD_TIME_PARAMS:
            return set()
        rows = self._param_rows.get((cls_id, pdef["id"]), [])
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

    def without_entities(self, entity_class: str, parameter_name: str,
                         entities: "Iterable[tuple[str, ...]]") -> "SpineDbReader":
        """A view of this reader in which ``entities`` (class-dim value tuples) have no value of
        ``entity_class.parameter_name``: a shallow copy whose value rows lack theirs for that one parameter.

        Every other cache is shared (they are not keyed on parameter rows); the two memos are fresh, as their
        frames were built from the full rows.  The resolver reads a parameter whose stochastic-time entities
        come from the solve's emit through such a view (:func:`._param_shapes.resolve_param_shape`).
        """
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        drop = {tuple(e) for e in entities}
        dims_of = self._dims_by_entity_id(cls_id)
        key = (cls_id, pdef["id"])
        view = copy.copy(self)
        view._param_rows = defaultdict(list, self._param_rows)
        view._param_rows[key] = [(eid, v) for eid, v in self._param_rows.get(key, [])
                                 if dims_of.get(eid) not in drop]
        view._run_memo = {}
        view._entity_subset_memo = {}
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
        canonical defaults — that's the whole point of the Δ.17c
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
                cur = cur.values[0]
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
        cls_id = self._class_name_to_id.get(entity_class)
        if cls_id is None:
            raise KeyError(f"unknown entity_class {entity_class!r}")
        pdef = self._pdef_by_class_name.get((cls_id, parameter_name))
        if pdef is None:
            raise KeyError(
                f"unknown parameter ({entity_class!r}, {parameter_name!r})"
            )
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
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        rows = self._param_rows.get((cls_id, pdef["id"]), [])
        return self._parameter_frame(cls_id, pdef, rows, entity_class,
                                     parameter_name)

    def parameter_for_entities(self, entity_class: str, parameter_name: str,
                               entity_names: Iterable[str], *,
                               cache: bool = False) -> pl.DataFrame:
        """:meth:`parameter` restricted to the entities named in
        *entity_names*: only their values are unrolled, so a few small
        values of a parameter whose other entities hold long time series
        cost a few small unrolls, not the whole table.

        The frame is built from the named entities' rows alone, so its
        index columns are discovered from those rows only (the same frame
        :meth:`parameter` returns when no other entity has a value).  With
        ``cache=True`` the frame is memoised on the reader for its
        lifetime: callers that ask for the same subset in every roll of a
        run (the profile cascade on the synthetic path) unroll it once.
        """
        names = frozenset(entity_names)
        key = (entity_class, parameter_name, names)
        if cache:
            hit = self._entity_subset_memo.get(key)
            if hit is not None:
                return hit
        cls_id, pdef = self._class_and_pdef(entity_class, parameter_name)
        rows = [r for r in self._param_rows.get((cls_id, pdef["id"]), [])
                if self._entity_by_id[r[0]][1] in names]
        frame = self._parameter_frame(cls_id, pdef, rows, entity_class,
                                      parameter_name, entity_names=names)
        if cache:
            self._entity_subset_memo[key] = frame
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
                         ) -> pl.DataFrame:
        """Assemble the :meth:`parameter` frame from *rows*; a scalar
        default is broadcast over the class's entities, or over
        *entity_names* only when given."""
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
            # Map-index types (see _spinedb_reader.py:415).
            v_lf = pl.DataFrame(
                columns, schema_overrides=overrides, strict=False,
            ).lazy()

        # Step 3 — apply the §4.5 default policy lazily.
        if default is None:
            # None-skip: return rows as-is.
            frame = self._finalize(v_lf, ent_cols + index_cols)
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
        frame = self._finalize(v_lf, ent_cols + index_cols)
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

    def _maybe_cast_frame(
        self,
        frame: pl.DataFrame,
        *,
        entity_class: str,
        parameter_name: str | None,
    ) -> pl.DataFrame:
        """Cast *frame* against the configured axis enums + contract.

        When the reader was constructed with ``axis_enums=None``
        (default), the frame passes through unchanged — pre-Phase-2
        back-compat.  When ``axis_enums`` is non-None, every dim
        column resolved via :meth:`AxisContract.column_to_axis` is
        cast strictly; a vocabulary miss raises
        :class:`FlexDataIntegrityError` with
        ``(parameter, entity_class, scenario)`` threaded as the
        origin breadcrumb.

        Phase 4 — for 0-dim entity frames whose single column is
        ``name``, cast that column against the axis whose source class
        is ``entity_class`` (looked up in the contract).  Without this
        hook the ``name`` column remains Utf8 and every downstream
        ``pl.col("name").alias("p")`` produces a Utf8 ``p`` that mixes
        SchemaError-fully with the Enum-typed cascade.
        """
        if self._axis_enums is None:
            return frame
        # Pre-cast: handle entity-class element columns.  For 0-dim
        # classes the single column is ``name``; for n-dim relationships
        # the columns are the dim-class names (``unit``, ``node``,
        # ``node_1``, ``node_2``, ``connection`` …).  Each such column
        # carries entities of its dim class, so we cast against the
        # axis whose source claims that class.
        if self._contract is not None:
            element_casts: list[pl.Expr] = []
            for col in frame.columns:
                if col == "name":
                    axis = self._axis_for_entity_class(entity_class)
                elif col == "value":
                    # ``value`` is data, never a dim column.
                    axis = None
                else:
                    # ``unit``, ``node``, ``connection``, … — element of
                    # a relationship class.  Strip a trailing ``_N``
                    # disambiguator (``node_1`` / ``node_2`` → ``node``).
                    base = col.rsplit("_", 1)[0] if (
                        "_" in col and col.rsplit("_", 1)[1].isdigit()
                    ) else col
                    axis = self._axis_for_entity_class(base)
                if axis is None:
                    continue
                target = self._axis_enums.get(axis.name)
                if target is None or frame.schema[col] == target:
                    continue
                # Polars' numeric → Enum cast interprets the source value
                # as a POSITIONAL INDEX into the enum's categories.  When
                # the source column is numeric (e.g. a Spine 1d_map with
                # numeric keys whose level was labelled "constraint" /
                # other axis-synonym name), casting to the matching axis
                # enum would silently produce category-by-position
                # tokens.  Skip the cast — numeric columns are never dim
                # columns under this contract.
                if frame.schema[col].is_numeric():
                    continue
                element_casts.append(
                    pl.col(col).cast(target, strict=False)
                )
            if element_casts:
                frame = frame.with_columns(element_casts)
        # Scenario-trim Map-inner-key noise.  When the reader is
        # bound to a scenario filter, the axis enums (e.g. ``d``
        # period) reflect only the scenario-active tokens.  Map
        # parameters may carry inner keys that exist in the broader
        # DB but were authored outside the active scenario — those
        # rows must be silently dropped so the strict cast below
        # succeeds.  Entity-reference columns
        # (source_type=="entity_class"/"entity_class_union") are
        # vocab-correct by construction (the backend pre-filtered
        # them), so any out-of-vocab token there is a true typo and
        # must still raise.
        if self._scenario is not None and self._contract is not None:
            drop_mask: pl.Series | None = None
            for col in frame.columns:
                axis = self._contract.column_to_axis(col)
                if axis is None or axis.source_type != "parameter_keys":
                    continue
                dtype = self._axis_enums.get(axis.name)
                if dtype is None:
                    continue
                if frame.schema[col].is_numeric():
                    continue
                vocab = set(dtype.categories.to_list())
                bad_rows = [
                    (v is not None and v != "" and v not in vocab)
                    for v in frame[col].to_list()
                ]
                if not any(bad_rows):
                    continue
                col_mask = pl.Series(bad_rows, dtype=pl.Boolean)
                drop_mask = (
                    col_mask if drop_mask is None else (drop_mask | col_mask)
                )
            if drop_mask is not None:
                frame = frame.filter(~drop_mask)
        origin = {
            "parameter": parameter_name,
            "entity": entity_class,
            "scenario": self._scenario,
        }
        return cast_against_contract(
            frame,
            contract=self._contract,
            axis_enums=self._axis_enums,
            origin=origin,
        )

    def _axis_for_entity_class(self, entity_class: str):
        """Return the contract axis whose source includes *entity_class*.

        Walks the contract's axes for ``source_type == "entity_class"``
        matching ``entity_class`` directly, or ``source_type ==
        "entity_class_union"`` whose list includes ``entity_class``.
        Returns the first matching :class:`AxisSpec`; ``None`` when no
        axis claims this class (synthetic classes, methods, etc.).

        When two axes claim the same class (e.g. ``node`` is sourced
        by both ``n`` directly AND by ``e`` (the entity union)), the
        single-class axis wins — its enum is narrower and more
        precise than the union.
        """
        if self._contract is None:
            return None
        single: object | None = None
        union: object | None = None
        for axis in self._contract.axes:
            if axis.source_type == "entity_class":
                if axis.source == entity_class:
                    single = axis
            elif axis.source_type == "entity_class_union":
                if entity_class in (axis.source or []):
                    if union is None:
                        union = axis
        return single if single is not None else union

    # ------------------------------------------------------------------
    # Unrolling the per-row blob into rectangular rows

    def _unroll_rows(
        self,
        rows: list[tuple[int, Any]],
        ent_cols: list[str],
        parameter_name: str,
        *,
        entity_class: str,
    ) -> tuple[dict[str, list], list[str], pl.DataType | None]:
        """Walk each (entity_id, parsed_value) pair and emit a columnar
        dict of per-column lists ready for ``pl.DataFrame``.

        Columnar layout: ``columns[col_name]`` is a list, one entry per
        scalar leaf.  Every list has the same length.  Building columns
        directly is ~9x faster than the previous row-of-dicts pattern
        when handed to ``pl.DataFrame`` (per the
        ``arrow_value_direct_read_study.md`` benchmark).  The recursion
        uses a positional ``idx_path`` mutated in place via append /
        pop, avoiding ``dict(base)`` copies at every Map node.

        Returns the columns dict, the index column names (uniform
        across rows for the parameter), and the inferred leaf dtype.
        Empty input returns ``({}, [], None)``.

        Dim columns leave as Utf8 lists; the caller's
        ``_maybe_cast_frame`` (i.e.
        :func:`flextool.spinedb_backend._axis_enums.cast_against_contract`)
        applies the contract-axis Enum cast with its
        (parameter, entity, scenario) error breadcrumbs.  Don't wire
        enum dtypes here — keep the construction step orthogonal to
        the Phase 4 enum refactor for forward-compatibility with the
        future Arrow-native read.
        """
        if not rows:
            return {}, [], None

        # Drop explicitly-null parameter values before shape discovery.
        #
        # A Spine ``null`` value (parsed to Python ``None`` by
        # ``from_database``) carries no data — it is how a
        # higher-priority alternative *clears* a value set in the base
        # alternative (e.g. ``S4_Dry`` nulling out a base Map on
        # ``node.constraint_invested_capacity_coeff``).  Such a row must
        # resolve to "unset" for that entity, NOT to a value-less scalar
        # row.  Left in place, a scalar-``None`` row overriding a base
        # Map makes index discovery see no index column (a scalar
        # discovers ``[]``); the frame then comes back as ``[name,
        # value]`` and the downstream shape resolver (e.g.
        # ``_resolve_constraint_index_col``) raises on the missing index
        # axis.  Routing whole-null values to absence instead makes them
        # behave exactly like an unset parameter — already the common,
        # well-handled case (most parameters are absent in most
        # scenarios; every consumer guards ``df.height == 0``).
        #
        # SCOPE: this drops only a *whole* null value (``v is None``),
        # never a null *leaf* inside a Map / TimeSeries / Array — those
        # parse to container objects (not ``None``) and pass through
        # untouched, so a Map's key-set / domain is never silently
        # shrunk here.  A null leaf inside a Map does not trigger the
        # bug anyway: the sibling structure still yields the index
        # column, so the shape resolver is satisfied.  Dropping whole-
        # null rows here (before discovery) is lossless for index
        # discovery because a scalar ``None`` contributes no index
        # column regardless (``_discover_index_cols(None) == []``).
        rows = [(eid, v) for eid, v in rows if v is not None]
        if not rows:
            return {}, [], None

        columns: dict[str, list] | None = None
        index_cols: list[str] = []

        # Spec fix_map_reading.md §3.1 — per-row period/time placement for
        # the dual-axis + period-only registry parameters.  Each Map level
        # of each row is classified as ``period`` or ``t`` (by index_name,
        # or by value domain against the global axis vocabulary for silent
        # labels) and written into its OWN canonical column — so a
        # ``Map(period)`` row and a ``Map(time)`` row of the same
        # parameter no longer collide by position.  Returns ``None`` when
        # nothing can be classified (no enums + silent labels, etc.); the
        # legacy positional path below then runs, byte-for-byte as before.
        from flextool.engine.input._param_shapes import PERIOD_TIME_PARAMS
        if (_PERIOD_TIME_PLACEMENT_ENABLED
                and (entity_class, parameter_name) in PERIOD_TIME_PARAMS):
            pt = self._unroll_period_time_rows(
                rows, ent_cols, parameter_name, entity_class,
            )
            if pt is not None:
                columns, index_cols = pt

        if columns is None:
            # Discover index columns from the widest-shaped row (spec
            # §5.2.5).  In practice flextool's params don't mix shapes
            # within one scenario — but we're defensive.
            index_cols = []
            for _eid, v in rows:
                cand = self._discover_index_cols(v, parameter_name)
                if len(cand) > len(index_cols):
                    index_cols = cand

            # Pre-allocate one list per output column.
            col_names = ent_cols + index_cols + ["value"]
            columns = {name: [] for name in col_names}

            # Walk each (entity_id, parsed_value) pair.  ``idx_path`` is a
            # positional list mirroring ``index_cols`` — mutated via
            # append/pop inside the recursion, no per-node dict copy.
            idx_path: list[Any] = []
            for eid, v in rows:
                cls_id, ent_name = self._entity_by_id[eid]
                ent_values = self._entity_dim_values(cls_id, ent_name)
                self._unroll_value(
                    v, index_cols, columns, ent_cols, ent_values, idx_path,
                )

        # Apply the contract dtype only to parameters that contain at
        # least one Spine Map row.  Map is the only shape where Spine
        # silently drops type information (cells may be authored as
        # the string "1" instead of the float 1.0), so this is the
        # only path that needs the contract's lenient coerce.
        #
        # Other shapes bypass the contract:
        #
        # * Scalars (``str`` / ``float`` / ``bool``) — spinedb-api
        #   returns them with the correct native Python type.  Forcing
        #   the contract default of ``Float64`` here would reject every
        #   scalar string parameter (e.g. ``node.node_type``).
        # * ``TimeSeries`` — binary float arrays; no string-leaf risk.
        # * ``Array`` — every FlexTool Array parameter holds Utf8
        #   leaves (period names, solve names, CLI args).  None are
        #   numeric, so the contract default would reject them
        #   (e.g. ``model.solves`` = ``["y2020_2day_dispatch", ...]``).
        from spinedb_api.parameter_value import Map
        has_map = any(isinstance(v, Map) for _, v in rows)
        if has_map:
            leaf_dtype = self._contract.value_dtype_for(
                entity_class, parameter_name,
            )
            self._coerce_value_column(
                columns, ent_cols, index_cols,
                leaf_dtype=leaf_dtype,
                entity_class=entity_class,
                parameter_name=parameter_name,
            )
        else:
            leaf_dtype = None
            sample = next(
                (x for x in columns["value"] if x is not None), None,
            )
            if isinstance(sample, bool):
                leaf_dtype = pl.Boolean
            elif isinstance(sample, (int, float)):
                leaf_dtype = pl.Float64
            elif isinstance(sample, str):
                leaf_dtype = pl.Utf8

        return columns, index_cols, leaf_dtype

    def _coerce_value_column(
        self,
        columns: dict[str, list],
        ent_cols: list[str],
        index_cols: list[str],
        *,
        leaf_dtype: pl.DataType,
        entity_class: str,
        parameter_name: str,
    ) -> None:
        """In-place coerce ``columns["value"]`` to the contract dtype.

        Spine does not enforce types inside Map values, so the same
        parameter may carry float ``1.0`` and string ``"1"`` in
        different cells.  ``pl.DataFrame(..., schema_overrides=...)``
        with a strict cast would either reject the column outright or
        silently null the str leaves under ``strict=False``.  Neither
        is what we want — we want lenient parsing (Spine reality)
        plus a loud, breadcrumb-rich error for genuinely unparseable
        cells.

        For ``Float64``: replace every ``str`` leaf with ``float(s)``
        and raise :class:`FlexDataIntegrityError` on the first
        unparseable token, with the offending entity name / map
        index path / raw value embedded in the message.

        For ``Boolean``: similar, with ``"yes"`` / ``"no"`` / ``"true"``
        / ``"false"`` (case-insensitive) accepted.

        For ``Utf8``: no-op.
        """
        if leaf_dtype == pl.Utf8:
            return
        vals = columns["value"]
        if leaf_dtype == pl.Float64:
            for i, v in enumerate(vals):
                if v is None or isinstance(v, (int, float)) and not isinstance(v, bool):
                    continue
                if isinstance(v, str):
                    s = v.strip()
                    try:
                        vals[i] = float(s)
                        continue
                    except ValueError:
                        pass
                self._raise_value_dtype_error(
                    columns, ent_cols, index_cols,
                    bad_index=i,
                    entity_class=entity_class,
                    parameter_name=parameter_name,
                    expected="Float64 (number)",
                    raw_value=v,
                )
        elif leaf_dtype == pl.Boolean:
            for i, v in enumerate(vals):
                if v is None or isinstance(v, bool):
                    continue
                if isinstance(v, str):
                    s = v.strip().lower()
                    if s in ("yes", "true", "1"):
                        vals[i] = True
                        continue
                    if s in ("no", "false", "0"):
                        vals[i] = False
                        continue
                self._raise_value_dtype_error(
                    columns, ent_cols, index_cols,
                    bad_index=i,
                    entity_class=entity_class,
                    parameter_name=parameter_name,
                    expected="Boolean (yes/no/true/false)",
                    raw_value=v,
                )

    def _raise_value_dtype_error(
        self,
        columns: dict[str, list],
        ent_cols: list[str],
        index_cols: list[str],
        *,
        bad_index: int,
        entity_class: str,
        parameter_name: str,
        expected: str,
        raw_value: Any,
    ) -> None:
        """Raise :class:`FlexDataIntegrityError` describing one bad cell.

        Reconstructs the entity name tuple and the map-index path from
        the parallel ``columns`` lists so the message points at the
        exact Spine cell to fix.
        """
        entity = tuple(columns[c][bad_index] for c in ent_cols)
        idx_path = tuple(columns[c][bad_index] for c in index_cols)
        idx_repr = " / ".join(str(x) for x in idx_path) if idx_path else "(scalar)"
        raise FlexDataIntegrityError(
            f"Parameter value type mismatch for "
            f"{entity_class}.{parameter_name}: "
            f"expected {expected} but cell "
            f"entity={entity}, index_path={idx_repr} "
            f"has value {raw_value!r} ({type(raw_value).__name__}). "
            f"Edit the Spine database to store this cell as a number "
            f"(not as text)."
        )

    def _entity_dim_values(self, class_id: int, ent_name: str) -> list[str]:
        """Return the dim-element values for *ent_name* in class
        *class_id*.  For 0-dim classes returns ``[ent_name]``; for
        n-relationships, returns the cached element list.
        """
        dims = self._class_dim_names.get(class_id)
        if dims is None:
            return [ent_name]
        for eid, name, elements in self._entities_by_class[class_id]:
            if name == ent_name:
                if elements is None:
                    return [ent_name]
                return elements
        hidden = getattr(self, "_hidden_elements", {}).get((class_id, ent_name))
        if hidden is not None:
            return hidden
        return [ent_name]

    def _discover_index_cols(self, v: Any, parameter_name: str) -> list[str]:
        """Walk the value's nesting structure and return the index
        column names.  Scalar values return ``[]``.  Nested
        :class:`Map` / :class:`TimeSeries` / :class:`Array` return one
        name per level, falling back to canonical defaults from
        ``_DEFAULT_INDEX_NAMES`` when ``index_name`` is empty.
        """
        from spinedb_api.parameter_value import (
            Map, TimeSeries, Array,
        )

        cols: list[str] = []
        depth = 0
        cur = v
        while True:
            if isinstance(cur, Map):
                name = cur.index_name or _DEFAULT_INDEX_NAMES[
                    depth if depth < len(_DEFAULT_INDEX_NAMES) else -1
                ]
                # Map's "time" index is conventionally 't' in flextool.
                if name == "time":
                    name = "t"
                # Disambiguate when this level's index_name collides
                # with one already produced at an outer level — e.g.
                # ``examples.sqlite::invest_5weeks.invest_periods`` is
                # a 2D Map where BOTH levels carry ``index_name='x'``.
                # Without disambiguation the outer (anchor) and inner
                # (period) indexes both land in a single ``x`` column
                # and the outer is silently overwritten (deepest-wins
                # in _emit_leaf).  That loses the anchor → window
                # mapping the synthetic per-sub-solve cascade needs
                # (see ``_derived._periods._solve_periods``).  Append a
                # depth suffix to keep both levels addressable.
                if name in cols:
                    name = f"{name}_{depth + 1}"
                cols.append(name)
                depth += 1
                # Probe the first child value to continue.
                if len(cur.values) == 0:
                    break
                cur = cur.values[0]
                continue
            if isinstance(cur, TimeSeries):
                cols.append("t")
                break
            if isinstance(cur, Array):
                # Use a non-axis name so cast_against_contract leaves
                # this column alone.  "i" collides with the canonical
                # tier_index axis ("i") whose vocabulary comes from
                # commodity.price_ladder_*; Array indices are
                # position-only and have no semantic axis.
                cols.append("_array_index")
                break
            break
        fixed = _FIXED_INDEX_COLS.get(parameter_name, {}).get(len(cols))
        return list(fixed) if fixed is not None else cols

    def _unroll_value(self, v: Any, index_cols: list[str],
                       columns: dict[str, list],
                       ent_cols: list[str],
                       ent_values: list[str],
                       idx_path: list[Any]) -> None:
        """Recursively unroll *v* into per-column lists in ``columns``.

        ``idx_path`` is a positional list parallel to ``index_cols`` —
        mutated via append/pop as we descend.  Each scalar leaf
        triggers an ``_emit_leaf`` that appends entity values + the
        current ``idx_path`` (padded with ``None`` for any
        unreached trailing index columns) + the coerced leaf into the
        relevant column lists.
        """
        from spinedb_api.parameter_value import (
            Map, TimeSeries, Array,
        )

        # Scalar leaf.
        if not isinstance(v, (Map, TimeSeries, Array)):
            self._emit_leaf(
                columns, ent_cols, ent_values, idx_path, index_cols,
                _coerce_value(v),
            )
            return

        # Map / TimeSeries / Array all recurse identically once we know
        # which index column applies at the current depth.  Map's
        # ``index_name`` is already resolved into ``index_cols`` at
        # discovery time; TimeSeries / Array fall through to the
        # depth-indexed slot (or ``i`` if we've outrun the discovered
        # index_cols, e.g. a shape-mixed parameter).
        len(idx_path)
        if isinstance(v, Map):
            for idx, child in zip(v.indexes, v.values):
                idx_path.append(_coerce_index(idx))
                self._unroll_value(
                    child, index_cols, columns, ent_cols, ent_values, idx_path,
                )
                idx_path.pop()
            return

        if isinstance(v, TimeSeries):
            for idx, val in zip(v.indexes, v.values):
                idx_path.append(_coerce_index(idx))
                self._emit_leaf(
                    columns, ent_cols, ent_values, idx_path, index_cols,
                    _coerce_value(val),
                )
                idx_path.pop()
            return

        if isinstance(v, Array):
            for i, val in enumerate(v.values):
                idx_path.append(i)
                self._emit_leaf(
                    columns, ent_cols, ent_values, idx_path, index_cols,
                    _coerce_value(val),
                )
                idx_path.pop()
            return

    def _emit_leaf(self, columns: dict[str, list],
                    ent_cols: list[str],
                    ent_values: list[str],
                    idx_path: list[Any],
                    index_cols: list[str],
                    value: Any) -> None:
        """Append one scalar leaf row across all per-column lists.

        Pads trailing ``index_cols`` (those beyond ``len(idx_path)``)
        with ``None`` so every column list ends up at the same length
        even when a parameter mixes shallow and deep shapes within a
        scenario.

        Duplicate names in ``index_cols`` (e.g. a nested Map where
        every level shares the same ``index_name='x'``) collapse to a
        single column via the polars dict-of-lists deduplication.  In
        that case we use a *last-wins* policy per leaf so the deepest
        Map level's index value survives — matching the pre-columnar
        ``pl.DataFrame(list_of_dicts)`` behaviour where each
        ``child_base[col_name] = ...`` overwrote the outer entry.
        """
        for col, val in zip(ent_cols, ent_values):
            columns[col].append(val)
        # Resolve duplicate column names by keeping the last index_path
        # value per name (deepest-wins; pad with None when idx_path is
        # shorter than index_cols).
        n_path = len(idx_path)
        per_col_value: dict[str, Any] = {}
        for i, col in enumerate(index_cols):
            if i < n_path:
                per_col_value[col] = idx_path[i]
            else:
                per_col_value.setdefault(col, None)
        for col, v in per_col_value.items():
            columns[col].append(v)
        columns["value"].append(value)

    # ------------------------------------------------------------------
    # Per-row period/time placement (spec fix_map_reading.md §3.1 / §3.2)

    def _classify_pt_level(
        self,
        index_name: "str | None",
        keys: "Any",
        *,
        entity_class: str,
        entity_name: str,
        parameter_name: str,
    ) -> "str | None":
        """Classify ONE Map/TimeSeries level as ``"period"`` or ``"t"``.

        Shared by the reader's per-row placement (§3.1) and by
        :meth:`parameter_shape_info` / :meth:`parameter_shape_variants`
        (§3.2) so the two cannot diverge.

        Returns ``"period"`` / ``"t"`` for a classified level, or ``None``
        to signal "keep today's positional placement" (silent label with
        no enums on the reader, or silent-label keys that match neither
        vocabulary — in the latter case a single WARNING is emitted per
        (class, param) and the keys are dropped downstream by the
        scenario trim).

        Raises :class:`FlexDataIntegrityError` when a silent-label level's
        keys match BOTH the period and timestep vocabularies (ambiguous),
        and :class:`FlexToolConfigError` when an explicit label is not a
        valid axis for a period/time parameter.
        """
        from flextool.engine.input._param_shapes import _normalise_label
        norm = _normalise_label(index_name)
        if norm == "period":
            return "period"
        if norm in ("time", "t"):
            return "t"
        if norm is None:
            # Silent label — classify by value domain against the reader's
            # GLOBAL axis vocabulary (every period / timestep in the
            # model, not just the active solve's dt).
            d_enum = self._axis_enums.get("d") if self._axis_enums else None
            t_enum = self._axis_enums.get("t") if self._axis_enums else None
            if d_enum is None and t_enum is None:
                # No enums on the reader (unit-test setups) — place by
                # position, as today.
                return None
            d_vocab = (set(d_enum.categories.to_list())
                       if d_enum is not None else set())
            t_vocab = (set(t_enum.categories.to_list())
                       if t_enum is not None else set())
            key_set = {str(k) for k in keys if k is not None}
            hits_d = bool(key_set & d_vocab)
            hits_t = bool(key_set & t_vocab)
            if hits_d and hits_t:
                raise FlexDataIntegrityError(
                    f"Parameter {entity_class}.{parameter_name}: entity "
                    f"{entity_name!r} has a silent-label Map whose keys "
                    f"match BOTH the period and the timestep vocabulary; "
                    f"cannot classify the axis.  Author the Map's "
                    f"index_name as 'period' or 'time'."
                )
            if hits_d:
                return "period"
            if hits_t:
                return "t"
            # Keys hit neither vocabulary — keep today's positional
            # placement; the scenario trim drops them as before.
            wkey = (entity_class, parameter_name)
            if wkey not in self._pt_classify_warned:
                self._pt_classify_warned.add(wkey)
                _LOGGER.warning(
                    "%s.%s: silent-label Map keys match neither the period "
                    "nor the timestep vocabulary for entity %r; rows kept "
                    "positionally and trimmed by the scenario filter.",
                    entity_class, parameter_name, entity_name,
                )
            return None
        # Any other explicit label is not a valid axis for these params.
        raise FlexToolConfigError(
            f"Parameter ({entity_class!r}, {parameter_name!r}): entity "
            f"{entity_name!r} has a Map index_name {index_name!r} which is "
            f"not a valid axis for a period/time parameter (expected "
            f"'period' or 'time')."
        )

    def _classify_pt_path(
        self,
        v: Any,
        *,
        entity_class: str,
        entity_name: str,
        parameter_name: str,
    ) -> "list[str | None]":
        """Classify every Map/TimeSeries level of one row value.

        Returns an ordered list of ``"period"`` / ``"t"`` / ``None`` (one
        per nesting level; empty for a scalar).  ``None`` means "keep
        positional placement" (see :meth:`_classify_pt_level`)."""
        from spinedb_api.parameter_value import Map, TimeSeries, Array
        out: list[str | None] = []
        cur = v
        while True:
            if isinstance(cur, Map):
                out.append(self._classify_pt_level(
                    cur.index_name, cur.indexes,
                    entity_class=entity_class,
                    entity_name=entity_name,
                    parameter_name=parameter_name,
                ))
                if len(cur.values) == 0:
                    break
                cur = cur.values[0]
                continue
            if isinstance(cur, TimeSeries):
                out.append("t")
                break
            if isinstance(cur, Array):
                # Array keys are positional ints — out of scope for the
                # period/time classifier; keep positional placement.
                out.append(None)
                break
            break
        return out

    def _classify_pt_rows(
        self,
        rows: list[tuple[int, Any]],
        entity_class: str,
        parameter_name: str,
    ) -> "list[tuple[str, ...]] | None":
        """Classify every row into a canonical axis path tuple.

        Each tuple uses the canonical labels ``"period"`` / ``"time"``
        (matching :meth:`parameter_shape_info`'s raw-label output) in
        canonical order (period before time).  Returns ``None`` when ANY
        level is unclassifiable (silent label with no enums, or keys that
        match neither vocabulary) — the caller then falls back to the
        legacy behaviour.  Shared by :meth:`parameter_shape_info` and
        :meth:`parameter_shape_variants`."""
        out: list[tuple[str, ...]] = []
        for eid, v in rows:
            _cls_id, ent_name = self._entity_by_id[eid]
            axes = self._classify_pt_path(
                v,
                entity_class=entity_class,
                entity_name=ent_name,
                parameter_name=parameter_name,
            )
            if any(a is None for a in axes):
                return None
            path = tuple("time" if a == "t" else "period" for a in axes)
            out.append(path)
        return out

    def _unroll_period_time_rows(
        self,
        rows: list[tuple[int, Any]],
        ent_cols: list[str],
        parameter_name: str,
        entity_class: str,
    ) -> "tuple[dict[str, list], list[str]] | None":
        """Build the columnar dict for a PERIOD_TIME_PARAMS parameter with
        per-row axis placement (spec §3.1).

        Returns ``(columns, index_cols)`` where ``index_cols`` is the
        canonical axis column list (``period`` before ``t``, only axes
        that occur in some row).  Returns ``None`` to signal "fall back to
        the legacy positional unroll" when nothing can be classified (so
        the caller rebuilds via the unchanged legacy path).
        """
        # Pass 1 — classify each row; collect which canonical axes appear.
        classified: list[tuple[int, Any, list[str | None]]] = []
        any_period = False
        any_t = False
        for eid, v in rows:
            _cls_id, ent_name = self._entity_by_id[eid]
            axes = self._classify_pt_path(
                v,
                entity_class=entity_class,
                entity_name=ent_name,
                parameter_name=parameter_name,
            )
            concrete = [a for a in axes if a is not None]
            if len(concrete) != len(set(concrete)):
                raise FlexDataIntegrityError(
                    f"Parameter {entity_class}.{parameter_name}: entity "
                    f"{ent_name!r} maps two Map levels to the same axis "
                    f"({concrete}); each axis may appear at most once."
                )
            classified.append((eid, v, axes))
            for a in axes:
                if a == "period":
                    any_period = True
                elif a == "t":
                    any_t = True

        canonical: list[str] = []
        if any_period:
            canonical.append("period")
        if any_t:
            canonical.append("t")
        if not canonical:
            # Nothing classified (e.g. no enums + silent labels, or only
            # scalar/Array rows) — fall back to the legacy path.
            return None

        columns: dict[str, list] = {
            name: [] for name in (ent_cols + canonical + ["value"])
        }
        for eid, v, axes in classified:
            cls_id, ent_name = self._entity_by_id[eid]
            ent_values = self._entity_dim_values(cls_id, ent_name)
            # Resolve each level to a concrete canonical column.  A
            # classified level maps directly; an unclassified level keeps
            # positional placement into the canonical column at its depth.
            row_cols: list[str] = []
            for i, a in enumerate(axes):
                if a == "period":
                    row_cols.append("period")
                elif a == "t":
                    row_cols.append("t")
                else:
                    row_cols.append(
                        canonical[i] if i < len(canonical) else canonical[-1]
                    )
            if len(row_cols) != len(set(row_cols)):
                # Positional fallback collided (pathological depth-2
                # unclassified row with a 1-axis canonical set) — bail to
                # the legacy path for the whole parameter.
                return None
            self._emit_pt_value(
                v, row_cols, 0, {}, columns, ent_cols, ent_values, canonical,
            )
        return columns, canonical

    def _emit_pt_value(
        self,
        v: Any,
        row_cols: list[str],
        level: int,
        pending: dict[str, Any],
        columns: dict[str, list],
        ent_cols: list[str],
        ent_values: list[str],
        canonical: list[str],
    ) -> None:
        """Recursively unroll *v* into ``columns`` using the per-row axis
        column mapping *row_cols* (spec §3.1).

        ``pending`` maps a canonical column name to the current key at
        that depth; canonical columns not populated by this row's path are
        written as ``None``.
        """
        from spinedb_api.parameter_value import Map, TimeSeries, Array
        if not isinstance(v, (Map, TimeSeries, Array)):
            for col, val in zip(ent_cols, ent_values):
                columns[col].append(val)
            for col in canonical:
                columns[col].append(pending.get(col))
            columns["value"].append(_coerce_value(v))
            return
        col = row_cols[level]
        if isinstance(v, Map):
            for idx, child in zip(v.indexes, v.values):
                pending[col] = _coerce_index(idx)
                self._emit_pt_value(
                    child, row_cols, level + 1, pending,
                    columns, ent_cols, ent_values, canonical,
                )
            pending.pop(col, None)
            return
        if isinstance(v, TimeSeries):
            for idx, val in zip(v.indexes, v.values):
                pending[col] = _coerce_index(idx)
                for c, ev in zip(ent_cols, ent_values):
                    columns[c].append(ev)
                for c in canonical:
                    columns[c].append(pending.get(c))
                columns["value"].append(_coerce_value(val))
            pending.pop(col, None)
            return
        if isinstance(v, Array):
            for i, val in enumerate(v.values):
                pending[col] = i
                for c, ev in zip(ent_cols, ent_values):
                    columns[c].append(ev)
                for c in canonical:
                    columns[c].append(pending.get(c))
                columns["value"].append(_coerce_value(val))
            pending.pop(col, None)
            return

    # ------------------------------------------------------------------
    # Materialisation

    def _finalize(self, lf: pl.LazyFrame, sort_cols: list[str]) -> pl.DataFrame:
        """Sort by ``sort_cols`` (deterministic row order — §4.3) and
        collect.  Single materialisation point per :meth:`parameter`
        call so the polars optimiser can fuse the chain.
        """
        # Only sort by columns actually present (defensive).
        cols_present = lf.collect_schema().names()
        keep = [c for c in sort_cols if c in cols_present]
        if keep:
            lf = lf.sort(keep)
        return lf.collect()
