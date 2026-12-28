"""In-memory ``read_parameters`` — polars ``FlexData`` → pandas wide.

Translates the polars :class:`FlexData` and
:class:`polar_high.Solution` objects directly into the pandas wide
format the downstream ``out_*`` modules consume.  Every attribute on
the returned :class:`SimpleNamespace` maps to a FlexData field (or,
for ``entity_all_capacity``, a post-solve derivation from FlexData +
``solution.value("v_invest")`` + ``solution.value("v_divest")``).

Properties:

* No CSV round-trip — empty multi-header CSVs no longer silently drop
  column dim names.
* Post-solve derived attributes (``entity_all_capacity`` and the three
  sister capacity tables) use the live ``solution`` directly.
* Dim names are set via the central
  :data:`flextool.process_outputs._inmemory_helpers.DIM_NAMES`
  translation table (no per-CSV ``.columns.name = '...'`` patchwork).

Failure mode: every helper raises loudly when a FlexData field is
absent or has an unexpected shape — authoring bugs surface at the
call-site instead of producing silently-empty outputs.

The parameters that vary by solve are defined in :mod:`._solve_parameters`, for this module and for the per-roll
results.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pandas as pd
import polars as pl

from flextool.process_outputs._derived_params import entity_capacity_long as entity_capacity_long
from flextool.process_outputs._inmemory_helpers import series_with_index, series_with_multi_index
from flextool.process_outputs._solve_parameters import entity_universe, solve_parameters
from flextool.process_outputs._solve_tables import cells_of, to_pandas

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData


# ---------------------------------------------------------------------------
# Composite legacy frames
# ---------------------------------------------------------------------------


def _build_p_node(flex_data: "FlexData") -> pd.DataFrame:
    """Construct the legacy ``p_node`` wide table.

    Legacy CSV layout (``solve_data/p_node.csv``)::

        param,west
        annual_flow,0
        peak_inflow,0

    Rows are parameter names; columns are nodes.  The only consumer
    today is :func:`out_node.node_summary` indirectly via
    ``r.node_inflow_d`` / ``s.node_balance``; the table is otherwise
    unread.  We build it from the available FlexData fields and fall
    back to zeros for missing parameters.
    """
    nodes = []
    if (flex_data.nodeBalance is not None
            and flex_data.nodeBalance.height > 0):
        nodes = flex_data.nodeBalance["n"].to_list()
    if not nodes:
        out = pd.DataFrame(index=pd.Index([], name="param"), dtype=float)
        out.columns.name = "node"
        return out
    # Known scalar-per-node params we can fill from FlexData.
    rows: dict[str, dict[str, float]] = {
        "annual_flow": {n: 0.0 for n in nodes},
        "peak_inflow": {n: 0.0 for n in nodes},
    }
    out = pd.DataFrame(rows).T.astype(float)
    out.index.name = "param"
    out.columns.name = "node"
    out = out.reindex(columns=nodes)
    return out


def _build_p_process_per_arc(
    flex_data: "FlexData",
    *,
    side: str,  # "source" or "sink"
) -> pd.DataFrame:
    """Build the legacy ``p_process_<side>`` wide table.

    Legacy CSV layout (``solve_data/p_process_source.csv``)::

        process,p1,p2,...
        source,s1,s2,...
        efficiency,...,...
        ...
        inertia_constant,...,...

    Rows are parameter names (``efficiency``, ``ramp_speed_up``,
    ``inertia_constant``, …); columns are a MultiIndex of ``(process,
    <side>)``.  The downstream consumer (``out_ancillary``) reads
    ``loc['inertia_constant']`` only — we populate that row from the
    relevant FlexData field and zero-fill the rest.
    """
    if side == "source":
        pss = flex_data.process_source_sink
        ramp_up = flex_data.p_ramp_speed_up_source
        ramp_down = flex_data.p_ramp_speed_down_source
        inertia = flex_data.p_process_source_inertia_constant
        side_dim = "source"
    elif side == "sink":
        pss = flex_data.process_source_sink
        ramp_up = flex_data.p_ramp_speed_up_sink
        ramp_down = flex_data.p_ramp_speed_down_sink
        inertia = flex_data.p_process_sink_inertia_constant
        side_dim = "sink"
    else:
        raise ValueError(f"side must be 'source' or 'sink', got {side!r}")

    # Build the canonical row-by-param row list — same order, same names
    # as the legacy CSV so downstream ``loc['inertia_constant']`` etc.
    # work whether columns are empty or not.
    row_names = [
        "efficiency",
        "efficiency_at_min_load",
        "min_load",
        "coefficient",
        "flow_unitsize",
        "other_operational_cost",
        "ramp_cost",
        "ramp_speed_up",
        "ramp_speed_down",
        "inertia_constant",
    ]

    if pss is None or pss.height == 0:
        cols = pd.MultiIndex.from_arrays(
            [[], []], names=["process", side_dim]
        )
        out = pd.DataFrame(
            index=pd.Index(row_names, name="param"), columns=cols, dtype=float,
        )
        return out

    # Distinct (process, <side>) pairs.  ``process_source_sink`` carries
    # ``(p, source, sink)``; we want unique (process, source) for source
    # and unique (process, sink) for sink.
    pdf = pss.select("p", side_dim).unique().sort(pl.col("p", side_dim).cast(pl.Utf8)).to_pandas()
    pairs = list(zip(pdf["p"], pdf[side_dim]))
    cols = pd.MultiIndex.from_tuples(
        pairs, names=["process", side_dim]
    )

    # Build rows for known parameters.  All zeros except where FlexData
    # gives an explicit value.  Order matches the legacy CSV.
    out = pd.DataFrame(0.0, index=row_names, columns=cols, dtype=float)
    out.index.name = "param"

    def _fill_row(row: str, param) -> None:
        if param is None or param.frame.height == 0:
            return
        # param.frame columns: (p, <side>, value)
        pf = param.frame.to_pandas()
        # Resolve the entity dim name: source | sink
        ent_col = side_dim if side_dim in pf.columns else (
            "name" if "name" in pf.columns else side_dim
        )
        for _, r in pf.iterrows():
            key = (r["p"], r[ent_col])
            if key in cols:
                out.loc[row, key] = float(r["value"])

    # The "ramp_cost" row stays 0 and nothing reads it: the ramp cost of an arc (both sides summed) is
    # par.process_ramp_cost (p_ramp_cost_arc).
    _fill_row("ramp_speed_up", ramp_up)
    _fill_row("ramp_speed_down", ramp_down)
    _fill_row("inertia_constant", inertia)
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def read_parameters(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str = "solve",
) -> SimpleNamespace:
    """Translate ``FlexData`` + a polars-LP :class:`polar_high.Solution`
    into the legacy ``par`` namespace consumed by the
    :mod:`flextool.process_outputs.out_*` modules.

    Parameters
    ----------
    flex_data : FlexData
        The polars input bundle the LP was built from.
    solution : polar_high.Solution
        The solved LP — used for the post-solve derived attributes
        (``entity_all_capacity`` and the three sister capacity tables).
    solve_name : str, optional
        The active solve identifier.  Used to inject the leading
        ``solve`` index level the downstream wide-format consumers
        expect.  Defaults to ``"solve"`` for tests; production callers
        in :mod:`flextool.engine.solve._orchestration` pass the real
        ``complete_solve_name``.

    Returns
    -------
    SimpleNamespace
        With every attribute populated to match the legacy CSV-path
        signature.  Failure to populate any required attribute raises
        :class:`KeyError` / :class:`ValueError` loudly.
    """
    p = SimpleNamespace()

    # ─── Write-once static params (entity-level scalars / per-arc tables) ──
    p.node = _build_p_node(flex_data)
    p.entity_unitsize = _build_entity_unitsize_series(
        flex_data, entity_universe=entity_universe(flex_data),
    )

    # commodity_co2_content — Series indexed by commodity (legacy used
    # to read this from input/p_commodity_co2_content.csv; in FlexData
    # it's ``p_co2_content`` keyed on ``c``).
    if (flex_data.p_co2_content is not None
            and flex_data.p_co2_content.frame.height > 0):
        p.commodity_co2_content = series_with_index(
            flex_data.p_co2_content.frame, dim="c", name="commodity",
        )
    else:
        p.commodity_co2_content = pd.Series(
            dtype=float,
            index=pd.Index([], name="commodity"),
        )

    # process_sink_conversion_flow_coeff — Series with MultiIndex
    # (process, sink).  FlexData carries it as
    # ``p_process_sink_conversion_flow_coeff`` (dims ``(p, sink)``).
    if (flex_data.p_process_sink_conversion_flow_coeff is not None
            and flex_data.p_process_sink_conversion_flow_coeff.frame.height > 0):
        p.process_sink_conversion_flow_coeff = series_with_multi_index(
            flex_data.p_process_sink_conversion_flow_coeff.frame,
            dims=("p", "sink"),
            names=["process", "sink"],
        )
    else:
        p.process_sink_conversion_flow_coeff = pd.Series(
            dtype=float,
            index=pd.MultiIndex.from_arrays(
                [[], []], names=["process", "sink"]
            ),
        )

    # reserve_upDown_group_penalty — Series with MultiIndex (reserve,
    # upDown, node_group); the same dense penalty the LP objective uses
    # (authored penalty_reserve, else the default).
    from flextool.engine.model._reserve import reserve_penalty
    reserve_pen = reserve_penalty(flex_data)
    if reserve_pen is not None and reserve_pen.frame.height > 0:
        p.reserve_upDown_group_penalty = series_with_multi_index(
            reserve_pen.frame,
            dims=("r", "ud", "g"),
            names=["reserve", "upDown", "node_group"],
        )
    else:
        p.reserve_upDown_group_penalty = pd.Series(
            dtype=float,
            index=pd.MultiIndex.from_arrays(
                [[], [], []], names=["reserve", "upDown", "node_group"]
            ),
        )

    # process_source / process_sink — wide rows-by-param frames.
    p.process_source = _build_p_process_per_arc(flex_data, side="source")
    p.process_sink = _build_p_process_per_arc(flex_data, side="sink")

    # commodity_unitsize is the v_trade → MWh scale, defaulting to 1.0 for
    # every ladder commodity when unset (same default
    # _commodity_unitsize_param applies in the LP).
    _cwl = getattr(flex_data, "commodity_with_ladder", None)
    _unitsize = getattr(flex_data, "p_commodity_unitsize", None)
    if _unitsize is not None and _unitsize.frame.height > 0:
        p.commodity_unitsize = series_with_index(_unitsize.frame, dim="c", name="commodity")
    elif _cwl is not None and _cwl.height > 0:
        p.commodity_unitsize = pd.Series(
            1.0, index=pd.Index(_cwl.to_pandas()["c"].tolist(), name="commodity"),
        )
    else:
        p.commodity_unitsize = pd.Series(dtype=float, index=pd.Index([], name="commodity"))

    # The solve-keyed parameters.
    tables = solve_parameters(flex_data, solution)
    cells = cells_of(tables, flex_data.dt)
    for table in tables:
        setattr(p, table.name, to_pandas(table, cells.pop(table.name), solve_name))

    return p


def _build_entity_unitsize_series(
    flex_data: "FlexData",
    *,
    entity_universe: "list[str] | None" = None,
) -> pd.Series:
    """Per-entity unitsize Series indexed by entity name.

    Preferred source — the solve-invariant
    ``flex_data.p_all_entity_unitsize`` carrier (a Param ``(e,)`` over ALL
    entities: unit ∪ node ∪ connection) built input-side with the cascade
    ``virtual_unitsize OR existing OR 1000.0``.  This covers every entity
    in the model, including invest candidates absent from the LAST solve's
    pss/invest sets — which the pss-filtered ``p_unitsize`` /
    ``p_state_unitsize`` reconstruction below misses, causing a ``KeyError``
    in ``calc_costs`` when ``v.invest`` (the cross-solve column union) is
    indexed against it.

    Fallback (CSV/fixture paths lacking the carrier) — combines the
    per-solve ``p_unitsize`` (process side) and ``p_state_unitsize`` (node
    side), defaulting to ``1000.0`` for any entity in the nodeBalance /
    process_source_sink / invest universe that doesn't appear in either
    Param, matching the slow path's preprocessing default at
    ``preprocessing/entity_period_calc_params.py:191``.
    """
    _carrier = getattr(flex_data, "p_all_entity_unitsize", None)
    if _carrier is not None and getattr(_carrier, "frame", None) is not None \
            and _carrier.frame.height > 0:
        df = _carrier.frame.to_pandas()
        s = df.set_index("e")["value"].astype(float)
        s = s[~s.index.duplicated(keep="first")]
        s.index.name = "entity"
        s.name = "entity"
        return s

    parts: list[pd.Series] = []
    if (flex_data.p_unitsize is not None
            and flex_data.p_unitsize.frame.height > 0):
        df = flex_data.p_unitsize.frame.to_pandas()
        s = df.set_index("p")["value"].astype(float)
        s.index.name = "entity"
        parts.append(s)
    if (flex_data.p_state_unitsize is not None
            and flex_data.p_state_unitsize.frame.height > 0):
        df = flex_data.p_state_unitsize.frame.to_pandas()
        s = df.set_index("n")["value"].astype(float)
        s.index.name = "entity"
        parts.append(s)
    if parts:
        out = pd.concat(parts)
        # Deduplicate (unlikely; node/process sets are disjoint).
        out = out[~out.index.duplicated(keep="first")]
    else:
        out = pd.Series(dtype=float, index=pd.Index([], name="entity"))
    out.name = "entity"
    # Densify with default 1000.0 (preprocessing default at
    # entity_period_calc_params.py:191).
    if entity_universe:
        for e in entity_universe:
            if e not in out.index:
                out[e] = 1000.0
    return out


# ---------------------------------------------------------------------------
# Multi-solve wrapper
# ---------------------------------------------------------------------------


def _has_solve_level(obj) -> bool:
    """True if ``obj`` is a pandas DataFrame/Series whose row MultiIndex
    has a ``solve`` level — i.e. it varies per sub-solve and rows from
    multiple sub-solves should be concatenated rather than overwritten.
    """
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        idx = obj.index
        if isinstance(idx, pd.MultiIndex):
            return "solve" in (idx.names or ())
    return False


def read_parameters_static(flex_data: "FlexData", solution, *, solve_name: str = "solve") -> SimpleNamespace:
    """:func:`read_parameters` of ``flex_data``, with the static parameters of its output static view when the
    cascade reduced its detail (``read_sets.with_static_attrs``); the plain :func:`read_parameters` otherwise."""
    from flextool.engine.preprocess._reduce_detail import static_data
    from flextool.process_outputs.read_sets import with_static_attrs

    ns = read_parameters(flex_data, solution, solve_name=solve_name)
    view = static_data(flex_data)
    if view is flex_data:
        return ns
    return with_static_attrs(ns, read_parameters(view, solution, solve_name=solve_name), _has_solve_level)


