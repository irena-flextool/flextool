"""The parameters of a solve as the calculations of the results read them.

Translates the polars :class:`FlexData` and :class:`polar_high.Solution` objects into a namespace of
:class:`~flextool.result_table.ResultTable` s.  Every attribute maps to a FlexData field (or,
for ``entity_all_capacity``, a post-solve derivation from FlexData +
``solution.value("v_invest")`` + ``solution.value("v_divest")``).

The parameters that vary by solve are defined in :mod:`._solve_parameters`, for this module and for the per-roll
results.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.preprocess.params._fixed_flow_share import inertia_of_units_online
from flextool.process_outputs._derived_params import entity_capacity_long as entity_capacity_long
from flextool.process_outputs._solve_parameters import entity_universe, solve_parameters
from flextool.process_outputs._solve_tables import cells_of, result_table
from flextool.process_outputs.persist_realized_slice import with_static_attrs
from flextool.result_table import ResultTable, one_per

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData


def _total(name: str, param, **levels: str) -> ResultTable:
    """The numbers of *param* with the row levels ``{level: column}``; no row without it or without a value."""
    if param is None or param.frame.height == 0:
        return ResultTable.total(pl.DataFrame(schema=dict.fromkeys(levels, pl.String)), pl.Series([], dtype=pl.Float64), name)
    return ResultTable.total(param.frame.select(pl.col(column).cast(pl.String).alias(level) for level, column in levels.items()),
                             param.frame["value"], name)


def _inertia_constants(flex_data: "FlexData", side: str) -> ResultTable:
    """The inertia constant of each process at its *side* (``source`` or ``sink``), as the model counts it: the rows ``inertia_constant``, for flows, and
    ``inertia_constant_online``, for units online (level ``param``), a column per ``(process, <side>)`` of ``process_source_sink``, 0 without a value."""
    name, arcs = f"process_{side}", flex_data.process_source_sink
    levels = ["process", side]
    if arcs is None or arcs.height == 0:
        columns = pl.DataFrame(schema=dict.fromkeys(levels, pl.String))
    else:
        columns = arcs.select(pl.col("p").cast(pl.String).alias("process"), pl.col(side).cast(pl.String)).unique().sort(levels)
    values = {"inertia_constant": getattr(flex_data, f"p_process_{side}_inertia_constant"), "inertia_constant_online": inertia_of_units_online(flex_data, side)}
    known = pl.concat([_total(name, param, process="p", **{side: side}).factors().with_columns(param=pl.lit(row)) for row, param in values.items()])
    return ResultTable.from_long(known, rows=["param"], columns=levels, all_rows=pl.DataFrame({"param": list(values)}), all_columns=columns,
                                 outside="skip", name=name).filled(0.0)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def read_parameters(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str = "solve",
) -> SimpleNamespace:
    """The parameters of a solve (module docstring), from its input bundle *flex_data* and its *solution* (the derived ones:
    ``entity_all_capacity``, the input of the multi-line units, ...).  *solve_name* is the label of the row level ``solve`` of
    those that vary by solve."""
    from flextool.engine.model._reserve import reserve_penalty

    p = SimpleNamespace()

    # The same in every solve: numbers per entity, commodity, ...
    p.entity_unitsize = _build_entity_unitsize(flex_data, entity_universe=entity_universe(flex_data))
    p.commodity_co2_content = _total("commodity_co2_content", flex_data.p_co2_content, commodity="c")
    p.process_sink_conversion_flow_coeff = _total("process_sink_conversion_flow_coeff", flex_data.p_process_sink_conversion_flow_coeff,
                                                  process="p", sink="sink")
    # The same dense penalty the LP objective uses (authored penalty_reserve, else the default).
    p.reserve_upDown_group_penalty = _total("reserve_upDown_group_penalty", reserve_penalty(flex_data), reserve="r", upDown="ud", node_group="g")
    p.process_source = _inertia_constants(flex_data, "source")
    p.process_sink = _inertia_constants(flex_data, "sink")
    # commodity_unitsize is the v_trade → MWh scale, defaulting to 1.0 for
    # every ladder commodity when unset (same default
    # _commodity_unitsize_param applies in the LP).
    p.commodity_unitsize = _total("commodity_unitsize", getattr(flex_data, "p_commodity_unitsize", None), commodity="c")
    ladders = getattr(flex_data, "commodity_with_ladder", None)
    if not p.commodity_unitsize.rows.height and ladders is not None:
        commodities = ladders.select(pl.col("c").cast(pl.String).alias("commodity"))
        p.commodity_unitsize = ResultTable.total(commodities, pl.repeat(1.0, commodities.height, eager=True), "commodity_unitsize")

    # The solve-keyed parameters.
    tables = solve_parameters(flex_data, solution)
    cells, rows = cells_of(tables, flex_data.dt), {}
    for table in tables:
        setattr(p, table.name, result_table(table, cells.pop(table.name), solve_name, rows))

    return p


def _build_entity_unitsize(flex_data: "FlexData", *, entity_universe: "list[str]") -> ResultTable:
    """The unit size of each entity, a total.

    Preferred source — the solve-invariant
    ``flex_data.p_all_entity_unitsize`` carrier (a Param ``(e,)`` over ALL
    entities: unit ∪ node ∪ connection) built input-side with the cascade
    ``virtual_unitsize OR existing OR 1000.0``.  This covers every entity
    in the model, including invest candidates absent from the LAST solve's
    pss/invest sets — which the pss-filtered ``p_unitsize`` /
    ``p_state_unitsize`` reconstruction below misses, though ``v.invest``
    (the union of the columns of all solves) has them.

    Fallback (a FlexData lacking the carrier) — combines the
    per-solve ``p_unitsize`` (process side) and ``p_state_unitsize`` (node
    side), defaulting to ``1000.0`` for any entity of *entity_universe* that
    doesn't appear in either Param, the default of
    ``preprocessing/entity_period_calc_params.py:191``.
    """
    name = "entity_unitsize"
    sizes = _total(name, getattr(flex_data, "p_all_entity_unitsize", None), entity="e").factors()
    if not sizes.height:
        sizes = pl.concat([_total(name, flex_data.p_unitsize, entity="p").factors(), _total(name, flex_data.p_state_unitsize, entity="n").factors(),
                           pl.DataFrame({"entity": entity_universe, "value": [1000.0] * len(entity_universe)},
                                        schema={"entity": pl.String, "value": pl.Float64})])
    sizes = one_per(sizes, ["entity"], keep="first")
    return ResultTable.total(sizes.select("entity"), sizes["value"], name)


def read_parameters_static(flex_data: "FlexData", solution, *, solve_name: str = "solve") -> SimpleNamespace:
    """:func:`read_parameters` of ``flex_data``, with the static parameters of its output static view when the
    cascade reduced its detail (``persist_realized_slice.with_static_attrs``); the plain :func:`read_parameters` otherwise."""
    from flextool.engine.preprocess._reduce_detail import static_data

    ns = read_parameters(flex_data, solution, solve_name=solve_name)
    view = static_data(flex_data)
    return ns if view is flex_data else with_static_attrs(ns, read_parameters(view, solution, solve_name=solve_name))
