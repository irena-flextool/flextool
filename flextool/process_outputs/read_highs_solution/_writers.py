"""The custom writers: outputs that do not fit the plain :class:`VariableSpec` pattern (the objective, the
investment duals by entity class, the node and reserve prices, self-discharge, the representative-period level, the
storage plan, the fan, divest-built and extend decisions).

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl


if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs.roll_store import RollBlock

from flextool.process_outputs._solve_tables import Cells
from flextool.process_outputs.read_highs_solution._extract import (
    _logger,
    added,
    variable_cells,
)
from flextool.process_outputs.read_highs_solution._index import (
    _load_canonical_d_order,
    _load_realized_invest_periods_list,
)
from flextool.process_outputs.read_highs_solution._specs import (
    _resolve_inv_scale_the_objective,
)
from flextool.result_table import TOTAL, ResultTable


# ---------------------------------------------------------------------------
# Custom writers for outputs that don't fit the plain VariableSpec pattern
# (scalar, entity-class split, per-period transform).
# ---------------------------------------------------------------------------


def _labels(level: str, names: Iterable[str]) -> pl.DataFrame:
    return pl.DataFrame({level: list(names)}, schema={level: pl.String})


def table_of(long: pl.DataFrame, solve: str, rows: pl.DataFrame, columns: pl.DataFrame) -> ResultTable:
    """The table of *solve* with just the rows *rows* and the columns *columns* (frames of labels), in their order, and the numbers ``value`` of
    the long frame *long*, which has the levels of both as columns.  A cell that *long* lacks is empty, one outside the table is left out."""
    table = ResultTable.from_long(long, rows=rows.columns, columns=columns.columns, all_rows=rows, all_columns=columns, outside="skip")
    return replace(table, rows=table.rows.select(pl.lit(solve, dtype=pl.String).alias("solve"), pl.all()))


def _entity_class_members(provider: "object | None", set_name: str) -> set[str]:
    """Members of entity class *set_name* (``"process_unit"``, ``"process_connection"``, ``"node"``),
    from the sub-solve's :class:`FlexDataProvider` snapshot under key ``f"input/{set_name}"``.

    Item 163: a normal run never writes ``input/{set_name}.csv``, so reading it from disk left
    every fresh run's entity-class split empty.  The provider carries the same class sets GMPL used
    to write.  A None provider or a missing key gives an empty set — never reads disk.
    """
    if provider is None:
        return set()
    frame = provider.get(f"input/{set_name}")
    if frame is None or frame.is_empty() or frame.width == 0:
        return set()
    return set(frame.to_series(0).cast(pl.Utf8).to_list())


def write_v_dual_co2_max_cumulative(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
) -> None:
    """Write ``v_dual_co2_max_cumulative``: per realized period (row) and group (column) the dual of one more
    tonne of ``co2_max_cumulative`` for that period, in the unit of the objective per represented tonne.

    The rows of the cap are ``co2_max_cumulative[g, D]`` and, in a stochastic solve with several scenario paths,
    ``co2_max_cumulative_path[g, D, leaf]``: a total from the start of the run to the end of period D; and the same with
    ``_realized`` over the hours that the solve realizes itself.  A tonne emitted (and realized) in period d
    counts in the row of every total that ends at d or later, on every path (each path's dual carries its branch
    weight), so its dual is the sum of those rows'.  0 for a group without such a row in this solve.  No table without a
    group with a cumulative cap, or in a solve that realizes no period."""
    capped = getattr(flex_data, "group_co2_max_cumulative", None)
    periods = _load_canonical_d_order(solve_name, flex_data=flex_data)
    if capped is None or capped.height == 0 or not periods:
        return None
    place = {(g, d): k for k, (g, d) in enumerate(flex_data.co2_period_order.select(pl.col("g", "d").cast(pl.Utf8)).iter_rows())}
    groups = sorted(capped["g"].cast(pl.Utf8).unique())
    price = np.zeros((len(groups), len(periods)))
    for name, columns in ((f"co2_max_cumulative{rows}{path}", ("group", "last", *leaf)) for rows in ("", "_realized")
                          for path, leaf in (("", ()), ("_path", ("leaf",)))):
        duals = variable_cells(sol, name, columns, solve_name=solve_name, has_time=False, has_period=False, source="row_dual",
                               value_scale=_resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective))
        for (group, last, *_leaf), dual in zip(duals.keys, duals.values[:, 0]):
            for i, d in enumerate(periods):
                if (group, d) in place and place[group, d] <= place[group, last]:
                    price[groups.index(group), i] += dual
    rows = _labels("period", periods).select(pl.lit(solve_name).alias("solve"), "period")
    block.variable("v_dual_co2_max_cumulative", ResultTable.of_matrix(rows, _labels("group", groups), price))


def write_v_obj(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
) -> None:
    """Write ``v_obj`` — objective value for this solve.

    ``Solution.obj``, which has the objective constant (``Problem.add_obj_constant``) in it, divided by the solve's
    ``scale_the_objective`` (``None`` / non-positive: the legacy ``1e-6``).
    """
    inv_scale = _resolve_inv_scale_the_objective(
        scale_the_objective=scale_the_objective,
    )
    obj = float(sol.obj) * inv_scale
    block.variable("v_obj", ResultTable.of_matrix(_labels("solve", [solve_name]), _labels(TOTAL, ["objective"]), np.array([[obj]])))
    # The objective of each solve is in the solve summary printed at the end of a run (and summary_solve.csv);
    # the per-solve ``total_cost.val`` line is debug output only.
    _logger.debug("total_cost.val = %.12g", obj)


def write_v_dual_invest_by_class(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    provider: "object | None" = None,
    realized_periods_csv: Path | str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
) -> None:
    """Write v_invest reduced costs split by entity class.

    Produces three tables — ``v_dual_invest_unit``,
    ``v_dual_invest_connection``, ``v_dual_invest_node``
    — each containing the ``v_invest.dual`` values for entities in the
    corresponding class (``process_unit``, ``process_connection``,
    ``node``).

    HiGHS returns the column reduced cost in *scaled-objective* units
    (the objective is multiplied by ``scale_the_objective`` at build
    time, default 1e-6).  Multiply by ``1 / scale_the_objective`` so the
    written reduced cost is in true NPV currency per v_invest unit —
    consistent with every row-dual writer (cf.
    :func:`write_v_dual_node_balance`).

    ``provider`` is required: it supplies the entity-class membership
    (item 163 — a normal run never writes ``input/{process_unit,
    process_connection,node}.csv``, so that split is fixed from the
    sub-solve's :class:`FlexDataProvider` snapshot instead of disk).
    """
    if provider is None:
        raise ValueError(
            "write_v_dual_invest_by_class needs the sub-solve's FlexDataProvider (entity classes)"
        )

    # ``_resolve_inv_scale_the_objective`` returns ``1 / scale_the_objective``
    # (guarding None / non-positive → default 1e-6), exactly as the
    # node-balance writer uses it.
    inv_scale = _resolve_inv_scale_the_objective(
        scale_the_objective=scale_the_objective,
    )
    # The investment axis, as ``v_invest`` itself (item 266): the realizing solve's reduced cost of a period it
    # does not dispatch gets its row, and a dispatch-only solve writes none.  A stochastic fan solve keeps the
    # dispatch axis (``invest_dual``): its reduced costs are on the forecast branch periods.
    duals = variable_cells(
        sol, "v_invest", ("entity",),
        solve_name=solve_name, has_time=False, source="col_dual",
        value_scale=inv_scale,
        realized_periods_csv=realized_periods_csv,
        flex_data=flex_data,
        provider=provider,
        period_source="invest_dual",
    )

    classes = {
        "process_unit": _entity_class_members(provider, "process_unit"),
        "process_connection": _entity_class_members(provider, "process_connection"),
        "node": _entity_class_members(provider, "node"),
    }
    output_suffixes = {
        "process_unit": "unit",
        "process_connection": "connection",
        "node": "node",
    }

    for cls_name, members in classes.items():
        keep = [i for i, (entity,) in enumerate(duals.keys) if entity in members]
        block.variable_cells(f"v_dual_invest_{output_suffixes[cls_name]}", ("solve", "period"), ("entity",),
                             replace(duals, keys=[duals.keys[i] for i in keep], values=duals.values[keep]))


def _price_weight(flex_data: "FlexData | None", *, per_hour: bool = False) -> pl.DataFrame:
    """``(d, t, w)``, the objective weight of one unit of a per-(d,t) balance quantity
    (:func:`flextool.engine.output._prices.price_weight_dt`).

    Item 163: no work-folder CSV fallback and no caller-supplied ``rows`` domain any more — every
    production caller has ``flex_data``; a missing component on ``flex_data`` (including ``flex_data``
    itself being ``None``) counts as weight 1 (:func:`price_weight_dt` / :func:`getattr` default), not a
    disk read.
    """
    from flextool.engine.output._prices import price_weight_dt

    return price_weight_dt(flex_data, per_hour=per_hour)


def _to_price(cells: Cells, weight: pl.DataFrame, *, sign: float, inv_scale: float) -> Cells:
    """The raw duals *cells* (rows ``(period, time)``) as prices, :func:`flextool.engine.output._prices.to_price`; one without a weight is empty."""
    from flextool.engine.output._prices import to_price

    columns, rows = cells.values.shape
    long = pl.DataFrame({"__cell": np.arange(columns * rows), "d": pl.Series(cells.rows[0] * columns, dtype=pl.String),
                         "t": pl.Series(cells.rows[1] * columns, dtype=pl.String), "dual": cells.values.ravel()})
    priced = to_price(long, weight, sign=sign, inv_scale=inv_scale).sort("__cell")
    return replace(cells, values=priced["price"].to_numpy().reshape(columns, rows))


def _long_duals(cells: Cells, step_col: str) -> pl.DataFrame:
    """The node duals *cells* as ``(n, d, <step_col>, dual)`` (Utf8 keys)."""
    nodes, rows = cells.values.shape
    node, row = np.repeat(np.arange(nodes), rows), np.tile(np.arange(rows), nodes)
    return pl.DataFrame({
        "n": pl.Series([key[0] for key in cells.keys], dtype=pl.String).gather(node),
        "d": pl.Series(cells.rows[0], dtype=pl.String).gather(row),
        step_col: pl.Series(cells.rows[1], dtype=pl.String).gather(row), "dual": cells.values.ravel()})


def write_v_dual_node_balance(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    realized_dispatch_csv: Path | str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
) -> None:
    """Write ``v_dual_node_balance`` (``price_t``).

    # ─── PRICE. ─── price_t (v_dual_node_balance) ──────────────────────────────
    # price[n,d,t] = σ_row · dual[row(n,d,t)] / s / w[d,t]
    #   w[d,t] = timestep_weight[d,t] · inflation_op[d] / period_share[d] · branch_weight[d,t]
    #   row(n,d,t) = nodeBalance_eq[n,d,t]                      σ = +1
    #              | nodeBalanceCoarse_eq[n,d,b], t ∈ b         σ = +1   (node_coarse_step)
    #              | nodeBalanceBlock_eq[n,d,b],  t ∈ b         σ = +1   (period_block_time)
    #   s = scale_the_objective (live, per solve);   price = null where w = 0
    # The cost of one more MWh of demand at (n,d,t), in CUR/MWh in the price base of the cost inputs (inflation
    # and the years the period represents removed), not weighted by the timestep weight or by the branch
    # probability.  Definition: :mod:`flextool.engine.output._prices`.

    Nodes of coarse new_stepduration groups (``nodeCoarse``) and ``bind_intraperiod_blocks`` nodes
    (``nodeStateBlock``) have no per-step row; their coarse-step / block dual is broadcast to every ``(d, t)`` of
    the step (without them those nodes would have no column and ``node_prices_dt_e`` would raise a KeyError).
    The rows are the realized ``(d, t)`` of the solve in canonical order.
    """
    from flextool.engine.output._prices import node_prices

    inv_scale = _resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective)
    kw = dict(solve_name=solve_name, has_time=True, source="row_dual", value_scale=1.0,
              realized_dispatch_csv=realized_dispatch_csv, flex_data=flex_data, provider=provider)

    # Raw duals of the per-step rows, in the canonical realized row order.
    steps = variable_cells(sol, "nodeBalance_eq", ("node",), **kw)
    duals: dict[str, pl.DataFrame | None] = {"nodeBalance_eq": _long_duals(steps, "t")}
    block_cols: list[str] = []
    if flex_data is not None:
        coarse = getattr(flex_data, "node_coarse_step", None)
        if coarse is not None and coarse.height > 0:
            raw = variable_cells(sol, "nodeBalanceCoarse_eq", ("node",), **kw)
            duals["nodeBalanceCoarse_eq"] = _long_duals(raw, "b_first")
            block_cols += [key[0] for key in raw.keys]
        nsb = getattr(flex_data, "nodeStateBlock", None)
        pbt = getattr(flex_data, "period_block_time", None)
        if nsb is not None and nsb.height > 0 and pbt is not None and pbt.height > 0:
            raw = variable_cells(sol, "nodeBalanceBlock_eq", ("node",), **kw)
            duals["nodeBalanceBlock_eq"] = _long_duals(raw, "b_first")
            block_cols += [key[0] for key in raw.keys]

    prices = node_prices(duals, flex_data, inv_scale=inv_scale, weight=_price_weight(flex_data))
    nodes = [key[0] for key in steps.keys]
    nodes += [c for c in block_cols if c not in set(nodes)]
    if block_cols:
        nodes = sorted(nodes)              # deterministic node-column order once several families are present
    out = steps
    if nodes and prices.height > 0 and steps.rows[0]:
        out = Cells(steps.rows, [(n,) for n in nodes], ["str"], np.full((len(nodes), len(steps.rows[0])), np.nan))
        at = (prices.drop_nulls("price")
                    .join(pl.DataFrame({"n": nodes}).with_row_index("__node"), on="n", how="inner", maintain_order="left")
                    .join(pl.DataFrame({"d": steps.rows[0], "t": steps.rows[1]}).with_row_index("__row"), on=["d", "t"],
                          how="inner", maintain_order="left")
                    .unique(["__node", "__row"], keep="first"))
        out.values[at["__node"].to_numpy(), at["__row"].to_numpy()] = at["price"].to_numpy()
    block.variable_cells("v_dual_node_balance", ("solve", "period", "time"), ("node",), out)


def write_v_self_discharge(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None",
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
) -> None:
    """Write ``v_self_discharge``: the self-discharge of each storage node, MWh per step.

    # ─── OUTPUT. ─── v_self_discharge ─────────────────────────────────────────
    # loss[n,d,t] = (α[n,d,t]·v_state[n,d,t] + β[n,d,t]·S⁻[n,d,t])·state_unitsize[n]
    #   α, β, S⁻ as in nodeBalance_eq (flextool.engine.model._self_discharge); coarse steps / blocks: the step's
    #   total spread over its fine steps by Δt/Δ_b
    # The loss the solve's balance rows used, computed from the solve's own solution (S⁻ can be a look-ahead state
    # of the same solve, the carry or the invested start state, which the realized union of the outputs cannot
    # rebuild).  Rows: the realized (d, t) of v_state; columns: the storage nodes with a self_discharge_loss.

    A ``sol`` without a storage capacity decision that the solve makes is an error.

    No table without FlexData or without such a node.
    """
    from flextool.engine.output._solution_frames import variable_frame
    from flextool.engine.model import _self_discharge as sd
    from flextool.engine.model.core._storage_windows_handoff import chosen as solved_decisions

    if flex_data is None or flex_data.p_state_self_discharge is None or flex_data.nodeState is None:
        return None
    fd = flex_data
    storage = {str(x) for x in fd.nodeState["n"].cast(pl.Utf8).to_list()}
    nodes = sorted({str(x) for x in fd.p_state_self_discharge.frame["n"].cast(pl.Utf8).to_list()} & storage)
    if not nodes:
        return None
    state = variable_frame(sol, "v_state", ("n", "d", "t"))

    def at(frame: "pl.DataFrame | None") -> "pl.DataFrame | None":
        return None if frame is None else frame.select(pl.col(c).cast(pl.Utf8) for c in ("n", "d", "t"))

    rp_start = None
    if fd.nodeState_rp is not None and fd.nodeState_rp.height > 0:
        rp_start = variable_frame(sol, "v_state_rp_start", ("n", "d", "t"))
    chosen = solved_decisions(sol)
    start = sd.fix_start_energy(fd, chosen)
    carry = None
    roll = at(sd.roll_first(fd))
    open_start = sd.open_start_nodes(fd)
    if roll is not None and open_start is not None:
        carry = (roll.join(open_start.select(pl.col("n").cast(pl.Utf8)), on="n", how="semi")
                 .join(fd.p_roll_continue_state.frame.select(pl.col("n").cast(pl.Utf8), "value"), on="n",
                       how="inner"))
    # A later period of a roll that starts from its upper solve's plan (a given level, MWh, like the carry).
    period_start = sd.period_start_first(fd)
    if period_start is not None:
        carry = period_start if carry is None else pl.concat([carry.select("n", "d", "t", "value"), period_start])
    energy = sd.self_discharge_energy(fd, state=state, rp_start=rp_start, start=start, carry=carry,
                                      open_first=at(sd.open_first(fd)), chosen=chosen)

    # Rows and their order: those of the v_state output of this solve.
    rows = _state_rows(sol, solve_name=solve_name, realized_dispatch_csv=realized_dispatch_csv,
                       realized_periods_csv=realized_periods_csv, flex_data=flex_data, provider=provider)
    none = pl.DataFrame(schema={"n": pl.String, "d": pl.String, "t": pl.String, "value": pl.Float64})
    long = (none if energy is None else energy).select("value", node="n", period="d", time="t")
    block.variable("v_self_discharge", table_of(long, solve_name, rows, _labels("node", nodes)).filled(0.0))


def _state_rows(sol: "Solution", **options) -> pl.DataFrame:
    """``(period, time)`` of the rows of the v_state output of the solve."""
    period, time = variable_cells(sol, "v_state", ("node",), **options).rows
    return pl.DataFrame({"period": period, "time": time}, schema={"period": pl.String, "time": pl.String})


def write_v_state_rp_level(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None",
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
) -> None:
    """Write ``v_state_rp_level``: the stored level of each blended-weight storage node rebuilt on
    the timeline steps of its base periods (state units, as ``v_state``).

    # ─── OUTPUT. ─── v_state_rp_level ─────────────────────────────────────────
    # level[n,d,τ_j(b)] = v_state_inter[n,d,b] + Σ_r rp_weight[d,b,r] · (v_state[n,d,t_r(j)] − v_state[n,d,last_r])
    #   ∀ n ∈ nodeState_rp, (d,b,τ_j(b),j) ∈ rp_base_step (the j-th timeline step of base period b), d a realized
    #   period of the solve or one of its plans_to_lower_solve_periods; t_r(j) = the j-th step of block r, its last step where r is shorter than j
    # The level the representative-period storage bounds keep within [0, capacity] (rp_inter_period_max_state /
    # _min_state; whole-block or windowed envelopes bound it, so it may sit inside the bounds): the base period's
    # chain level plus the weighted deviation of its blocks from their own ends.  At the last step of b it is the
    # chain level v_state_inter[n,d,b].  Rows (solve, period, time = the base period's timeline step).

    No table without blended-weight storage or base-period steps.
    """
    from flextool.engine.output._solution_frames import variable_frame
    from flextool.engine.model._rp_level import rebuild_rp_level

    fd = flex_data
    if fd is None:
        return None
    level = rebuild_rp_level(fd, variable_frame(sol, "v_state", ("n", "d", "t")),
                             variable_frame(sol, "v_state_inter", ("n", "d", "b")))
    if level is None:
        return None
    nodes = sorted(str(x) for x in fd.nodeState_rp["n"].cast(pl.Utf8).to_list())
    realized = set(_state_rows(sol, solve_name=solve_name, realized_dispatch_csv=realized_dispatch_csv,
                               realized_periods_csv=realized_periods_csv, flex_data=flex_data, provider=provider)["period"])
    # The periods the solve hands its plans for (plans_to_lower_solve_periods) too: the plan the solves it contains
    # follow, also where the solve realises no dispatch (an investment solve).
    planned = getattr(fd, "plan_timesteps", None)
    if planned is not None and planned.height > 0:
        realized |= set(planned["period"].cast(pl.Utf8).to_list())
    level = level.filter(pl.col("d").is_in(sorted(realized)))
    if level.height == 0:
        return None
    # Rows in solve order: periods by position (``period_position``), each period's base-period steps in timeline
    # order (the row order of ``rp_base_step``).
    from flextool.engine.preprocess._step_relations import period_position

    timeline = fd.rp_base_step.select(d=pl.col("d").cast(pl.Utf8), time=pl.col("t_base").cast(pl.Utf8)).with_row_index("__k")
    level = (level.join(period_position(fd.dt).rename({"pos": "__pos"}), on="d", how="left")
             .join(timeline.unique(["d", "time"], keep="first", maintain_order=True), on=["d", "time"], how="left")
             .sort("__pos", "__k", "n", nulls_last=True))
    level = level.select("value", "time", node="n", period="d")
    block.variable("v_state_rp_level", table_of(level, solve_name, level.select("period", "time"), _labels("node", nodes)))


def write_v_storage_plan(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None",
) -> None:
    """Write ``v_storage_plan``: what an upper solve's plan set for the storages of this solve at
    its horizon ends and period ends, and how the solve met it (MWh).

    # ─── OUTPUT. ─── v_storage_plan ───────────────────────────────────────────
    # target[n,d,t]    = the target of node_balance_fix_quantity_eq_lower from a level plan (plan_fix_quantity), or
    #                    of storage_follow_quantity_ge (follow_quantity), clipped
    # floor[n,d,t]     = the floor of storage_follow_quantity_floor, clipped
    # clipped[n,d,t]   = the planned level less the target or floor used (the clipping to the capacity, W-0645)
    # level[n,d,t]     = v_state[n,d,t] · state_unitsize[n]
    # shortfall[n,d,t] = vq_follow_quantity_short[n,d,t]
    #   ∀ (n,d,t) with a plan target or floor in the solve (model.core._storage_links.plan_report)
    # Rows (solve, period, time) at those steps, which are mostly look-ahead steps of a roll (not realised);
    # columns (node, parameter).

    No table when no plan reaches the solve.
    """
    from flextool.engine.output._solution_frames import variable_frame
    from flextool.engine.model.core._storage_links import plan_report

    report = plan_report(flex_data) if flex_data is not None and flex_data.nodeState_last_dt is not None else None
    if report is None:
        return None
    keys = report.select("n", "d", "t").unique()
    state = (variable_frame(sol, "v_state", ("n", "d", "t")).join(keys, on=["n", "d", "t"], how="semi")
             .join(flex_data.p_state_unitsize.frame.select(n=pl.col("n").cast(pl.Utf8),
                                                         us=pl.col("value").cast(pl.Float64)), on="n", how="left")
             .select("n", "d", "t", parameter=pl.lit("level"),
                     value=pl.col("value") * pl.col("us").fill_null(1.0)))
    short = (variable_frame(sol, "vq_follow_quantity_short", ("n", "d", "t"))
             .select("n", "d", "t", parameter=pl.lit("shortfall"), value="value"))
    rows = pl.concat([report, state, short], how="vertical")
    order = {"target": 0, "floor": 1, "level": 2, "shortfall": 3, "clipped": 4}
    rows = rows.with_columns(_o=pl.col("parameter").replace_strict(order, return_dtype=pl.Int64)).sort(
        "d", "t", "n", "_o")
    rows = rows.select("parameter", "value", node="n", period="d", time="t")
    columns = rows.select("node", "parameter").unique(maintain_order=True)
    block.variable("v_storage_plan", table_of(rows, solve_name, rows.select("period", "time"), columns))


def write_v_dual_reserve_balance(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    realized_dispatch_csv: Path | str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
) -> None:
    """Write ``v_dual_reserve__upDown__group__period__t`` (``reserve_price_t``).

    # ─── PRICE. ─── reserve_price_t ─────────────────────────────────────────────
    # reserve_price[r,ud,g,d,t] = ( dual[reserveBalance_timeseries_eq[r,ud,g,d,t]]
    #                             + dual[reserveBalance_dynamic_eq[r,ud,g,d,t]]
    #                             + Σ_f dual[reserveBalance_{up,down}_n_1_eq[r,ud,g,f,d,t]] ) / s / (Δt[d,t] · w[d,t])
    #   w[d,t] = timestep_weight[d,t] · inflation_op[d] / period_share[d] · branch_weight[d,t];   null where w = 0
    #   a row the group does not have contributes 0;  f = failing process (row dim p_fail)
    # CUR per MW held for one hour (= CUR/MWh).  Definition: :mod:`flextool.engine.output._prices`.

    The price of a group is the cost of one more MW of every requirement of the group at once: the sum of
    the duals of all its requirement rows at the step (timeseries, dynamic, and one large-failure row per
    failing process).  The rows share the group's shortfall ``vq_reserve``, so the sum equals
    ``penalty_reserve`` when the shortfall is positive; when the group total ``v_reserve_total`` is positive
    it equals ``−dual[reserve_total_upper]``: the value of one MW from a provider that is not failing.
    The sum does not depend on how a degenerate LP splits the dual between equally large failures.
    """
    name = "v_dual_reserve__upDown__group__period__t"

    # The requirement rows of a reserve group: reserveBalance_timeseries_eq and reserveBalance_dynamic_eq
    # are indexed (r, ud, g, d, t); reserveBalance_{up,down}_n_1_eq (r, ud, g, p_fail, d, t), one row per
    # failing process, summed over p_fail.  reserve_total_upper (the group total v_reserve_total) is not a
    # requirement row: its dual is minus the sum of the duals of the rows that use the total.
    group_cols = ("reserve", "updown", "node_group")
    parts = []
    for row_name, cols in (("reserveBalance_timeseries_eq", group_cols),
                           ("reserveBalance_dynamic_eq", group_cols),
                           ("reserveBalance_up_n_1_eq", group_cols + ("p_fail",)),
                           ("reserveBalance_down_n_1_eq", group_cols + ("p_fail",))):
        part = variable_cells(
            sol, row_name, cols,
            solve_name=solve_name, has_time=True, source="row_dual",
            realized_dispatch_csv=realized_dispatch_csv,
            flex_data=flex_data,
            provider=provider,
        )
        parts.append(replace(part, keys=[key[:len(group_cols)] for key in part.keys], kinds=["str"] * len(group_cols) if part.keys else []))

    # Summed raw duals (0.0 where a group has no row of a family) → price per MW held for one hour; a
    # zero-weight step stays empty.
    inv_scale = _resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective)
    price = _to_price(added(parts, by_name=True), _price_weight(flex_data, per_hour=True), sign=1.0, inv_scale=inv_scale)
    block.variable_cells(name, ("solve", "period", "time"), group_cols, price)


def write_v_invest_fan(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None",
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
) -> None:
    """Write ``v_invest_fan`` / ``v_divest_fan``: the investment and the
    retirement of existing capacity of a fan's branch periods, weighted to its label.

    # ─── OUTPUT. ─── v_invest_fan / v_divest_fan ──────────────────────────────
    # invest_fan[e,L] = Σ_{b ∈ B(L)} pd_branch_weight[b]·v_invest[e,b]      (divest_fan: v_divest)
    #   L a period label of a stochastic fan the solve realizes the investment of (``realized_invest_periods``),
    #   B(L) its forecast-branch periods (``period__branch`` rows (L, b), b ≠ L)
    # When the investments branch (``invest_solve_branching_method`` other than ``operations_only``) every branch
    # decides its own investment and retirement (copies tied to one value in a shared period): this is the
    # probability-weighted decision of the fan, the amount whose cost the LP objective carries.  The reported
    # costs add it to the label's own (shared) decision, which is 0 then.  Rows: the realized labels;
    # columns: the entities with a branch decision.

    No table without FlexData, without a fan or without a decision in a branch period.
    """
    from flextool.engine.output._solution_frames import variable_frame
    from flextool.process_outputs._fan_labels import at_fan_labels, fan_branch_labels

    branch_of = fan_branch_labels(flex_data) if flex_data is not None else {}
    if not branch_of or flex_data.pd_branch_weight is None:
        return
    labels = set(branch_of.values())
    realized = _load_realized_invest_periods_list(realized_periods_csv, provider=provider)
    rows = [d for d in (realized if realized is not None else sorted(labels)) if d in labels]
    for var, name in (("v_invest", "v_invest_fan"), ("v_divest", "v_divest_fan")):
        chosen = variable_frame(sol, var, ("e", "d")).filter(pl.col("d").is_in(list(branch_of)))
        if chosen.height == 0:
            continue
        weighted = at_fan_labels(chosen, flex_data, "d")
        table = table_of(weighted.select("value", period="d", entity="e"), solve_name, _labels("period", rows),
                         chosen.select(entity="e").unique(maintain_order=True))
        block.variable(name, table.filled(0.0).without_negative_zero())


#: The parquets of :func:`write_v_divest_built` (output name → the quantity, per realized investment period and
#: entity; the lines also per cost line and report period).
DIVEST_BUILT_OUTPUTS: tuple[str, ...] = ("v_divest_built", "v_divested_built", "v_divest_built_lines")


def write_v_divest_built(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None",
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
) -> None:
    """Write the retirements of model-built capacity (:data:`DIVEST_BUILT_OUTPUTS`), one parquet each.

    # ─── OUTPUT. ─── v_divest_built / v_divested_built / v_divest_built_lines ───
    # divest_built[e,d]       = Σ_c v_divest_built[e,c,d]                     (units retired in d)
    # divested_built[e,d]     = v_divested_built[e,d]                         (units retired so far, counting in d)
    # divest_built_lines[e,d,line,d_report] = Σ_c v_divest_built[e,c,d]·us[e]·cdl_divest_built_lines[e,c,d,line,d_report]
    #   us = unitsize (state_unitsize for a storage node); d a period whose investment the solve realizes (a fan's
    #   branch periods at its label, weighted by pd_branch_weight)
    # The model-built capacity retired (per cohort in the LP, summed over the cohorts of an entity here) and its
    # objective term divest_built_cost_{p,n} split by cost line and the period each is reported in (CUR; the lines
    # add up to the term; the fixed cost it saves is reported from the capacity in service, calc_costs).  Rows: the
    # realized investment periods; columns: the entities with a retirable cohort (the lines: (entity, line,
    # period_report)).

    No table without FlexData or without a retirement option of model-built capacity.
    """
    if flex_data is None or getattr(flex_data, "cd_divest_built", None) is None:
        return
    _write_cohort_decisions(
        sol, solve_name=solve_name, block=block, flex_data=flex_data,
        decision=("v_divest_built_p", "v_divest_built_n"), counted=("v_divested_built_p", "v_divested_built_n"),
        lines=getattr(flex_data, "cdl_divest_built_lines", None),
        outputs=DIVEST_BUILT_OUTPUTS, realized_periods_csv=realized_periods_csv, provider=provider)


#: The parquets of :func:`write_v_extend` (output name → the quantity, per realized investment period and entity; the
#: lines also per cost line and report period).
EXTEND_OUTPUTS: tuple[str, ...] = ("v_extend", "v_extended", "v_extend_lines")


def write_v_extend(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None",
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
) -> None:
    """Write the life extensions (:data:`EXTEND_OUTPUTS`), one parquet each.

    # ─── OUTPUT. ─── v_extend / v_extended / v_extend_lines ───
    # extend[e,d]       = Σ_c v_extend[e,c,d]                          (units extended in d, starting to operate)
    # extended[e,d]     = v_extended[e,d]                              (extended units in service in d)
    # extend_lines[e,d,line,d_report] = Σ_c v_extend[e,c,d]·us[e]·cdl_extend_lines[e,c,d,line,d_report]   (CUR)
    #   us = unitsize (state_unitsize for a storage node); d a period whose investment the solve realizes (a fan's
    #   branch periods at its label, weighted by pd_branch_weight)
    # The capacity kept beyond its end of life (per parent cohort in the LP, summed here) and its objective term
    # extend_cost_{p,n} split by cost line and the period each is reported in (the lines add up to its price term;
    # its fixed cost is reported from the capacity in service, calc_costs).  Rows: the realized investment periods;
    # columns: the entities with an extension option (the lines: (entity, line, period_report)).

    No table without FlexData or without an extension option.
    """
    if flex_data is None or getattr(flex_data, "cd_extend", None) is None:
        return
    _write_cohort_decisions(
        sol, solve_name=solve_name, block=block, flex_data=flex_data,
        decision=("v_extend_p", "v_extend_n"), counted=("v_extended_p", "v_extended_n"),
        lines=getattr(flex_data, "cdl_extend_lines", None),
        outputs=EXTEND_OUTPUTS, realized_periods_csv=realized_periods_csv, provider=provider)


def _write_cohort_decisions(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData",
    decision: tuple[str, str],
    counted: tuple[str, str],
    lines: "pl.DataFrame | None",
    outputs: tuple[str, ...],
    realized_periods_csv: Path | str | None,
    provider: "object | None",
) -> None:
    """The parquets ``outputs`` of a per-cohort decision (``decision`` ``[axis, cohort, d]`` of processes and
    storage nodes) and of its per-entity aggregate (``counted`` ``[axis, d]``): the units decided in d (summed over
    the cohorts), the aggregate and the decided MW times the cost lines ``lines`` (``[e, cohort, d, line, d_report,
    value]``, a fan's branch decisions weighted to its label); rows the realized investment periods, columns the
    entities with a decision column ((entity, line, period_report) for the lines)."""
    from flextool.engine.output._solution_frames import variable_frame
    from flextool.process_outputs._fan_labels import at_fan_labels

    decided = pl.concat([variable_frame(sol, var, ("e", "cohort", "d")) for var in decision])
    counted_frame = pl.concat([variable_frame(sol, var, ("e", "d")) for var in counted])
    if decided.height == 0:
        return
    sizes = [param.frame.select(pl.col(col).cast(pl.Utf8).alias("e"), pl.col("value").alias("us"))
             for param, col in ((getattr(flex_data, "p_unitsize", None), "p"),
                                (getattr(flex_data, "p_state_unitsize", None), "n"))
             if param is not None]
    us = pl.concat(sizes).unique(subset=["e"], keep="first", maintain_order=True)

    mw = decided.join(us, on="e", how="inner").with_columns(mw=pl.col("value") * pl.col("us"))
    keys = ["e", "cohort", "d"]
    long = {
        outputs[0]: decided,
        outputs[1]: counted_frame,
    }
    realized = _load_realized_invest_periods_list(realized_periods_csv, provider=provider)
    entities = decided.select(entity="e").unique(maintain_order=True)
    rows = _labels("period", realized if realized is not None else dict.fromkeys(decided["d"].to_list()))
    for name in outputs[:2]:
        amounts = long[name].group_by("e", "d", maintain_order=True).agg(pl.col("value").sum())
        table = table_of(amounts.select("value", period="d", entity="e"), solve_name, rows, entities)
        block.variable(name, table.filled(0.0).without_negative_zero())
    if lines is not None and lines.height > 0:
        from flextool.engine.input._axis_enums import keys_utf8
        amounts = (mw.select(*keys, "mw").join(keys_utf8(lines, keys), on=keys, how="inner")
                     .group_by("e", "d", "line", "d_report", maintain_order=True)
                     .agg((pl.col("mw") * pl.col("value")).sum().alias("value")))
        amounts = at_fan_labels(amounts, flex_data, "d", ("d_report",)).filter(pl.col("d").is_in(rows["period"].to_list()))
        if amounts.height > 0:
            amounts = (amounts.group_by("d", "e", "line", "d_report", maintain_order=True).agg(pl.col("value").sum())
                              .select("line", "value", period="d", entity="e", period_report="d_report"))
            columns = amounts.select("entity", "line", "period_report").unique().sort("entity", "line", "period_report")
            table = table_of(amounts, solve_name, rows, columns)
            block.variable(outputs[2], table.filled(0.0).without_negative_zero())
