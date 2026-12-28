"""The custom writers: outputs that do not fit the plain :class:`VariableSpec` pattern (the objective, the
investment duals by entity class, the node and reserve prices, self-discharge, the representative-period level, the
storage plan, the fan, divest-built and extend decisions).

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, TYPE_CHECKING

import pandas as pd
import polars as pl

from flextool.lean_parquet import write_lean_parquet

if TYPE_CHECKING:
    import highspy
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

from flextool.process_outputs.read_highs_solution._extract import (
    _logger,
    extract_variable,
)
from flextool.process_outputs.read_highs_solution._index import (
    _load_canonical_d_order,
    _load_realized_invest_periods_list,
    _row_index_names,
)
from flextool.process_outputs.read_highs_solution._specs import (
    _resolve_inv_scale_the_objective,
)


# ---------------------------------------------------------------------------
# Custom writers for outputs that don't fit the plain VariableSpec pattern
# (scalar, entity-class split, per-period transform).
# ---------------------------------------------------------------------------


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
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    row_names_cache: "Sequence[str] | None" = None,
    row_dual: "object | None" = None,
) -> "Path | None":
    """Write ``v_dual_co2_max_cumulative__{solve}.parquet``: per realized period (row) and group (column) the dual of one more
    tonne of ``co2_max_cumulative`` for that period, in the unit of the objective per represented tonne.

    The rows of the cap are ``co2_max_cumulative[g, D]`` and, in a stochastic solve with several scenario paths,
    ``co2_max_cumulative_path[g, D, leaf]``: a total from the start of the run to the end of period D; and the same with
    ``_realized`` over the hours that the solve realizes itself.  A tonne emitted (and realized) in period d
    counts in the row of every total that ends at d or later, on every path (each path's dual carries its branch
    weight), so its dual is the sum of those rows'.  0 for a group without such a row in this solve.  No file without a
    group with a cumulative cap, or in a solve that realizes no period."""
    capped = getattr(flex_data, "group_co2_max_cumulative", None)
    periods = _load_canonical_d_order(solve_name, flex_data=flex_data)
    if capped is None or capped.height == 0 or not periods:
        return None
    place = {(g, d): k for k, (g, d) in enumerate(flex_data.co2_period_order.select(pl.col("g", "d").cast(pl.Utf8)).iter_rows())}
    price = {(d, g): 0.0 for d in periods for g in sorted(capped["g"].cast(pl.Utf8).unique())}
    for name, columns in ((f"co2_max_cumulative{rows}{path}", ("group", "last", *leaf)) for rows in ("", "_realized")
                          for path, leaf in (("", ()), ("_path", ("leaf",)))):
        duals = extract_variable(h, name, columns, solve_name=solve_name, has_time=False, has_period=False, source="row_dual",
                                 value_scale=_resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective),
                                 row_names_cache=row_names_cache, row_dual=row_dual)
        for (group, last, *_leaf), dual in duals.iloc[0].items():
            for d in periods:
                if (group, d) in place and place[group, d] <= place[group, last]:
                    price[d, group] += float(dual)
    frame = pd.Series(price).unstack().reindex(periods)
    frame.index = pd.MultiIndex.from_product([[solve_name], periods], names=["solve", "period"])
    frame.columns.name = "group"
    path = Path(output_dir) / f"v_dual_co2_max_cumulative__{solve_name}.parquet"
    write_lean_parquet(frame, path)
    return path


def write_v_obj(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    obj_offset: float = 0.0,
) -> Path:
    """Write ``v_obj__{solve}.parquet`` — objective value for this solve.

    Model writes ``total_cost.val / scale_the_objective``.  HiGHS's
    ``getObjectiveValue()`` returns the raw (scaled) value; we undo the
    scaling.  ``scale_the_objective`` is per-solve, cascade-threaded
    (item 163: no work-folder CSV fallback); ``None``/non-positive falls
    back to the legacy ``1e-6`` scalar.  ``obj_offset`` is the objective
    constant (``Problem.add_obj_constant``, scaled) that the handle's
    objective leaves out (``Solution.obj_offset``: polar-high keeps it
    out of HiGHS, and an MPS file never carries it); it is added
    back.  The autoscale-stashed objective already includes it.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inv_scale = _resolve_inv_scale_the_objective(
        scale_the_objective=scale_the_objective,
    )
    # Prefer the autoscale-stashed objective when present: Layer 2's
    # ``_push_unscaled_to_highs`` calls ``h.setSolution`` to mirror the
    # unscaled primal back onto the live solver handle, but that call
    # zeroes HiGHS's cached ``getObjectiveValue()`` (verified against
    # highspy 1.14.0).  ``_flextool_unscaled_objective`` is the obj
    # captured immediately before that ``setSolution`` and is the
    # post-Layer-2-substitution / post-user_bound_scale-unscale value.
    raw_obj = getattr(h, "_flextool_unscaled_objective", None)
    if raw_obj is None:
        raw_obj = float(h.getObjectiveValue()) + float(obj_offset)
    obj = float(raw_obj) * inv_scale
    df = pd.DataFrame(
        {"objective": [obj]},
        index=pd.Index([solve_name], name="solve"),
    )
    path = output_dir / f"v_obj__{solve_name}.parquet"
    write_lean_parquet(df, path)
    # The objective of each solve is in the solve summary printed at the end of a run (and summary_solve.csv);
    # the per-solve ``total_cost.val`` line is debug output only.
    _logger.debug("total_cost.val = %.12g", obj)
    _logger.debug("Wrote v_obj for solve '%s' -> %s (%.10g)", solve_name, path, obj)
    return path


def write_v_dual_invest_by_class(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    provider: "object | None" = None,
    realized_periods_csv: Path | str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
) -> list[Path]:
    """Write v_invest reduced costs split by entity class.

    Produces three parquet files — ``v_dual_invest_unit__{solve}``,
    ``v_dual_invest_connection__{solve}``, ``v_dual_invest_node__{solve}``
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
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ``_resolve_inv_scale_the_objective`` returns ``1 / scale_the_objective``
    # (guarding None / non-positive → default 1e-6), exactly as the
    # node-balance writer uses it.
    inv_scale = _resolve_inv_scale_the_objective(
        scale_the_objective=scale_the_objective,
    )
    # The investment axis, as ``v_invest`` itself (item 266): the realizing solve's reduced cost of a period it
    # does not dispatch gets its row, and a dispatch-only solve writes none.  A stochastic fan solve keeps the
    # dispatch axis (``invest_dual``): its reduced costs are on the forecast branch periods.
    duals = extract_variable(
        h, "v_invest", ("entity",),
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

    paths: list[Path] = []
    for cls_name, members in classes.items():
        keep = [c for c in duals.columns if c in members]
        subset = duals[keep].copy() if keep else duals.iloc[:, :0]
        # Preserve the single-level column index name for round-trip
        subset.columns.name = "entity"
        fname = f"v_dual_invest_{output_suffixes[cls_name]}__{solve_name}.parquet"
        path = output_dir / fname
        write_lean_parquet(subset, path)
        _logger.debug(
            "Wrote v_dual_invest_%s for solve '%s' -> %s (shape %s)",
            output_suffixes[cls_name], solve_name, path, subset.shape,
        )
        paths.append(path)
    return paths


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


def _wide_to_price(df: "pd.DataFrame", weight: pl.DataFrame, *, sign: float, inv_scale: float) -> "pd.DataFrame":
    """Apply :func:`flextool.engine.output._prices.to_price` to a wide ``(solve, period, time)`` × columns frame
    of raw duals; the row and column order of ``df`` is kept (a null price becomes NaN)."""
    from flextool.engine.output._prices import to_price

    if df.empty:
        return df
    flat = df.copy()
    flat.columns = range(df.shape[1])
    long = flat.stack(future_stack=True).rename("dual").reset_index()
    long.columns = ["solve", "d", "t", "__col", "dual"]
    long[["solve", "d", "t"]] = long[["solve", "d", "t"]].astype(str)
    priced = to_price(pl.from_pandas(long), weight, sign=sign, inv_scale=inv_scale).sort("__col", "solve", "d", "t")
    values = priced.to_pandas().pivot(index=["solve", "d", "t"], columns="__col", values="price")
    index = pd.MultiIndex.from_tuples([tuple(str(x) for x in i) for i in df.index], names=df.index.names)
    out = values.reindex(index=index, columns=range(df.shape[1]))
    out.index = df.index
    out.columns = df.columns
    return out.astype(float)


def _long_duals(df: "pd.DataFrame", step_col: str) -> pl.DataFrame:
    """A wide ``(solve, period, time)`` × node dual frame → ``(n, d, <step_col>, dual)`` (Utf8 keys)."""
    if df.empty:
        return pl.DataFrame(schema={"n": pl.Utf8, "d": pl.Utf8, step_col: pl.Utf8, "dual": pl.Float64})
    long = df.stack(future_stack=True).rename("dual").reset_index()
    long = long.rename(columns={"period": "d", "time": step_col, "node": "n"})[["n", "d", step_col, "dual"]]
    long[["n", "d", step_col]] = long[["n", "d", step_col]].astype(str)
    return pl.from_pandas(long)


def write_v_dual_node_balance(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    realized_dispatch_csv: Path | str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
) -> Path:
    """Write ``v_dual_node_balance__{solve}.parquet`` (``price_t``).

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

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    inv_scale = _resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective)
    kw = dict(solve_name=solve_name, has_time=True, source="row_dual", value_scale=1.0,
              realized_dispatch_csv=realized_dispatch_csv, flex_data=flex_data, provider=provider)

    # Raw duals of the per-step rows: (solve, period, time) × node, in the canonical realized row order.
    df = extract_variable(h, "nodeBalance_eq", ("node",), **kw)
    duals: dict[str, pl.DataFrame | None] = {"nodeBalance_eq": _long_duals(df, "t")}
    block_cols: list[str] = []
    if flex_data is not None:
        coarse = getattr(flex_data, "node_coarse_step", None)
        if coarse is not None and coarse.height > 0:
            raw = extract_variable(h, "nodeBalanceCoarse_eq", ("node",), **kw)
            duals["nodeBalanceCoarse_eq"] = _long_duals(raw, "b_first")
            block_cols += [str(c) for c in raw.columns]
        nsb = getattr(flex_data, "nodeStateBlock", None)
        pbt = getattr(flex_data, "period_block_time", None)
        if nsb is not None and nsb.height > 0 and pbt is not None and pbt.height > 0:
            raw = extract_variable(h, "nodeBalanceBlock_eq", ("node",), **kw)
            duals["nodeBalanceBlock_eq"] = _long_duals(raw, "b_first")
            block_cols += [str(c) for c in raw.columns]

    prices = node_prices(duals, flex_data, inv_scale=inv_scale, weight=_price_weight(flex_data))
    nodes = [str(c) for c in df.columns]
    nodes += [c for c in block_cols if c not in set(nodes)]
    if block_cols:
        nodes = sorted(nodes)              # deterministic node-column order once several families are present
    if nodes and prices.height > 0 and len(df.index) > 0:
        wide = (prices.to_pandas()
                .pivot_table(index=["d", "t"], columns="n", values="price", aggfunc="first", dropna=False))
        rows = [(str(d), str(t)) for _s, d, t in df.index]
        wide = wide.reindex(index=pd.MultiIndex.from_tuples(rows, names=["d", "t"]), columns=nodes)
        out = pd.DataFrame(wide.to_numpy(dtype=float), index=df.index, columns=pd.Index(nodes, name="node"))
    else:
        out = df

    path = output_dir / f"v_dual_node_balance__{solve_name}.parquet"
    write_lean_parquet(out, path)
    _logger.debug(
        "Wrote v_dual_node_balance for solve '%s' -> %s (shape %s)",
        solve_name, path, out.shape,
    )
    return path


def _solution_frame(names: Sequence[str], values, var: str, dims: tuple[str, ...]) -> pl.DataFrame:
    """``(*dims, value)`` (Utf8 keys) of every column ``var[…]`` of the solved LP."""
    prefix = f"{var}["
    rows = [tuple(p.strip("'") for p in name[len(prefix):-1].split(",")) + (float(v),)
            for name, v in zip(names, values) if name.startswith(prefix)]
    rows = [r for r in rows if len(r) == len(dims) + 1]
    return pl.DataFrame(rows, schema={**{c: pl.Utf8 for c in dims}, "value": pl.Float64}, orient="row")


def write_v_self_discharge(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None",
    solution: "Solution | None" = None,
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
    col_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
) -> "Path | None":
    """Write ``v_self_discharge__{solve}.parquet``: the self-discharge of each storage node, MWh per step.

    # ─── OUTPUT. ─── v_self_discharge ─────────────────────────────────────────
    # loss[n,d,t] = (α[n,d,t]·v_state[n,d,t] + β[n,d,t]·S⁻[n,d,t])·state_unitsize[n]
    #   α, β, S⁻ as in nodeBalance_eq (flextool.engine.model._self_discharge); coarse steps / blocks: the step's
    #   total spread over its fine steps by Δt/Δ_b
    # The loss the solve's balance rows used, computed from the solve's own solution (S⁻ can be a look-ahead state
    # of the same solve, the carry or the invested start state, which the realized union of the outputs cannot
    # rebuild).  Rows: the realized (d, t) of v_state; columns: the storage nodes with a self_discharge_loss.

    ``solution``: the solve's Solution, for the storage capacity it built and retired, by the variables' LP names
    (``v_invest_n``): the output adapter has put the investments of processes and storages under one name in ``h``
    (``engine.output._writer._rename_invest_columns``).  A solve with such a decision stops with an error without it.

    None (no file) without FlexData or without such a node.
    """
    from flextool.engine.model import _self_discharge as sd
    from flextool.engine.model.core._storage_windows_handoff import chosen as solved_decisions

    if flex_data is None or flex_data.p_state_self_discharge is None or flex_data.nodeState is None:
        return None
    fd = flex_data
    storage = {str(x) for x in fd.nodeState["n"].cast(pl.Utf8).to_list()}
    nodes = sorted({str(x) for x in fd.p_state_self_discharge.frame["n"].cast(pl.Utf8).to_list()} & storage)
    if not nodes:
        return None
    names = col_names_cache if col_names_cache is not None else h.allVariableNames()
    values = col_value if col_value is not None else h.getSolution().col_value
    state = _solution_frame(names, values, "v_state", ("n", "d", "t"))

    def at(frame: "pl.DataFrame | None") -> "pl.DataFrame | None":
        return None if frame is None else frame.select(pl.col(c).cast(pl.Utf8) for c in ("n", "d", "t"))

    rp_start = None
    if fd.nodeState_rp is not None and fd.nodeState_rp.height > 0:
        rp_start = _solution_frame(names, values, "v_state_rp_start", ("n", "d", "t"))
    chosen = solved_decisions(solution)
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
    state_df = extract_variable(h, "v_state", ("node",), solve_name=solve_name, has_time=True,
                                realized_dispatch_csv=realized_dispatch_csv,
                                realized_periods_csv=realized_periods_csv, flex_data=flex_data, provider=provider,
                                col_names_cache=names, col_value=values)
    rows = [(str(d), str(t)) for _s, d, t in state_df.index]
    out = pd.DataFrame(0.0, index=state_df.index, columns=pd.Index(nodes, name="node"))
    if energy is not None and len(rows) > 0:
        wide = (energy.filter(pl.col("n").is_in(nodes)).to_pandas()
                .pivot(index=["d", "t"], columns="n", values="value"))   # (n, d, t) unique: self_discharge_energy
        wide = wide.reindex(index=pd.MultiIndex.from_tuples(rows, names=["d", "t"]), columns=nodes)
        out = pd.DataFrame(wide.to_numpy(dtype=float), index=state_df.index,
                           columns=pd.Index(nodes, name="node")).fillna(0.0)
    path = Path(output_dir) / f"v_self_discharge__{solve_name}.parquet"
    write_lean_parquet(out, path)
    return path


def write_v_state_rp_level(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None",
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
    col_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
) -> "Path | None":
    """Write ``v_state_rp_level__{solve}.parquet``: the stored level of each blended-weight storage node rebuilt on
    the timeline steps of its base periods (state units, as ``v_state``).

    # ─── OUTPUT. ─── v_state_rp_level ─────────────────────────────────────────
    # level[n,d,τ_j(b)] = v_state_inter[n,d,b] + Σ_r rp_weight[d,b,r] · (v_state[n,d,t_r(j)] − v_state[n,d,last_r])
    #   ∀ n ∈ nodeState_rp, (d,b,τ_j(b),j) ∈ rp_base_step (the j-th timeline step of base period b), d a realized
    #   period of the solve or one of its plans_to_lower_solve_periods; t_r(j) = the j-th step of block r, its last step where r is shorter than j
    # The level the representative-period storage bounds keep within [0, capacity] (rp_inter_period_max_state /
    # _min_state; whole-block or windowed envelopes bound it, so it may sit inside the bounds): the base period's
    # chain level plus the weighted deviation of its blocks from their own ends.  At the last step of b it is the
    # chain level v_state_inter[n,d,b].  Rows (solve, period, time = the base period's timeline step).

    None (no file) without blended-weight storage or base-period steps.
    """
    from flextool.engine.model._rp_level import rebuild_rp_level

    fd = flex_data
    if fd is None:
        return None
    names = col_names_cache if col_names_cache is not None else h.allVariableNames()
    values = col_value if col_value is not None else h.getSolution().col_value
    level = rebuild_rp_level(fd, _solution_frame(names, values, "v_state", ("n", "d", "t")),
                             _solution_frame(names, values, "v_state_inter", ("n", "d", "b")))
    if level is None:
        return None
    nodes = sorted(str(x) for x in fd.nodeState_rp["n"].cast(pl.Utf8).to_list())
    state_df = extract_variable(h, "v_state", ("node",), solve_name=solve_name, has_time=True,
                                realized_dispatch_csv=realized_dispatch_csv,
                                realized_periods_csv=realized_periods_csv, flex_data=flex_data, provider=provider,
                                col_names_cache=names, col_value=values)
    realized = {str(d) for _s, d, _t in state_df.index}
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
    wide = level.to_pandas().pivot_table(index=["d", "time"], columns="n", values="value", sort=False)
    rows = list(dict.fromkeys(tuple(r) for r in level.select("d", "time").iter_rows()))
    wide = wide.reindex(index=pd.MultiIndex.from_tuples(rows, names=["d", "time"]), columns=nodes)
    index = pd.MultiIndex.from_tuples([(solve_name, d, t) for d, t in rows], names=state_df.index.names)
    out = pd.DataFrame(wide.to_numpy(dtype=float), index=index, columns=pd.Index(nodes, name="node"))
    path = Path(output_dir) / f"v_state_rp_level__{solve_name}.parquet"
    write_lean_parquet(out, path)
    return path


def write_v_storage_plan(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None",
    col_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
) -> "Path | None":
    """Write ``v_storage_plan__{solve}.parquet``: what an upper solve's plan set for the storages of this solve at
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

    None (no file) when no plan reaches the solve.
    """
    from flextool.engine.model.core._storage_links import plan_report

    report = plan_report(flex_data) if flex_data is not None and flex_data.nodeState_last_dt is not None else None
    if report is None:
        return None
    names = col_names_cache if col_names_cache is not None else h.allVariableNames()
    values = col_value if col_value is not None else h.getSolution().col_value
    keys = report.select("n", "d", "t").unique()
    state = (_solution_frame(names, values, "v_state", ("n", "d", "t")).join(keys, on=["n", "d", "t"], how="semi")
             .join(flex_data.p_state_unitsize.frame.select(n=pl.col("n").cast(pl.Utf8),
                                                         us=pl.col("value").cast(pl.Float64)), on="n", how="left")
             .select("n", "d", "t", parameter=pl.lit("level"),
                     value=pl.col("value") * pl.col("us").fill_null(1.0)))
    short = (_solution_frame(names, values, "vq_follow_quantity_short", ("n", "d", "t"))
             .select("n", "d", "t", parameter=pl.lit("shortfall"), value="value"))
    rows = pl.concat([report, state, short], how="vertical")
    order = {"target": 0, "floor": 1, "level": 2, "shortfall": 3, "clipped": 4}
    rows = rows.with_columns(_o=pl.col("parameter").replace_strict(order, return_dtype=pl.Int64)).sort(
        "d", "t", "n", "_o")
    wide = rows.to_pandas().pivot_table(index=["d", "t"], columns=["n", "parameter"], values="value", sort=False)
    wide.index = pd.MultiIndex.from_tuples([(solve_name, d, t) for d, t in wide.index],
                                           names=_row_index_names(has_period=True, has_time=True))
    wide.columns = wide.columns.set_names(["node", "parameter"])
    path = Path(output_dir) / f"v_storage_plan__{solve_name}.parquet"
    write_lean_parquet(wide, path)
    return path


def write_v_dual_reserve_balance(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    realized_dispatch_csv: Path | str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
) -> Path:
    """Write ``v_dual_reserve__upDown__group__period__t__{solve}.parquet`` (``reserve_price_t``).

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
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / (
        f"v_dual_reserve__upDown__group__period__t__{solve_name}.parquet"
    )

    # The requirement rows of a reserve group: reserveBalance_timeseries_eq and reserveBalance_dynamic_eq
    # are indexed (r, ud, g, d, t); reserveBalance_{up,down}_n_1_eq (r, ud, g, p_fail, d, t), one row per
    # failing process, summed over p_fail.  reserve_total_upper (the group total v_reserve_total) is not a
    # requirement row: its dual is minus the sum of the duals of the rows that use the total.
    group_cols = ("reserve", "updown", "node_group")
    df: pd.DataFrame | None = None
    for row_name, cols in (("reserveBalance_timeseries_eq", group_cols),
                           ("reserveBalance_dynamic_eq", group_cols),
                           ("reserveBalance_up_n_1_eq", group_cols + ("p_fail",)),
                           ("reserveBalance_down_n_1_eq", group_cols + ("p_fail",))):
        part = extract_variable(
            h, row_name, cols,
            solve_name=solve_name, has_time=True, source="row_dual",
            realized_dispatch_csv=realized_dispatch_csv,
            flex_data=flex_data,
            provider=provider,
        )
        if df is None:
            df = part      # the timeseries frame, also the shape of an empty output
            continue
        if part.empty:
            continue
        if len(cols) > len(group_cols):
            part = part.T.groupby(level=list(range(len(group_cols))), sort=False).sum().T
            part.columns = part.columns.set_names(list(group_cols))
        df = part if df.empty else df.add(part, fill_value=0.0)
    assert df is not None
    if not df.empty:
        df = df.sort_index(axis=1)

    if df.empty:
        write_lean_parquet(df, out_path)
        _logger.debug(
            "Wrote v_dual_reserve_balance for solve '%s' -> %s (empty)",
            solve_name, out_path,
        )
        return out_path

    # Summed raw duals (0.0 where a group has no row of a family) → price per MW held for one hour; a
    # zero-weight step stays empty.
    inv_scale = _resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective)
    df = _wide_to_price(df, _price_weight(flex_data, per_hour=True), sign=1.0,
                        inv_scale=inv_scale)

    write_lean_parquet(df, out_path)
    _logger.debug(
        "Wrote v_dual_reserve_balance for solve '%s' -> %s (shape %s)",
        solve_name, out_path, df.shape,
    )
    return out_path


def write_v_invest_fan(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None",
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
    col_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
) -> list[Path]:
    """Write ``v_invest_fan__{solve}.parquet`` / ``v_divest_fan__{solve}.parquet``: the investment and the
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

    No file without FlexData, without a fan or without a decision in a branch period.
    """
    from flextool.process_outputs._fan_labels import at_fan_labels, fan_branch_labels

    branch_of = fan_branch_labels(flex_data) if flex_data is not None else {}
    if not branch_of or flex_data.pd_branch_weight is None:
        return []
    labels = set(branch_of.values())
    names = col_names_cache if col_names_cache is not None else h.allVariableNames()
    values = col_value if col_value is not None else h.getSolution().col_value
    realized = _load_realized_invest_periods_list(realized_periods_csv, provider=provider)
    rows = [d for d in (realized if realized is not None else sorted(labels)) if d in labels]
    written: list[Path] = []
    for var, name in (("v_invest", "v_invest_fan"), ("v_divest", "v_divest_fan")):
        chosen = _solution_frame(names, values, var, ("e", "d")).filter(pl.col("d").is_in(list(branch_of)))
        if chosen.height == 0:
            continue
        weighted = at_fan_labels(chosen, flex_data, "d")
        entities = list(dict.fromkeys(chosen["e"].to_list()))
        wide = weighted.to_pandas().pivot(index="d", columns="e", values="value").reindex(index=rows, columns=entities)
        out = pd.DataFrame(wide.to_numpy(dtype=float), columns=pd.Index(entities, name="entity"),
                           index=pd.MultiIndex.from_tuples([(solve_name, d) for d in rows],
                                                           names=["solve", "period"])).fillna(0.0)
        out += 0.0
        path = Path(output_dir) / f"{name}__{solve_name}.parquet"
        write_lean_parquet(out, path)
        written.append(path)
    return written


#: The parquets of :func:`write_v_divest_built` (output name → the quantity, per realized investment period and
#: entity; the lines also per cost line and report period).
DIVEST_BUILT_OUTPUTS: tuple[str, ...] = ("v_divest_built", "v_divested_built", "v_divest_built_lines")


def write_v_divest_built(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None",
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
    col_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
) -> list[Path]:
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

    No file without FlexData or without a retirement option of model-built capacity.
    """
    if flex_data is None or getattr(flex_data, "cd_divest_built", None) is None:
        return []
    return _write_cohort_decisions(
        h, solve_name=solve_name, output_dir=output_dir, flex_data=flex_data,
        decision=("v_divest_built_p", "v_divest_built_n"), counted=("v_divested_built_p", "v_divested_built_n"),
        lines=getattr(flex_data, "cdl_divest_built_lines", None),
        outputs=DIVEST_BUILT_OUTPUTS, realized_periods_csv=realized_periods_csv, provider=provider,
        col_names_cache=col_names_cache, col_value=col_value)


#: The parquets of :func:`write_v_extend` (output name → the quantity, per realized investment period and entity; the
#: lines also per cost line and report period).
EXTEND_OUTPUTS: tuple[str, ...] = ("v_extend", "v_extended", "v_extend_lines")


def write_v_extend(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None",
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
    col_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
) -> list[Path]:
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

    No file without FlexData or without an extension option.
    """
    if flex_data is None or getattr(flex_data, "cd_extend", None) is None:
        return []
    return _write_cohort_decisions(
        h, solve_name=solve_name, output_dir=output_dir, flex_data=flex_data,
        decision=("v_extend_p", "v_extend_n"), counted=("v_extended_p", "v_extended_n"),
        lines=getattr(flex_data, "cdl_extend_lines", None),
        outputs=EXTEND_OUTPUTS, realized_periods_csv=realized_periods_csv, provider=provider,
        col_names_cache=col_names_cache, col_value=col_value)


def _write_cohort_decisions(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData",
    decision: tuple[str, str],
    counted: tuple[str, str],
    lines: "pl.DataFrame | None",
    outputs: tuple[str, ...],
    realized_periods_csv: Path | str | None,
    provider: "object | None",
    col_names_cache: Sequence[str] | None,
    col_value: "object | None",
) -> list[Path]:
    """The parquets ``outputs`` of a per-cohort decision (``decision`` ``[axis, cohort, d]`` of processes and
    storage nodes) and of its per-entity aggregate (``counted`` ``[axis, d]``): the units decided in d (summed over
    the cohorts), the aggregate and the decided MW times the cost lines ``lines`` (``[e, cohort, d, line, d_report,
    value]``, a fan's branch decisions weighted to its label); rows the realized investment periods, columns the
    entities with a decision column ((entity, line, period_report) for the lines)."""
    from flextool.process_outputs._fan_labels import at_fan_labels

    names = col_names_cache if col_names_cache is not None else h.allVariableNames()
    values = col_value if col_value is not None else h.getSolution().col_value
    decided = pl.concat([_solution_frame(names, values, var, ("e", "cohort", "d")) for var in decision])
    counted_frame = pl.concat([_solution_frame(names, values, var, ("e", "d")) for var in counted])
    if decided.height == 0:
        return []
    sizes = [param.frame.select(pl.col(col).cast(pl.Utf8).alias("e"), pl.col("value").alias("us"))
             for param, col in ((getattr(flex_data, "p_unitsize", None), "p"),
                                (getattr(flex_data, "p_state_unitsize", None), "n"))
             if param is not None]
    us = pl.concat(sizes).unique(subset=["e"], keep="first", maintain_order=True)

    mw = decided.join(us, on="e", how="inner").with_columns(mw=pl.col("value") * pl.col("us"))
    keys = ["e", "cohort", "d"]
    long = {
        outputs[0]: decided.group_by("e", "d", maintain_order=True).agg(pl.col("value").sum()),
        outputs[1]: counted_frame,
    }
    realized = _load_realized_invest_periods_list(realized_periods_csv, provider=provider)
    entities = list(dict.fromkeys(decided["e"].to_list()))
    rows = realized if realized is not None else list(dict.fromkeys(decided["d"].to_list()))
    written: list[Path] = []
    for name in outputs[:2]:
        frame = long[name]
        wide = (frame.to_pandas().pivot_table(index="d", columns="e", values="value", aggfunc="sum")
                if frame.height > 0 else pd.DataFrame())
        wide = wide.reindex(index=rows, columns=entities)
        out = pd.DataFrame(wide.to_numpy(dtype=float), columns=pd.Index(entities, name="entity"),
                           index=pd.MultiIndex.from_tuples([(solve_name, d) for d in rows],
                                                           names=["solve", "period"])).fillna(0.0)
        out += 0.0
        path = Path(output_dir) / f"{name}__{solve_name}.parquet"
        write_lean_parquet(out, path)
        written.append(path)
    if lines is not None and lines.height > 0:
        from flextool.engine.input._axis_enums import keys_utf8
        amounts = (mw.select(*keys, "mw").join(keys_utf8(lines, keys), on=keys, how="inner")
                     .group_by("e", "d", "line", "d_report", maintain_order=True)
                     .agg((pl.col("mw") * pl.col("value")).sum().alias("value")))
        amounts = at_fan_labels(amounts, flex_data, "d", ("d_report",)).filter(pl.col("d").is_in(rows))
        if amounts.height > 0:
            wide = amounts.to_pandas().pivot_table(index="d", columns=["e", "line", "d_report"], values="value",
                                                   aggfunc="sum")
            wide = wide.reindex(index=rows)
            out = pd.DataFrame(wide.to_numpy(dtype=float),
                               columns=pd.MultiIndex.from_tuples(list(wide.columns),
                                                                 names=["entity", "line", "period_report"]),
                               index=pd.MultiIndex.from_tuples([(solve_name, d) for d in rows],
                                                               names=["solve", "period"])).fillna(0.0)
            out += 0.0
            path = Path(output_dir) / f"{outputs[2]}__{solve_name}.parquet"
            write_lean_parquet(out, path)
            written.append(path)
    return written
