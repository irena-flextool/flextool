"""The period price of the ``balance_within_period`` nodes (``price_period``, table ``node_prices_d_e``)."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import pandas as pd
import polars as pl

from flextool.engine.output._prices import node_period_prices
from flextool.lean_parquet import write_lean_parquet
from flextool.process_outputs.read_highs_solution import (
    _divide_by_row_scaler,
    _load_canonical_d_order,
    _resolve_inv_scale_the_objective,
    _solution_frame,
)

if TYPE_CHECKING:
    import highspy

    from flextool.engine.preprocess.flex_data import FlexData


def write_v_dual_node_balance_period(
    h: "highspy.Highs",
    *,
    solve_name: str,
    output_dir: Path | str,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    row_names_cache: Sequence[str] | None = None,
    row_dual: "object | None" = None,
) -> "Path | None":
    """Write ``v_dual_node_balance_period__{solve}.parquet`` (``price_period``) of the ``balance_within_period`` nodes.

    # ─── PRICE. ─── price_period (v_dual_node_balance_period) ─────────────────
    # price[n,d] = dual[nodeBalancePeriod_eq[n,d]] / s / w[d]
    #   w[d] = inflation_op[d] / period_share[d] · pd_branch_weight[d];   price = null where w = 0
    #   then ÷ node_capacity_for_scaling[n,d] (1 today)
    # The cost of one more MWh of the period's demand.  Definition: :mod:`flextool.engine.output._prices`.

    Rows: the solve's realized dispatch periods (canonical order) that have a period row; columns: the nodes with
    a row.  A cell without a row (the base period of a split realization roll, whose cells the branch periods'
    rows sum) is null, never 0.  None (no file) without such a row in a realized period.
    """
    nbp = getattr(flex_data, "nodeBalancePeriod", None)
    if flex_data is None or nbp is None or nbp.height == 0:
        return None
    periods = _load_canonical_d_order(solve_name, flex_data=flex_data) or []
    names = row_names_cache if row_names_cache is not None else h.getLp().row_names_
    values = row_dual if row_dual is not None else h.getSolution().row_dual
    raw = (_solution_frame(names, values, "nodeBalancePeriod_eq", ("n", "d"))
           .rename({"value": "dual"})
           .filter(pl.col("d").is_in(periods)))
    if raw.height == 0:
        return None
    inv_scale = _resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective)
    prices = node_period_prices(raw, flex_data, inv_scale=inv_scale)
    nodes = list(dict.fromkeys(raw["n"].to_list()))
    rows = [d for d in periods if d in set(raw["d"].to_list())]
    wide = (prices.to_pandas()
            .pivot_table(index="d", columns="n", values="price", aggfunc="first", dropna=False)
            .reindex(index=rows, columns=nodes))
    index = pd.MultiIndex.from_tuples([(solve_name, d) for d in rows], names=["solve", "period"])
    out = pd.DataFrame(wide.to_numpy(dtype=float), index=index, columns=pd.Index(nodes, name="node"))
    out = _divide_by_row_scaler(out, solve_name=solve_name, flex_data=flex_data)

    path = Path(output_dir) / f"v_dual_node_balance_period__{solve_name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_lean_parquet(out, path)
    return path
