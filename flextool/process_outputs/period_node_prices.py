"""The period price of the ``balance_within_period`` nodes (``price_period``, table ``node_prices_d_e``)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.output._prices import node_duals, node_period_prices
from flextool.process_outputs.read_highs_solution import (
    _load_canonical_d_order,
    _resolve_inv_scale_the_objective,
)
from flextool.process_outputs.read_highs_solution._writers import table_of

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs.roll_store import RollBlock


def write_v_dual_node_balance_period(
    sol: "Solution",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
) -> None:
    """Write ``v_dual_node_balance_period`` (``price_period``) of the ``balance_within_period`` nodes.

    # ─── PRICE. ─── price_period (v_dual_node_balance_period) ─────────────────
    # price[n,d] = dual[nodeBalancePeriod_eq[n,d]] / s / w[d]
    #   w[d] = inflation_op[d] / period_share[d] · pd_branch_weight[d];   price = null where w = 0
    # The cost of one more MWh of the period's demand.  Definition: :mod:`flextool.engine.output._prices`.

    Rows: the solve's realized dispatch periods (canonical order) that have a period row; columns: the nodes with
    a row.  A cell without a row (the base period of a split realization roll, whose cells the branch periods'
    rows sum) is empty, never 0.  No table without such a row in a realized period.
    """
    nbp = getattr(flex_data, "nodeBalancePeriod", None)
    if flex_data is None or nbp is None or nbp.height == 0:
        return
    periods = _load_canonical_d_order(solve_name, flex_data=flex_data) or []
    raw = node_duals(sol, "nodeBalancePeriod_eq", ("n", "d"))
    if raw is None:
        return
    raw = raw.filter(pl.col("d").is_in(periods))
    if raw.height == 0:
        return
    inv_scale = _resolve_inv_scale_the_objective(scale_the_objective=scale_the_objective)
    prices = node_period_prices(raw, flex_data, inv_scale=inv_scale)
    nodes = list(dict.fromkeys(raw["n"].to_list()))
    given = set(raw["d"].to_list())
    rows = pl.DataFrame({"period": [d for d in periods if d in given]}, schema={"period": pl.String})
    out = table_of(prices.select(period="d", node="n", value="price"), solve_name, rows, pl.DataFrame({"node": nodes}, schema={"node": pl.String}))
    block.variable("v_dual_node_balance_period", out)
