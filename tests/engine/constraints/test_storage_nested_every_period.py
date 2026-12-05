"""A nested fix_quantity / fix_usage holds at the end of every period of the lower solve, not only its last one.

Toy lower solve (built FlexData): two periods d1 (t01, t02) and d2 (t03, t04), hourly; storage ``s`` (10 MWh,
starts full, bind_forward_only) discharges through ``discharge_p`` to node ``n``, which needs 2 MWh at t02 and 1 MWh
at t03 and at t04 (t01, the solve's first step, has no state change).  The upper solve's steps: tu1 = d1, tu2 = d2.

Before, both families joined ``period_last`` (d2 only): the end of d1 was neither fixed nor capped, so a lower solve
over several periods could use more in its earlier periods than the upper solve planned.
"""
from __future__ import annotations

import polars as pl
import pytest

from polar_high import Param
from flextool.engine.preprocess.flex_data import FlexData

from tests.engine._lp_rows import row_bounds

from .conftest import _solve, _time_axes

_STEPS = {"d1": ["t01", "t02"], "d2": ["t03", "t04"]}
_DEMAND = {"t02": 2.0, "t03": 1.0, "t04": 1.0}


def _dt() -> pl.DataFrame:
    return pl.DataFrame([(d, t) for d, ts in _STEPS.items() for t in ts], schema=["d", "t"], orient="row")


def _lower(**handoff) -> FlexData:
    periods = list(_STEPS)
    _dt0, p_step, p_rp, p_infl, p_psh = _time_axes(periods, 2)
    dt = _dt()
    p_step, p_rp = (Param(("d", "t"), dt.with_columns(value=pl.lit(1.0))) for _ in range(2))
    nb = pl.DataFrame({"n": ["n", "s"]})
    nb_dt = nb.join(dt, how="cross")
    p_inflow = Param(("n", "d", "t"), nb_dt.with_columns(
        value=pl.when(pl.col("n") == "n").then(-pl.col("t").replace_strict(_DEMAND, default=0.0))
        .otherwise(0.0)))
    pen = Param(("n", "d", "t"), nb_dt.with_columns(value=pl.lit(1e6)))
    node_state = pl.DataFrame({"n": ["s"]})
    ns_dt = node_state.join(dt, how="cross")
    first = ns_dt.group_by("n", "d", maintain_order=True).first()
    last = ns_dt.group_by("n", "d", maintain_order=True).last()
    per_d = pl.DataFrame({"n": ["s", "s"], "d": periods})
    # t_previous of a period's first step is the period's own last step; t_previous_within_solve crosses periods.
    dtttdt = pl.DataFrame({
        "d": ["d1", "d1", "d2", "d2"], "t": ["t01", "t02", "t03", "t04"],
        "t_previous": ["t02", "t01", "t04", "t03"], "t_previous_within_timeset": ["t02", "t01", "t04", "t03"],
        "d_previous": ["d2", "d1", "d1", "d2"], "t_previous_within_solve": ["t04", "t01", "t02", "t03"]})
    pss = pl.DataFrame({"p": ["discharge_p"], "source": ["s"], "sink": ["n"]})
    pss_dt = pss.join(dt, how="cross")
    return FlexData(
        dt=dt, p_step_duration=p_step, p_timestep_weight=p_rp, p_inflation_op=p_infl, p_period_share=p_psh,
        nodeBalance=nb, nodeBalance_dt=nb_dt, p_inflow=p_inflow, p_penalty_up=pen, p_penalty_down=pen,
        nodeState=node_state, nodeState_dt=ns_dt, nodeState_first_dt=first.select("n", "d", "t"),
        nodeState_last_dt=last.select("n", "d", "t"),
        p_state_unitsize=Param(("n",), pl.DataFrame({"n": ["s"], "value": [10.0]})),
        p_state_upper=Param(("n", "d"), per_d.with_columns(value=pl.lit(1.0))),
        p_state_self_discharge=Param(("n",), pl.DataFrame({"n": ["s"], "value": [0.0]})),
        p_state_existing_capacity=Param(("n", "d"), per_d.with_columns(value=pl.lit(10.0))),
        p_state_start=Param(("n", "d"), per_d.with_columns(value=pl.lit(1.0))),
        dtttdt=dtttdt, storage_bind_forward_only=node_state, storage_fix_start=node_state,
        dtttdt_forward_only=dtttdt.sort("d", "t").slice(1),
        process_source_sink=pss, process_source_sink_eff=pss.clone(),
        process_source_sink_noEff=pss.clear(), pss_dt=pss_dt, flow_to_n=pss.with_columns(n=pl.col("sink")),
        flow_from_commodity_eff=pss.with_columns(c=pl.lit("c_s")),
        flow_from_commodity_noEff=pss.with_columns(c=pl.lit("c_s")).clear(),
        p_unitsize=Param(("p",), pl.DataFrame({"p": ["discharge_p"], "value": [1.0]})),
        p_flow_upper=Param(("p", "source", "sink", "d", "t"), pss_dt.with_columns(value=pl.lit(100.0))),
        p_slope=Param(("p", "d", "t"), dt.with_columns(p=pl.lit("discharge_p"), value=pl.lit(1.0))
                      .select("p", "d", "t", "value")),
        p_commodity_price=Param(("c", "d", "t"), dt.with_columns(c=pl.lit("c_s"), value=pl.lit(0.0))
                                .select("c", "d", "t", "value")),
        period_branch=pl.DataFrame({"d_upper": periods, "d": periods}),
        period_last=pl.DataFrame({"d": ["d2"]}),
        dtt_timeline_matching=pl.DataFrame({"d": ["d1", "d1", "d2", "d2"], "t": ["t01", "t02", "t03", "t04"],
                                            "t_upper": ["tu1", "tu1", "tu2", "tu2"]}),
        **handoff)


def _upper(values: dict[str, float]) -> tuple[pl.DataFrame, Param]:
    keys = pl.DataFrame({"n": ["s", "s"], "d": ["d1", "d2"], "t": ["tu1", "tu2"]})
    return keys, Param(("n", "d", "t"), keys.with_columns(value=pl.Series([values["tu1"], values["tu2"]])))


def test_fix_usage_caps_every_period() -> None:
    """Upper usage 1 MWh in d1 and 5 MWh in d2: rows at (s, d1, t02) ≤ 1 and (s, d2, t04) ≤ 5.  The lower solve
    discharges 1 MWh in d1 (1 MWh of d1's demand from the slack: objective 1e6) and 2 MWh in d2.  Before: d1 had no
    row, 2 MWh were discharged in d1 and the objective was 0."""
    keys, cap = _upper({"tu1": 1.0, "tu2": 5.0})
    pb, sol = _solve(_lower(n_fix_storage_usage=pl.DataFrame({"n": ["s"]}), ndt_fix_storage_usage=keys,
                            p_fix_storage_usage=cap))
    assert sol.optimal
    rows = row_bounds(pb, "node_storage_usage_fix_le")
    assert {k: v[1] for k, v in rows.items()} == {"node_storage_usage_fix_le[s,d1,t02]": pytest.approx(1.0),
                                                   "node_storage_usage_fix_le[s,d2,t04]": pytest.approx(5.0)}
    flow = {t: v for _p, _s, _k, _d, t, v in sol.value("v_flow").iter_rows()}
    assert flow["t02"] == pytest.approx(1.0) and flow["t03"] + flow["t04"] == pytest.approx(2.0)
    assert sol.obj == pytest.approx(1e6, rel=1e-6)


def test_fix_quantity_fixes_every_period_end() -> None:
    """Upper levels 5 MWh at the end of d1 and 3 MWh at the end of d2: v_state · 10 = 5 at (s, d1, t02) and 3 at
    (s, d2, t04).  Before: only d2's end was fixed."""
    keys, level = _upper({"tu1": 5.0, "tu2": 3.0})
    pb, sol = _solve(_lower(n_fix_storage_quantity=pl.DataFrame({"n": ["s"]}), ndt_fix_storage_quantity=keys,
                            p_fix_storage_quantity=level))
    assert sol.optimal
    rows = row_bounds(pb, "node_balance_fix_quantity_eq_lower")
    assert {k: v[0] for k, v in rows.items()} == {
        "node_balance_fix_quantity_eq_lower[s,d1,t02]": pytest.approx(5.0),
        "node_balance_fix_quantity_eq_lower[s,d2,t04]": pytest.approx(3.0)}
    state = {(d, t): v for _n, d, t, v in sol.value("v_state").iter_rows()}
    assert state[("d1", "t02")] * 10 == pytest.approx(5.0)
    assert state[("d2", "t04")] * 10 == pytest.approx(3.0)
