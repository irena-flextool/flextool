"""The smallest model that solves: one unit from a commodity node to a demand.

* Node ``elec`` with a demand of 50 MW in each of two 1-h steps; commodity node ``gas`` at 10 CUR/MWh.
* Unit ``u``: gas -> elec, unit size 100 MW, efficiency 1, so v_flow = 0.5 in both steps.

Objective: 2 · 0.5 · 100 · 10 = 1 000 CUR of fuel, no slack.
"""
from __future__ import annotations

import polars as pl
from polar_high import Param
from flextool.engine.preprocess.flex_data import FlexData


def data() -> FlexData:
    dt = pl.DataFrame({"d": ["p2020", "p2020"], "t": ["t01", "t02"]})
    p_step_duration = Param(("d", "t"),
        pl.DataFrame({"d": ["p2020"]*2, "t": ["t01", "t02"], "value": [1.0, 1.0]}))
    p_timestep_weight = Param(("d", "t"),
        pl.DataFrame({"d": ["p2020"]*2, "t": ["t01", "t02"], "value": [1.0, 1.0]}))
    p_inflation_op = Param(("d",), pl.DataFrame({"d": ["p2020"], "value": [1.0]}))
    p_period_share = Param(("d",), pl.DataFrame({"d": ["p2020"], "value": [1.0]}))

    nodeBalance = pl.DataFrame({"n": ["elec"]})
    nodeBalance_dt = nodeBalance.join(dt, how="cross")
    p_inflow = Param(("n", "d", "t"),
        pl.DataFrame({"n": ["elec"]*2, "d": ["p2020"]*2,
                       "t": ["t01", "t02"], "value": [-50.0, -50.0]}))
    p_penalty_up = Param(("n", "d", "t"),
        pl.DataFrame({"n": ["elec"]*2, "d": ["p2020"]*2,
                       "t": ["t01", "t02"], "value": [1e9, 1e9]}))
    p_penalty_down = Param(("n", "d", "t"),
        pl.DataFrame({"n": ["elec"]*2, "d": ["p2020"]*2,
                       "t": ["t01", "t02"], "value": [1e9, 1e9]}))

    pss = pl.DataFrame({"p": ["u"], "source": ["gas"], "sink": ["elec"]})
    pss_eff = pss.clone()
    pss_noEff = pl.DataFrame(schema={"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8})
    pss_dt = pss.join(dt, how="cross")
    flow_to_n = pss.with_columns(n=pl.col("sink"))

    flow_from_commodity_eff = pl.DataFrame(
        {"p": ["u"], "source": ["gas"], "sink": ["elec"], "c": ["GAS_COM"]})
    flow_from_commodity_noEff = pl.DataFrame(
        schema={"p": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8, "c": pl.Utf8})

    p_unitsize = Param(("p",), pl.DataFrame({"p": ["u"], "value": [100.0]}))
    p_flow_upper = Param(("p", "source", "sink", "d", "t"),
        pl.DataFrame({"p": ["u"]*2, "source": ["gas"]*2, "sink": ["elec"]*2,
                       "d": ["p2020"]*2, "t": ["t01", "t02"],
                       "value": [1.0, 1.0]}))
    p_slope = Param(("p", "d", "t"),
        pl.DataFrame({"p": ["u"]*2, "d": ["p2020"]*2,
                       "t": ["t01", "t02"], "value": [1.0, 1.0]}))
    p_commodity_price = Param(("c", "d", "t"),
        pl.DataFrame({"c": ["GAS_COM"]*2, "d": ["p2020"]*2,
                       "t": ["t01", "t02"], "value": [10.0, 10.0]}))

    return FlexData(
        dt=dt,
        p_step_duration=p_step_duration,
        p_timestep_weight=p_timestep_weight,
        p_inflation_op=p_inflation_op,
        p_period_share=p_period_share,
        nodeBalance=nodeBalance,
        nodeBalance_dt=nodeBalance_dt,
        p_inflow=p_inflow,
        p_penalty_up=p_penalty_up,
        p_penalty_down=p_penalty_down,
        process_source_sink=pss,
        process_source_sink_eff=pss_eff,
        process_source_sink_noEff=pss_noEff,
        pss_dt=pss_dt,
        flow_to_n=flow_to_n,
        flow_from_commodity_eff=flow_from_commodity_eff,
        flow_from_commodity_noEff=flow_from_commodity_noEff,
        p_unitsize=p_unitsize,
        p_flow_upper=p_flow_upper,
        p_slope=p_slope,
        p_commodity_price=p_commodity_price,
    )
