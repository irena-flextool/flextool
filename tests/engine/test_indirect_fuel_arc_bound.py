"""Indirect (multi-flow) unit capacity: the SUM of outputs is capped, and
the loose fuel-arc bound must never be the binding limit.

Unit capacity (``existing`` + invest − divest) is "the maximum sum of
output flows".  For an indirect (``nvar``) unit that is ``maxOutputSum``::

    Σ_k out_k (+ Σ_k reserve_up_k) − invest + divest ≤ existing · availability

(``maxOutputSum_online_<kind>``: ``Σ_k out_k ≤ v_online · availability``),
on top of the per-arc caps ``out_k ≤ capacity · max_share_of_capacity_k``
(``maxFlow``).  The input (fuel) arcs carry the input limit
``input_share_max · L · availability · capacity`` (default share 1: a
loose solver-region bound — see ``test_input_share.py``).  The fuel is
tied to the outputs by ``conversion_indirect``::

    Σ_s src_conv_s · in_s = slope · Σ_k sink_conv_k · out_k

so the largest fuel any single input arc can ever be asked for is::

    in_s ≤ capacity · slope · W / src_conv_s

with ``W = max Σ_k sink_conv_k · x_k`` s.t. ``Σ x_k ≤ 1``,
``x_k ≤ max_share_of_capacity_k`` (outputs filled in descending
``sink_conv``).  The bound used to be ``slope · capacity`` (enough fuel for
ONE output at full capacity).  With several outputs — or with a
``conversion_flow_coeff`` above 1 on an output — the loose bound became
the binding constraint and silently capped the unit (and in investment
solves, where the fuel bound is loose, the sum of outputs was not capped
at all).

The fixtures use the ``coal_chp`` unit from ``tests.json`` (existing
1000 MW, efficiency 0.9, outputs ``west`` + ``heat``, input
``coal_market``) with its ratio-fixing user constraint switched off.
"""
from __future__ import annotations


import polars as pl
import pytest

from flextool.input_data import MapValue
from tests.engine._unit_db import CHP_CHAIN, b64, demand, no_ratio_constraint, solve


UNIT = "coal_chp"
FUEL_NODE = "coal_market"
CAPACITY = 1000.0
EFFICIENCY = 0.9
SINK_CONV = {"west": 2.0, "heat": 0.5}
SRC_CONV = 0.8
# W / src_conv: with capacity coefficients 1 the whole capacity goes to
# the output with the largest conversion coefficient (W = max sink_conv).
FUEL_FACTOR = max(SINK_CONV.values()) / SRC_CONV
# Demands of the main fixture: west (penalty 900 €/MWh) is served first,
# heat (penalty 100 €/MWh, demand = capacity) gets what is left of the
# SUM cap.  Per-arc caps alone would serve both in full.
WEST_DEMAND = 700.0
HEAT_DEMAND = CAPACITY


@pytest.fixture(scope="module")
def solved_step(tmp_path_factory: pytest.TempPathFactory):
    """``tests.json`` + an override alternative making the coal_chp unit
    a 2-output indirect unit with non-unit conversion coefficients whose
    combined demand exceeds its capacity.
    """
    values = no_ratio_constraint() + [demand("west", WEST_DEMAND),
                            demand("heat", HEAT_DEMAND)]
    for sink, conv in SINK_CONV.items():
        values.append(["unit__outputNode", [UNIT, sink],
                       "conversion_flow_coeff", b64(conv, "float")])
    values.append(["unit__inputNode", [UNIT, FUEL_NODE],
                   "conversion_flow_coeff", b64(SRC_CONV, "float")])
    return solve(tmp_path_factory, alt="indirect_fuel_bound", values=values, base_chain=CHP_CHAIN)


def _unitsize(fd) -> float:
    return float(fd.p_unitsize.frame
                 .filter(pl.col("p") == UNIT)["value"][0])


def test_unit_is_indirect(solved_step) -> None:
    """Guard: the scenario really exercises the indirect (nvar) path."""
    fd = solved_step.flex_data
    assert fd.process_indirect is not None
    assert UNIT in fd.process_indirect["p"].cast(pl.Utf8).to_list()


def test_fuel_arc_bound_covers_conversion_equation(solved_step) -> None:
    """``p_flow_upper`` on the fuel arc equals the conversion-implied
    maximum ``slope · cap · W / src_conv`` (per unit of unitsize) — not
    ``slope · cap`` and not ``slope · cap · n_outputs``.
    """
    fd = solved_step.flex_data
    us = _unitsize(fd)
    rows = (fd.p_flow_upper.frame
            .with_columns(pl.col(c).cast(pl.Utf8)
                          for c in ("p", "source", "sink"))
            .filter((pl.col("p") == UNIT) & (pl.col("source") == FUEL_NODE)
                    & (pl.col("sink") == UNIT)))
    assert rows.height > 0, "no p_flow_upper rows for the fuel arc"
    expected = CAPACITY / us / EFFICIENCY * FUEL_FACTOR
    assert rows["value"].to_list() == pytest.approx(
        [expected] * rows.height, rel=1e-9)


def _flows(step) -> pl.DataFrame:
    return (step.solution.value("v_flow")
            .with_columns(pl.col(c).cast(pl.Utf8)
                          for c in ("p", "source", "sink")))


def _out(flow: pl.DataFrame, sink: str) -> pl.DataFrame:
    out = flow.filter((pl.col("p") == UNIT) & (pl.col("source") == UNIT)
                      & (pl.col("sink") == sink)).sort("d", "t")
    assert out.height > 0, f"no v_flow rows for {UNIT}->{sink}"
    return out


def test_sum_of_outputs_reaches_capacity(solved_step) -> None:
    """Combined demand (700 + 1000) exceeds the capacity: the SUM of the
    outputs must equal the capacity in every timestep — west (high
    penalty) at its demand, heat taking the remaining 300 MW — and the
    fuel arc must deliver exactly what conversion_indirect asks for (it
    must not be the binding limit)."""
    us = _unitsize(solved_step.flex_data)
    flow = _flows(solved_step)
    west = _out(flow, "west")["value"] * us
    heat = _out(flow, "heat")["value"] * us
    n = west.len()
    assert west.to_list() == pytest.approx([WEST_DEMAND] * n, rel=1e-6)
    assert heat.to_list() == pytest.approx(
        [CAPACITY - WEST_DEMAND] * n, rel=1e-6), (
        "heat output exceeds what the SUM capacity cap leaves after west")
    assert (west + heat).to_list() == pytest.approx([CAPACITY] * n,
                                                    rel=1e-6)
    fuel = flow.filter((pl.col("p") == UNIT)
                       & (pl.col("source") == FUEL_NODE)
                       & (pl.col("sink") == UNIT))
    expected_fuel = (SINK_CONV["west"] * WEST_DEMAND
                     + SINK_CONV["heat"] * (CAPACITY - WEST_DEMAND)
                     ) / EFFICIENCY / SRC_CONV
    assert (fuel["value"] * us).to_list() == pytest.approx(
        [expected_fuel] * fuel.height, rel=1e-6)


def test_max_output_sum_rows_emitted(solved_step) -> None:
    """Structural: one ``maxOutputSum`` row per (unit, d, t) — not one
    per output arc — with RHS = existing count (availability 1)."""
    from polar_high import Problem

    from flextool.engine import build_flextool

    fd = solved_step.flex_data
    pb = Problem()
    build_flextool(pb, fd)
    assert pb.cstr_row_count("maxOutputSum") == fd.dt.height
    assert "maxOutputSum_negCap" not in set(pb.cstr_names())


# ── Delay: one input step can feed a heavier-weighted output step ───────
class _StubSource:
    """Minimal InputSource exposing only the explicit values of ``unit.delay``, by unit."""

    def __init__(self, delay: dict[str, MapValue | float]) -> None:
        self._delay = delay

    def explicit_values(self, entity_class: str, parameter_name: str) -> dict[tuple[str, ...], MapValue | float]:
        if (entity_class, parameter_name) == ("unit", "delay"):
            return {(unit,): value for unit, value in self._delay.items()}
        raise KeyError((entity_class, parameter_name))


def test_delay_fuel_factor() -> None:
    """``delay_factor = 1 / max(weight)``: a 0.25/0.75 split lets one input
    step carry 1/0.75 of the steady-state fuel; a scalar delay (single
    duration, weight 1) leaves the bound unchanged."""
    from flextool.engine.preprocess.params._derived._arc_capacity import _delay_fuel_factor_lf

    weighted = _StubSource({"u_split": MapValue("delay_duration", "float", [1.0, 2.0], [0.25, 0.75])})
    got = dict(_delay_fuel_factor_lf(weighted)
               .with_columns(pl.col("p").cast(pl.Utf8)).collect().iter_rows())
    assert got == pytest.approx({"u_split": 1.0 / 0.75})

    single = _StubSource({"u_single": 3.0})
    got = dict(_delay_fuel_factor_lf(single)
               .with_columns(pl.col("p").cast(pl.Utf8)).collect().iter_rows())
    assert got == pytest.approx({"u_single": 1.0})


# ── Indirect output arcs honour max_share_of_capacity ──────────────────────
def test_indirect_output_max_share_of_capacity_is_enforced(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """``coal_chp_extraction`` sets ``max_share_of_capacity = 0.8`` on the
    electricity output (west), whose demand peaks at 870 MW.  With heat
    demand switched off the SUM cap (1000 MW) is slack, so the per-arc
    cap is the only limit: west must stop at 0.8 · 1000 = 800 MW
    (maxToSink) — and must actually reach it, i.e. neither the per-output
    coefficient may be dropped nor may the fuel arc cap the unit below it
    (it used to pin west at 470 MW)."""
    step = solve(
        tmp_path_factory, alt="indirect_capcoef_no_heat",
        values=[demand("heat", 0.0)],
        base_chain=CHP_CHAIN + ["coal_chp_extraction"])
    us = _unitsize(step.flex_data)
    flow = _flows(step)
    assert float((_out(flow, "heat")["value"] * us).max()) == pytest.approx(
        0.0, abs=1e-6)
    west = _out(flow, "west")
    assert float(west["value"].max()) * us == pytest.approx(0.8 * CAPACITY,
                                                            rel=1e-6)


# ── Sum cap against BUILT capacity in an investment solve ───────────────
INV_WEST = 600.0
INV_HEAT = 300.0


def test_sum_cap_binds_against_invested_capacity(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Greenfield coal_chp (existing 0, invest allowed, cheap).  Serving
    west 600 MW + heat 300 MW needs 900 MW of BUILT capacity — the sum
    of the outputs — not max(600, 300) = 600 MW as per-arc caps alone
    would allow (and the loose fuel bound does not cap investment
    solves)."""
    values = no_ratio_constraint() + [
        demand("west", INV_WEST), demand("heat", INV_HEAT),
        ["unit", UNIT, "existing", b64(0.0, "float")],
        ["unit", UNIT, "virtual_unitsize", b64(1.0, "float")],
        ["unit", UNIT, "invest_method", b64("invest_total", "str")],
        ["unit", UNIT, "invest_max_total", b64(5000.0, "float")],
        ["unit", UNIT, "invest_cost", b64(1.0, "float")],
        ["unit", UNIT, "lifetime_technical", b64(20.0, "float")],
        ["unit", UNIT, "lifetime_method", b64("reinvest_automatic", "str")],  # the default before data version 86
        ["unit", UNIT, "discount_rate", b64(0.05, "float")],
        ["solve", "y2020_2day_dispatch", "invest_periods",
         b64({"type": "array", "value_type": "str",
               "data": ["p2020"]}, "array")],
    ]
    step = solve(tmp_path_factory, alt="indirect_sum_invest", values=values, base_chain=CHP_CHAIN)
    us = _unitsize(step.flex_data)
    assert us == pytest.approx(1.0)
    inv = (step.solution.value("v_invest_p")
           .with_columns(pl.col("p").cast(pl.Utf8))
           .filter(pl.col("p") == UNIT))
    assert inv.height > 0, "coal_chp has no investment variable"
    assert float(inv["value"].sum()) * us == pytest.approx(
        INV_WEST + INV_HEAT, rel=1e-6)
    flow = _flows(step)
    west = _out(flow, "west")["value"] * us
    heat = _out(flow, "heat")["value"] * us
    assert west.to_list() == pytest.approx([INV_WEST] * west.len(), rel=1e-6)
    assert heat.to_list() == pytest.approx([INV_HEAT] * heat.len(), rel=1e-6)


# ── Online (unit-commitment) variant ────────────────────────────────────
ON_WEST = 500.0
ON_HEAT = 300.0


def test_sum_cap_online_variant(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Linear-online coal_chp with a min-load efficiency section: fuel
    is ``slope · out + section · online`` (``conversion_indirect``), so it
    grows with ``v_online`` and the LP keeps ``v_online`` as low as the
    capacity constraints allow.  ``maxOutputSum_online_linear`` forces
    ``v_online · unitsize ≥ west + heat = 800`` MW; per-arc
    ``maxFlow_online`` alone would let it drop to max(500, 300) = 500.
    At online = output = 800 MW the unit is at full load:
    coal = 800 · (slope + section) = 800 / 0.9."""
    values = no_ratio_constraint() + [
        demand("west", ON_WEST), demand("heat", ON_HEAT),
        ["unit", UNIT, "startup_method", b64("linear", "str")],
        ["unit", UNIT, "conversion_method",
         b64("min_load_efficiency", "str")],
        ["unit", UNIT, "min_load", b64(0.2, "float")],
        ["unit", UNIT, "efficiency_at_min_load", b64(0.4, "float")],
    ]
    step = solve(tmp_path_factory, alt="indirect_sum_online", values=values, base_chain=CHP_CHAIN)
    us = _unitsize(step.flex_data)
    flow = _flows(step)
    west = _out(flow, "west")["value"] * us
    heat = _out(flow, "heat")["value"] * us
    n = west.len()
    assert west.to_list() == pytest.approx([ON_WEST] * n, rel=1e-6)
    assert heat.to_list() == pytest.approx([ON_HEAT] * n, rel=1e-6)
    online = (step.solution.value("v_online_linear")
              .with_columns(pl.col("p").cast(pl.Utf8))
              .filter(pl.col("p") == UNIT).sort("d", "t"))
    assert online.height == n
    assert (online["value"] * us).to_list() == pytest.approx(
        [ON_WEST + ON_HEAT] * n, rel=1e-6)
    coal = (flow.filter((pl.col("p") == UNIT)
                        & (pl.col("source") == FUEL_NODE)
                        & (pl.col("sink") == UNIT))
            .sort("d", "t")["value"] * us)
    assert coal.to_list() == pytest.approx(
        [(ON_WEST + ON_HEAT) / EFFICIENCY] * n, rel=1e-6)

    from polar_high import Problem

    from flextool.engine import build_flextool

    pb = Problem()
    build_flextool(pb, step.flex_data)
    assert pb.cstr_row_count("maxOutputSum_online_linear") == n


# ── Upward reserve on an output counts against the sum ──────────────────
RES_WEST = 500.0
RES_UP = 200.0


def test_sum_cap_counts_upward_reserve(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """coal_chp provides 200 MW of upward reserve on its west output
    (reserve penalty ≫ heat penalty, so the reserve is always held).
    The capacity held for the reserve is unavailable to any output:
    heat = 1000 − 500 (west) − 200 (reserve) = 300 MW, not 500."""
    res = ["primary", "up", UNIT, "west"]
    values = no_ratio_constraint() + [
        demand("west", RES_WEST), demand("heat", CAPACITY),
        ["reserve__upDown__group", ["primary", "up", "electricity"],
         "reserve_method", b64("timeseries_only", "str")],
        ["reserve__upDown__group", ["primary", "up", "electricity"],
         "reservation", b64(RES_UP, "float")],
        ["reserve__upDown__group", ["primary", "up", "electricity"],
         "penalty_reserve", b64(20000.0, "float")],
        ["reserve__upDown__unit__node", res, "max_share",
         b64(1.0, "float")],
        ["reserve__upDown__unit__node", res, "reliability",
         b64(1.0, "float")],
    ]
    step = solve(tmp_path_factory, alt="indirect_sum_reserve", values=values, base_chain=CHP_CHAIN,
                 entities=[["reserve__upDown__unit__node", res, None]])
    us = _unitsize(step.flex_data)
    reserve = (step.solution.value("v_reserve")
               .with_columns(pl.col(c).cast(pl.Utf8) for c in ("p", "n"))
               .filter((pl.col("p") == UNIT) & (pl.col("n") == "west")))
    assert reserve.height > 0, "coal_chp carries no reserve variable"
    n = reserve.height
    assert (reserve["value"] * us).to_list() == pytest.approx(
        [RES_UP] * n, rel=1e-6)
    flow = _flows(step)
    west = _out(flow, "west")["value"] * us
    heat = _out(flow, "heat")["value"] * us
    assert west.to_list() == pytest.approx([RES_WEST] * west.len(), rel=1e-6)
    assert heat.to_list() == pytest.approx(
        [CAPACITY - RES_WEST - RES_UP] * heat.len(), rel=1e-6)
