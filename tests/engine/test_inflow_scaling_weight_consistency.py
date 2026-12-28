"""Hand-calculated correctness guard for the timeslice-weight fix.

Final commit of ``specs/timeslice_weight_alignment.md``.  There was no
pre-existing test/golden for this path, so every expected number below is
worked out BY HAND on a 2-3 timestep example and asserted literally — not
merely round-tripped (a round-trip ``reported == annual_flow`` can pass
vacuously because the multiplier is *constructed* to invert the
aggregation, so it would not catch a wrong formula).

The load-bearing number is ``period_flow_annual_multiplier`` (``M``): A1
builds it from the WEIGHTED sum ``Σ_t I·w`` (``w``: the weights of the complete solve).
Pinning ``M`` to its hand value catches a regression to the old uniform
annualisation (which would give a different ``M``).  We also replay the A4
output aggregation (``Σ scaled·w / cpsoy``) and check it lands on the hand
value — so demand-scaling (A1) and energy-reporting (A4) are shown to use
the *same* ``w`` (the three-way-consistency property), with literal numbers
at every step.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess.emit._inflow_scaling import (
    _compute_inflow_scaling_frames,
)
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

INP = Path("input")
SDD = Path("solve_data")


def _provider(
    *,
    weights: list[float] | None,
    inflow: list[float],
    annual_flow: float,
    cpsoy: float,
    method: str = "scale_to_annual_flow",
    peak_inflow: float | None = None,
    hours: float | None = None,
) -> tuple[FlexDataProvider, list[str]]:
    """One node ``annN`` over one period ``d1`` with ``len(inflow)``
    timesteps.  ``weights=None`` → no ``complete_timestep_weight.csv`` (``w ≡ 1``);
    a list → the per-(period, time) representative weight.  ``hours``
    → ``complete_hours_in_period[d1]`` (absent: the scaling falls back to
    ``cpsoy · 8760``).
    """
    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    times = [f"t{i + 1}" for i in range(len(inflow))]

    put("input", "node", pl.DataFrame({"node": ["annN"]}))
    put("solve_data", "period_in_use_set", pl.DataFrame({"period": ["d1"]}))
    put("solve_data", "time", pl.DataFrame({"time": times}))
    put("input", "p_node", pl.DataFrame(
        {"node": [], "param": [], "value": []},
        schema={"node": pl.Utf8, "param": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": ["annN"] * len(inflow), "time": times, "value": inflow}))
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["annN"], "method": [method]}))

    pd_rows = [("annN", "annual_flow", annual_flow)]
    if peak_inflow is not None:
        pd_rows.append(("annN", "peak_inflow", peak_inflow))
    put("solve_data", "pdNode", pl.DataFrame({
        "node": [r[0] for r in pd_rows],
        "param": [r[1] for r in pd_rows],
        "period": ["d1"] * len(pd_rows),
        "value": [r[2] for r in pd_rows]}))
    put("solve_data", "complete_period_share_of_year_calc",
        pl.DataFrame({"period": ["d1"], "value": [cpsoy]}))
    if hours is not None:
        put("solve_data", "complete_hours_in_period",
            pl.DataFrame({"period": ["d1"], "value": [hours]}))
    put("solve_data", "p_timeline_duration_in_years", pl.DataFrame(
        {"timeline": [], "value": []},
        schema={"timeline": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "period__timeline_set", pl.DataFrame(
        {"period": [], "timeline": []},
        schema={"period": pl.Utf8, "timeline": pl.Utf8}))
    # dt_complete[d1] = every timestep — the A4 output stage sums over these.
    put("solve_data", "steps_complete_solve", pl.DataFrame({
        "period": ["d1"] * len(times), "time": times}))

    if weights is not None:
        put("solve_data", "complete_timestep_weight", pl.DataFrame({
            "period": ["d1"] * len(weights),
            "time": times,
            "weight": weights}))

    return provider, times


def _cell(frame: pl.DataFrame, key: tuple[str, str]) -> float:
    """Value of a (key1, key2, repr(value)) scaling frame at ``key``."""
    return {(r[0], r[1]): float(r[2]) for r in frame.iter_rows()}[key]


def _pti(frame: pl.DataFrame) -> dict[str, float]:
    """``ptNode_inflow`` (node, time, repr(value)) → {time: value} for annN."""
    return {r[1]: float(r[2]) for r in frame.iter_rows() if r[0] == "annN"}


def test_scale_to_annual_flow_hand_calculated():
    """scale_to_annual_flow, NON-uniform weights — every number by hand.

        I = [10, 30],  w = [1, 3],  cpsoy = 0.5,  annual_flow = 80
        Σ I·w        = 10·1 + 30·3            = 100
        period_share = |Σ I·w| / annual_flow  = 100 / 80 = 1.25
        multiplier M = cpsoy / period_share   = 0.5 / 1.25 = 0.4   <- pinned
        scaled inflow = M·I                   = [4, 12]
        reported      = Σ (scaled·w) / cpsoy  = (4·1 + 12·3) / 0.5 = 80 = AF

    Dropping the weight (uniform Σ I = 40) would give M = 0.5·80/40 = 1.0,
    so pinning 0.4 directly catches a regression to uniform annualisation.
    """
    inflow, weights = [10.0, 30.0], [1.0, 3.0]
    annual_flow, cpsoy = 80.0, 0.5
    provider, times = _provider(
        weights=weights, inflow=inflow, annual_flow=annual_flow, cpsoy=cpsoy)
    frames = _compute_inflow_scaling_frames(INP, SDD, provider=provider)

    mult = _cell(frames["period_flow_annual_multiplier.csv"], ("annN", "d1"))
    assert abs(mult - 0.4) <= 1e-12, f"multiplier {mult} != hand-calc 0.4"

    pti = _pti(frames["ptNode_inflow.csv"])
    scaled = [mult * pti[t] for t in times]
    assert all(abs(s - e) <= 1e-12 for s, e in zip(scaled, [4.0, 12.0])), \
        f"scaled {scaled} != hand-calc [4, 12]"

    reported = sum(s * w for s, w in zip(scaled, weights)) / cpsoy
    assert abs(reported - 80.0) <= 1e-12, f"reported {reported} != 80"


def test_uniform_control_hand_calculated():
    """Control: w ≡ 1 (no timestep_weight) on the same inputs.

        Σ I = 40,  period_share = 40/80 = 0.5,  M = 0.5/0.5 = 1.0
        reported = Σ scaled / cpsoy = 40 / 0.5 = 80 = annual_flow

    M = 1.0 here vs 0.4 in the weighted case isolates the weighting effect;
    both still land on annual_flow, so the fix is correct in both regimes.
    """
    inflow = [10.0, 30.0]
    annual_flow, cpsoy = 80.0, 0.5
    provider, times = _provider(
        weights=None, inflow=inflow, annual_flow=annual_flow, cpsoy=cpsoy)
    frames = _compute_inflow_scaling_frames(INP, SDD, provider=provider)

    mult = _cell(frames["period_flow_annual_multiplier.csv"], ("annN", "d1"))
    assert abs(mult - 1.0) <= 1e-12, f"uniform multiplier {mult} != 1.0"

    pti = _pti(frames["ptNode_inflow.csv"])
    reported = sum(mult * pti[t] for t in times) / cpsoy
    assert abs(reported - 80.0) <= 1e-12, f"reported {reported} != 80"


def test_peak_method_annual_leg_uses_weighted_orig_flow_sum():
    """scale_to_annual_and_peak_flow's ANNUAL leg (A3) is built from the
    WEIGHTED orig_flow_sum (Σ I·w), not the uniform Σ I.  orig_flow_sum is
    not an output, so it is pinned through new_old_slope / new_old_section.
    By hand, with I = [5, 6, 7, 8], w = [0.5, 1, 1.5, 2], af = 80,
    cpsoy = 0.5 (H = cpsoy · 8760 = 4380 h), peak = 12:

        weighted orig_flow_sum ofs = 5·0.5 + 6·1 + 7·1.5 + 8·2 = 35
        (uniform                    = 5 + 6 + 7 + 8              = 26)
        old_peak = max I = 8 (unweighted), op_sign +1, npop = 12/8 = 1.5
        weighted steps S = 0.5 + 1 + 1.5 + 2 = 5
        npis   = (peak · 8760) · S / H = 105 120 · 5 / 4380 = 120
        npopis = npop · ofs / cpsoy    = 1.5 · 35 / 0.5    = 105
        nom    = (npopis − af) / (npis − npopis) = 25 / 15 = 5/3
        slope   = npop · (1 + nom) = 1.5 · 8/3 = 4        <- pinned
        section = peak · nom       = 12 · 5/3  = 20       <- pinned

    With the uniform ofs 26: npopis = 78, nom = −2/42, slope = 10/7 and
    section = −4/7, so a regression to uniform annualisation fails.
    """
    provider, _times = _provider(
        weights=[0.5, 1.0, 1.5, 2.0], inflow=[5.0, 6.0, 7.0, 8.0],
        annual_flow=80.0, cpsoy=0.5,
        method="scale_to_annual_and_peak_flow", peak_inflow=12.0)
    frames = _compute_inflow_scaling_frames(INP, SDD, provider=provider)

    slope = _cell(frames["new_old_slope.csv"], ("annN", "d1"))
    section = _cell(frames["new_old_section.csv"], ("annN", "d1"))
    assert abs(slope - 4.0) <= 1e-9, \
        f"slope {slope} != weighted hand-calc 4 (uniform ofs would give 10/7)"
    assert abs(section - 20.0) <= 1e-9, \
        f"section {section} != weighted hand-calc 20 (uniform ofs would give -4/7)"


def test_peak_method_constant_peak_sum_counts_weighted_steps():
    """The annual sum of a constant peak (npis, not an output) is
    ``peak × (time steps in the period) / (period share of the year)``,
    with the steps weighted like ``orig_flow_sum``; it is pinned through
    new_old_slope / new_old_section.  By hand, with w = [0.5, 1, 1.5, 2],
    cpsoy = 0.5 (4380 h), peak = 12, af = 80, I = [5, 6, 7, 8]:

        weighted steps S = 0.5 + 1 + 1.5 + 2 = 5
        npis = peak · S / cpsoy = 12 · 5 / 0.5 = 120
             = (peak · 8760) · S / H = 105 120 · 5 / 4380
        npop = 12/8 = 1.5; npopis = 1.5 · 35 / 0.5 = 105 (weighted ofs 35)
        nom = (105 − 80) / (120 − 105) = 5/3
        slope = 1.5 · (1 + 5/3) = 4,  section = 12 · 5/3 = 20   <- pinned

    Before: npis = peak · 8760 = 105 120 (one step per hour of a year), so
    nom = 25 / 105 015, slope ≈ 1.5 and section ≈ 0.003.  Pinned with
    ``complete_hours_in_period`` given (4380) and with its ``cpsoy · 8760``
    fallback.
    """
    for hours in (4380.0, None):
        provider, _times = _provider(
            weights=[0.5, 1.0, 1.5, 2.0], inflow=[5.0, 6.0, 7.0, 8.0],
            annual_flow=80.0, cpsoy=0.5,
            method="scale_to_annual_and_peak_flow", peak_inflow=12.0,
            hours=hours)
        frames = _compute_inflow_scaling_frames(INP, SDD, provider=provider)
        slope = _cell(frames["new_old_slope.csv"], ("annN", "d1"))
        section = _cell(frames["new_old_section.csv"], ("annN", "d1"))
        assert abs(slope - 4.0) <= 1e-9, (hours, slope)
        assert abs(section - 20.0) <= 1e-9, (hours, section)
