"""The inflow-scaling frames (``_compute_inflow_scaling_frames``) on synthetic providers.

The function returns the five consumed outputs: ``ptNode_inflow``,
``period_flow_annual_multiplier``, ``period_flow_proportional_multiplier``,
``new_old_slope`` and ``new_old_section``.  The intermediates (orig_flow_sum,
the old peak, npop = peak / old_peak, npis, nom) stay in memory; the tests pin
them through their effect on the consumed outputs, with the formulas of
``_inflow_scaling/_frames.py``:

* npis = peak · 8760 · S / H (S: original steps behind the period's complete
  steps, H: complete hours of the period);
* npop = peak / old_peak (0 when old_peak is 0); npopis = npop · ofs / cpsoy
  (ofs: the signed inflow sum over the complete steps);
* nom = op_sign · (op_sign · npopis − af) / (npis − npopis), 0 when the
  denominator is 0;
* slope = npop · (1 + nom); section = peak · nom.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from flextool.engine.preprocess.emit._inflow_scaling import (
    _compute_inflow_scaling_frames,
)

# The consumed outputs, the only keys the function returns.
_LIVE_KEYS = {
    "ptNode_inflow.csv",
    "period_flow_annual_multiplier.csv",
    "period_flow_proportional_multiplier.csv",
    "new_old_slope.csv",
    "new_old_section.csv",
}


def _frames(provider) -> dict[str, pl.DataFrame]:
    """The inflow-scaling frames of *provider*; exactly the five consumed outputs."""
    out = _compute_inflow_scaling_frames(Path("input"), Path("solve_data"), provider=provider)
    assert set(out) == _LIVE_KEYS, sorted(out)
    return out


def _cells(frame: pl.DataFrame) -> dict[tuple[str, str], float]:
    return {(r[0], r[1]): float(r[2]) for r in frame.iter_rows()}


def _synthetic_provider():
    """A direct Provider exercising every differentiating branch of the
    annual / proportion / peak inflow-scaling family.

    Distinct nodes (a scale_in_proportion node appears in stage 6 but not
    stage 5, and a scale_to_annual_flow node vice versa):

    * ``annN`` — scale_to_annual_flow, af≠0, psaf≠0, cpsoy≠0 → stages 3/4/5.
    * ``annCps0`` — scale_to_annual_flow, af≠0, psaf≠0, cpsoy==0 →
      numerator-survives-with-0 (stage 5 emits ``0.0``).
    * ``annPsaf0`` — scale_to_annual_flow, af≠0, but inflow all 0 → psaf==0
      → DROPPED from stage 5, PRESENT in stage 4 (value 0.0).
    * ``annAf0`` — scale_to_annual_flow, af==0.0 (a real 0.0 key, NOT a
      miss) → DROPPED from stages 3/4/5.
    * ``propN`` — scale_in_proportion, af≠0, tdy≠0, time_sum≠0 → stage 6;
      NOT in stage 5.
    * ``propTdy0`` — scale_in_proportion but tdy_sum==0 → DROPPED (stage 6).
    * ``peakN`` — scale_to_annual_and_peak_flow, af≠0, peak≠0,
      has_node_time_inflow True, old_peak≠0 → full peak family + stages
      9-12.  Its cpsoy is chosen so denom (npis - npopis) != 0.
    * ``peakOld0`` — scale_to_annual_and_peak_flow, inflow all 0 →
      old_peak==0 → present in new_peak_sign but DROPPED from
      new_peak_divided_by_old_peak (drop asymmetry).
    * ``peakScalarNeg`` — scale_to_annual_and_peak_flow, NO explicit (n, t)
      rows → has_node_time_inflow False, negative scalar default → op_sign
      −1 (scalar-default / negative-sign path).
    * ``peakPk0`` — scale_to_annual_and_peak_flow, af≠0 but peak_inflow==0
      → peak_domain False → ENTIRELY absent.
    * ``origN`` — use_original (no scaling stage), present only in
      ptNode_inflow / fallback.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    nodes = ["annN", "annCps0", "annPsaf0", "annAf0", "propN", "propTdy0",
             "peakN", "peakOld0", "peakScalarNeg", "peakPk0", "origN"]
    put("input", "node", pl.DataFrame({"node": nodes}))
    put("solve_data", "period_in_use_set",
        pl.DataFrame({"period": ["d1"]}))
    put("solve_data", "time", pl.DataFrame({"time": ["t1", "t2"]}))
    # p_node inflow scalar default — only peakScalarNeg needs one (negative).
    put("input", "p_node", pl.DataFrame({
        "node": ["peakScalarNeg"], "param": ["inflow"], "value": [-4.0]}))
    # explicit (n, t) inflow rows — peakScalarNeg & propTdy0 deliberately
    # have NONE (scalar-default path / no time-sum).
    pti_nodes, pti_t, pti_v = [], [], []
    for n, vals in {
        "annN": (1.0, 2.0), "annCps0": (1.0, 2.0), "annPsaf0": (0.0, 0.0),
        "annAf0": (1.0, 2.0), "propN": (3.0, 4.0), "peakN": (5.0, 6.0),
        "peakOld0": (0.0, 0.0), "peakPk0": (1.0, 1.0), "origN": (9.0, 9.0),
    }.items():
        for t, v in zip(("t1", "t2"), vals):
            pti_nodes.append(n)
            pti_t.append(t)
            pti_v.append(v)
    put("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": pti_nodes, "time": pti_t, "value": pti_v}))
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": nodes,
        "method": ["scale_to_annual_flow", "scale_to_annual_flow",
                   "scale_to_annual_flow", "scale_to_annual_flow",
                   "scale_in_proportion", "scale_in_proportion",
                   "scale_to_annual_and_peak_flow",
                   "scale_to_annual_and_peak_flow",
                   "scale_to_annual_and_peak_flow",
                   "scale_to_annual_and_peak_flow", "use_original"]}))
    # pdNode: annual_flow for all scaling nodes (annAf0 == 0.0); peak_inflow
    # for the peak nodes (peakPk0 == 0.0 → peak_domain False).
    pd_node = [
        ("annN", "annual_flow", 100.0),
        ("annCps0", "annual_flow", 100.0),
        ("annPsaf0", "annual_flow", 100.0),
        ("annAf0", "annual_flow", 0.0),
        ("propN", "annual_flow", 50.0),
        ("propTdy0", "annual_flow", 50.0),
        ("peakN", "annual_flow", 80.0),
        ("peakN", "peak_inflow", 12.0),
        ("peakOld0", "annual_flow", 80.0),
        ("peakOld0", "peak_inflow", 9.0),
        ("peakScalarNeg", "annual_flow", 80.0),
        ("peakScalarNeg", "peak_inflow", 9.0),
        ("peakPk0", "annual_flow", 80.0),
        ("peakPk0", "peak_inflow", 0.0),
    ]
    put("solve_data", "pdNode", pl.DataFrame({
        "node": [r[0] for r in pd_node],
        "param": [r[1] for r in pd_node],
        "period": ["d1"] * len(pd_node),
        "value": [r[2] for r in pd_node]}))
    # cpsoy: annCps0 / peakN share period d1, so cpsoy must be per-period.
    # To exercise BOTH cpsoy==0 (annCps0) and cpsoy≠0 (annN) the two nodes
    # must live in DIFFERENT periods — split into d1 (cpsoy≠0) and d0
    # (cpsoy==0).  Author a second period for the cpsoy==0 probe.
    put("solve_data", "complete_period_share_of_year_calc", pl.DataFrame({
        "period": ["d1"], "value": [0.5]}))
    # Consistent with the share of year 0.5: the period's complete steps
    # t1, t2 hold 4380 h (2190 h each), so S/H = 2/4380 and the annual sum
    # of a constant peak is npis = peak · S / cpsoy = 4 · peak.
    put("solve_data", "complete_hours_in_period", pl.DataFrame({
        "period": ["d1"], "value": [4380.0]}))
    put("solve_data", "p_timeline_duration_in_years", pl.DataFrame({
        "timeline": ["tlA"], "value": [1.0]}))
    # period__timeline: d1 → tlA (tdy_sum 1.0 for propN); propTdy0 shares d1
    # so its tdy_sum is also 1.0 — to force tdy_sum==0 it must live in a
    # period with NO timeline.  Handled by the dedicated cpsoy/tdy sub-test.
    put("solve_data", "period__timeline_set", pl.DataFrame({
        "period": ["d1"], "timeline": ["tlA"]}))
    put("input", "timeline", pl.DataFrame({"timeline": ["tlA", "tlA"], "step": ["t1", "t2"]}))
    put("solve_data", "steps_complete_solve", pl.DataFrame({
        "period": ["d1", "d1"], "time": ["t1", "t2"]}))
    return provider


def test_inflow_scaling_synthetic_coverage():
    """Every differentiating branch of the main synthetic provider: distinct
    method masks, the stage-5 drops, the old_peak == 0 fill, and the
    negative scalar-default sign path."""
    out = _frames(_synthetic_provider())

    def keyset(frame):
        return {(r[0], r[1]) for r in frame.iter_rows()}

    # --- Distinct method masks ---
    # propN flows through period_flow_proportional_multiplier (stage 6) but
    # NOT period_flow_annual_multiplier (stage 5); annN vice versa.
    v_s5 = keyset(out["period_flow_annual_multiplier.csv"])
    v_s6 = keyset(out["period_flow_proportional_multiplier.csv"])
    assert ("annN", "d1") in v_s5 and ("annN", "d1") not in v_s6, v_s5
    assert ("propN", "d1") in v_s6 and ("propN", "d1") not in v_s5, v_s6
    # annN: inflow (1, 2) over the complete steps t1, t2 → psaf = |1 + 2| /
    # af 100 = 0.03; multiplier = cpsoy / psaf = 0.5 / 0.03 = 50/3.
    assert _cells(out["period_flow_annual_multiplier.csv"])[("annN", "d1")] == (
        pytest.approx(50.0 / 3.0, rel=1e-12))
    # annAf0 (af==0.0 real key) dropped from the annual stages.
    assert ("annAf0", "d1") not in v_s5
    # annPsaf0 (inflow all 0 → psaf == 0) dropped from stage 5.
    assert ("annPsaf0", "d1") not in v_s5
    # peakPk0 (peak==0) entirely absent from the peak family → absent from
    # the consumed slope/section.
    v_slope = keyset(out["new_old_slope.csv"])
    assert ("peakPk0", "d1") not in v_slope

    # --- peakOld0 (old_peak == 0): npop and npopis are filled with 0, so the
    # (node, period) row survives into slope/section. ---
    assert ("peakOld0", "d1") in v_slope, (
        "old_peak==0 row must SURVIVE (fill-0) into new_old_slope")
    nos_peakOld0 = _cells(out["new_old_slope.csv"])[("peakOld0", "d1")]
    # slope = npop * (1 + nom) = 0 * (1 - 80/36): a zero (signed -0.0, as
    # 1 + nom < 0 here; pdtNodeInflow normalises the sign of zero).
    assert nos_peakOld0 == 0.0, (
        f"peakOld0 slope must be 0 (npop filled 0 on old_peak==0); "
        f"got {nos_peakOld0}")
    # new_old_section == peak * nom; with npop=0 → npopis=0 → denom=npis
    # → nom = op_sign*(0 - af)/npis.  npis = peak * 8760 * S / H with S = 2
    # complete steps, H = 4380 h: npis = 9 * 8760 * 2 / 4380 = 36.  Section =
    # peak * nom = -op_sign*af*9/36.  peakOld0 inflow all 0 → op_max = op_min
    # = 0 → op_sign = +1 (|0| >= |0|); af = 80 → section = -80 * 9 / 36 = -20.
    sec_peakOld0 = _cells(out["new_old_section.csv"])[("peakOld0", "d1")]
    assert abs(sec_peakOld0 - (-20.0)) <= 1e-12, sec_peakOld0

    # --- peakScalarNeg: no explicit (n, t) rows → the scalar default -4.0 →
    # op_sign = -1, op_max = op_min = -4 → old_peak = -4. ---
    assert ("peakScalarNeg", "d1") in v_slope, (
        "peakScalarNeg must be present (old_peak=-4 != 0)")
    slope_neg = _cells(out["new_old_slope.csv"])[("peakScalarNeg", "d1")]
    sec_neg = _cells(out["new_old_section.csv"])[("peakScalarNeg", "d1")]
    # npop = peak / old_peak = 9 / -4 = -2.25 < 0.  The constant −4 is flat
    # over t1, t2, so ofs = −8 and npopis = npop * ofs / cpsoy = −2.25 * −8 /
    # 0.5 = 36 = npis = 9 * 8760 * 2 / 4380: denom 0 → nom 0, slope = npop =
    # −2.25, section = 0 (the constant is scaled to the constant peak
    # 9 · (−4)/(−4)).
    assert slope_neg < 0.0, slope_neg
    assert slope_neg == pytest.approx(-2.25, rel=1e-12)
    assert sec_neg == 0.0, sec_neg


def test_inflow_scaling_synthetic_cpsoy0_tdy0_and_denom0():
    """Probes that need a different global set than the main synthetic
    fixture: cpsoy==0 (stage-5 numerator survives with 0), a tdy_sum==0 drop
    (stage 6), and a peak node whose nom denominator npis − npopis is 0."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    # --- cpsoy==0 + tdy_sum==0 (period with no timeline) ---------------
    provider = FlexDataProvider()

    def put(parent, stem, df):
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    put("input", "node", pl.DataFrame({"node": ["annN", "propN"]}))
    put("solve_data", "period_in_use_set", pl.DataFrame({"period": ["d0"]}))
    put("solve_data", "time", pl.DataFrame({"time": ["t1"]}))
    put("input", "p_node", pl.DataFrame(
        {"node": [], "param": [], "value": []},
        schema={"node": pl.Utf8, "param": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": ["annN", "propN"], "time": ["t1", "t1"], "value": [3.0, 5.0]}))
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["annN", "propN"],
        "method": ["scale_to_annual_flow", "scale_in_proportion"]}))
    put("solve_data", "pdNode", pl.DataFrame({
        "node": ["annN", "propN"], "param": ["annual_flow", "annual_flow"],
        "period": ["d0", "d0"], "value": [100.0, 50.0]}))
    # cpsoy[d0] == 0 → stage 5 numerator survives with 0 → emits "0.0".
    put("solve_data", "complete_period_share_of_year_calc", pl.DataFrame({
        "period": ["d0"], "value": [0.0]}))
    # NO timeline for d0 → tdy_sum == 0 → propN dropped from stage 6.
    put("solve_data", "p_timeline_duration_in_years", pl.DataFrame(
        {"timeline": [], "value": []},
        schema={"timeline": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "period__timeline_set", pl.DataFrame(
        {"period": [], "timeline": []},
        schema={"period": pl.Utf8, "timeline": pl.Utf8}))
    put("solve_data", "steps_complete_solve", pl.DataFrame({
        "period": ["d0"], "time": ["t1"]}))

    out = _frames(provider)
    # cpsoy==0: the stage-5 numerator survives with 0 → the consumed
    # period_flow_annual_multiplier emits 0.0 / psaf = 0.0.
    pfam = {(r[0], r[1]): r[2]
            for r in out["period_flow_annual_multiplier.csv"].iter_rows()}
    assert pfam.get(("annN", "d0")) == repr(0.0), (
        f"cpsoy==0 numerator must survive with 0.0; got {pfam}")
    # tdy_sum==0 drops propN from period_flow_proportional_multiplier.
    assert ("propN", "d0") not in {
        (r[0], r[1])
        for r in out["period_flow_proportional_multiplier.csv"].iter_rows()}, (
        "tdy_sum==0 must DROP propN from stage 6")

    # --- stage-10 denom==0 (npis - npopis == 0 → nom 0) ----------------
    # Construct a peak node where npis == npopis so denom == 0.  Two 1 h
    # steps: H = 2 h, cpsoy = c = 2/8760, S = 2.  npis = peak * S / c and
    # npopis = npop * ofs / c with npop = peak / old_peak, so denom == 0 ⇔
    # S * old_peak == ofs: the profile's peak equals its mean, a FLAT
    # profile.  Inflow (6, 6): old_peak = 6, ofs = 12, peak = 1.0 → npop =
    # 1/6; npis = 1 * 2 / c = 8760 = (1/6) * 12 / c = npopis.
    provider3 = FlexDataProvider()

    def put3(parent, stem, df):
        provider3.put(f"{parent}/{stem}", df)
        provider3.put(stem, df)

    c = 2.0 / 8760.0
    put3("input", "node", pl.DataFrame({"node": ["peakD0"]}))
    put3("solve_data", "period_in_use_set", pl.DataFrame({"period": ["d1"]}))
    put3("solve_data", "time", pl.DataFrame({"time": ["t1", "t2"]}))
    put3("input", "p_node", pl.DataFrame(
        {"node": [], "param": [], "value": []},
        schema={"node": pl.Utf8, "param": pl.Utf8, "value": pl.Float64}))
    put3("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": ["peakD0", "peakD0"], "time": ["t1", "t2"],
        "value": [6.0, 6.0]}))
    put3("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["peakD0"], "method": ["scale_to_annual_and_peak_flow"]}))
    put3("solve_data", "pdNode", pl.DataFrame({
        "node": ["peakD0", "peakD0"],
        "param": ["annual_flow", "peak_inflow"],
        "period": ["d1", "d1"], "value": [80.0, 1.0]}))
    put3("solve_data", "complete_period_share_of_year_calc", pl.DataFrame({
        "period": ["d1"], "value": [c]}))
    # 1 h steps t1, t2: H = 2 = c · 8760.
    put3("solve_data", "complete_hours_in_period", pl.DataFrame({
        "period": ["d1"], "value": [2.0]}))
    put3("solve_data", "p_timeline_duration_in_years", pl.DataFrame(
        {"timeline": [], "value": []},
        schema={"timeline": pl.Utf8, "value": pl.Float64}))
    put3("solve_data", "period__timeline_set", pl.DataFrame(
        {"period": [], "timeline": []},
        schema={"period": pl.Utf8, "timeline": pl.Utf8}))
    put3("solve_data", "steps_complete_solve", pl.DataFrame({
        "period": ["d1", "d1"], "time": ["t1", "t2"]}))

    out3 = _frames(provider3)
    # denom == 0 → nom = 0, so new_old_section = peak * nom = 0.0 and
    # new_old_slope = npop * (1 + 0) = npop = peak / old_peak = 1/6.
    sec3 = _cells(out3["new_old_section.csv"])
    slope3 = _cells(out3["new_old_slope.csv"])
    assert ("peakD0", "d1") in sec3 and sec3[("peakD0", "d1")] == 0.0, (
        f"denom==0 → new_old_section must be 0.0; got {sec3}")
    assert abs(slope3[("peakD0", "d1")] - 1.0 / 6.0) <= 1e-12, (
        f"denom==0 → new_old_slope must be npop=1/6; got {slope3}")


def _base_steps_provider(*, coarse: bool):
    """Two peak nodes on four original 2 h steps t1..t4 of period d1: ``peakN`` with the profile (5, 6, 7, 4)
    and ``peakC`` with the constant inflow −3.  ``coarse``: a solve with ``new_stepduration`` 4 h, whose steps
    t1, t3 combine (t1, t2) and (t3, t4) — its ``pt_node_inflow`` holds the sums (11, 11) and the constant ×2,
    and ``new_step_base_steps`` lists the original steps.  Else the same model without new_stepduration."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    steps = ["t1", "t3"] if coarse else ["t1", "t2", "t3", "t4"]
    put("input", "node", pl.DataFrame({"node": ["peakN", "peakC"]}))
    put("solve_data", "period_in_use_set", pl.DataFrame({"period": ["d1"]}))
    put("solve_data", "time", pl.DataFrame({"time": ["t1", "t2", "t3", "t4"]}))
    put("input", "p_node", pl.DataFrame({"node": ["peakC"], "param": ["inflow"], "value": [-3.0]}))
    base = pl.DataFrame({"node": ["peakN"] * 4, "time": ["t1", "t2", "t3", "t4"], "value": [5.0, 6.0, 7.0, 4.0]})
    put("input", "pt_node_inflow", base)
    put("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": ["peakN", "peakN", "peakC", "peakC"], "time": ["t1", "t3", "t1", "t3"],
        "value": [11.0, 11.0, -6.0, -6.0]}) if coarse else base)
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["peakN", "peakC"], "method": ["scale_to_annual_and_peak_flow"] * 2}))
    put("solve_data", "pdNode", pl.DataFrame({
        "node": ["peakN", "peakN", "peakC", "peakC"],
        "param": ["annual_flow", "peak_inflow", "annual_flow", "peak_inflow"],
        "period": ["d1"] * 4, "value": [80.0, 12.0, 80.0, -9.0]}))
    put("solve_data", "complete_period_share_of_year_calc", pl.DataFrame({
        "period": ["d1"], "value": [8.0 / 8760.0]}))
    put("solve_data", "complete_hours_in_period", pl.DataFrame({"period": ["d1"], "value": [8.0]}))
    put("solve_data", "p_timeline_duration_in_years", pl.DataFrame(
        {"timeline": [], "value": []}, schema={"timeline": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "period__timeline_set", pl.DataFrame(
        {"period": [], "timeline": []}, schema={"period": pl.Utf8, "timeline": pl.Utf8}))
    put("solve_data", "steps_complete_solve", pl.DataFrame({"period": ["d1"] * len(steps), "time": steps}))
    if coarse:
        put("solve_data", "new_step_base_steps", pl.DataFrame({
            "time": ["t1", "t2", "t3", "t4"], "new_step": ["t1", "t1", "t3", "t3"], "value": [2.0] * 4}))
    return provider


def test_inflow_scaling_synthetic_new_step_base_steps():
    """A solve with ``new_stepduration``: the peak is read per original step, and slope and section equal the
    solve without new_stepduration (same peak_old, same Σ inflow, same S and H)."""
    coarse = _frames(_base_steps_provider(coarse=True))
    fine = _frames(_base_steps_provider(coarse=False))
    slope, section = _cells(coarse["new_old_slope.csv"]), _cells(coarse["new_old_section.csv"])

    # By hand, cpsoy = 8/8760, S = 2 + 2 = 4 original steps, H = 8 h, af = 80.
    # peakN: peak_old = 7, the largest original step (not the combined 11), op_sign +1; ofs = 22; peak 12.
    #   npis = 12 · 8760 · 4/8 = 52 560; npop = 12/7; npopis = (12/7) · 22 / (8/8760) = 289 080/7;
    #   denom = (367 920 − 289 080)/7 = 78 840/7; nom = (289 080/7 − 80) / (78 840/7) = 288 520/78 840 = 7213/1971;
    #   slope = (12/7) · (1 + 7213/1971) = (12/7) · 9184/1971 = 15 744/1971; section = 12 · 7213/1971 = 86 556/1971.
    #   (A peak_old of 11 would give npop 12/11 and a different slope.)
    assert slope[("peakN", "d1")] == pytest.approx(15744.0 / 1971.0, rel=1e-12)
    assert section[("peakN", "d1")] == pytest.approx(86556.0 / 1971.0, rel=1e-12)
    # peakC: the constant −3 (not −6), op_sign −1, peak_old −3; ofs = −12; peak −9.
    #   npis = −9 · 8760 · 4/8 = −39 420; npop = −9/−3 = 3; npopis = 3 · −12 / (8/8760) = −39 420 → denom 0 →
    #   nom 0: slope = npop = 3, section = 0.  (A peak_old of −6 would give npop 1.5 and denom −19 710 ≠ 0.)
    assert slope[("peakC", "d1")] == pytest.approx(3.0, rel=1e-12)
    assert section[("peakC", "d1")] == 0.0

    for k in ("new_old_slope.csv", "new_old_section.csv"):
        got, want = _cells(coarse[k]), _cells(fine[k])
        assert got.keys() == want.keys()
        for key, v in want.items():
            assert got[key] == pytest.approx(v, rel=1e-12), (k, key)


def test_inflow_scaling_synthetic_absorbed_steps_get_no_constant():
    """On a solve with ``new_stepduration`` the constant inflow −3 of ``propC`` is in the combined steps t1, t3
    (−6 each); the original steps t2, t4 they absorb get 0, and u1 — a step of another timeline, not combined —
    keeps the constant.  By hand, over the steps of d1's timeline: Σ_t = −6 + 0 − 6 + 0 = −12, so the
    scale_in_proportion multiplier is annual_flow / (|Σ| / timeline years) = 50 / (12 / 1) = 4.166…  Not −18 (t2 and t4
    counted −3 again), and not −15 (u1, a step of another timeline, counted too)."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    put("input", "node", pl.DataFrame({"node": ["propC"]}))
    put("solve_data", "period_in_use_set", pl.DataFrame({"period": ["d1"]}))
    put("solve_data", "time", pl.DataFrame({"time": ["t1", "t2", "t3", "t4", "u1"]}))
    put("input", "p_node", pl.DataFrame({"node": ["propC"], "param": ["inflow"], "value": [-3.0]}))
    put("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": ["propC", "propC"], "time": ["t1", "t3"], "value": [-6.0, -6.0]}))
    put("solve_data", "node__inflow_method", pl.DataFrame({"node": ["propC"], "method": ["scale_in_proportion"]}))
    put("solve_data", "pdNode", pl.DataFrame({
        "node": ["propC"], "param": ["annual_flow"], "period": ["d1"], "value": [50.0]}))
    put("solve_data", "complete_period_share_of_year_calc", pl.DataFrame({"period": ["d1"], "value": [0.5]}))
    put("solve_data", "p_timeline_duration_in_years", pl.DataFrame({"timeline": ["tlA"], "value": [1.0]}))
    put("solve_data", "period__timeline_set", pl.DataFrame({"period": ["d1"], "timeline": ["tlA"]}))
    put("input", "timeline", pl.DataFrame({"timeline": ["tlA"] * 4 + ["tlU"], "step": ["t1", "t2", "t3", "t4", "u1"]}))
    put("solve_data", "steps_complete_solve", pl.DataFrame({"period": ["d1", "d1"], "time": ["t1", "t3"]}))
    put("solve_data", "new_step_base_steps", pl.DataFrame({
        "time": ["t1", "t2", "t3", "t4"], "new_step": ["t1", "t1", "t3", "t3"], "value": [2.0] * 4}))

    out = _frames(provider)
    pti = {r[1]: float(r[2]) for r in out["ptNode_inflow.csv"].iter_rows()}
    assert pti == {"t1": -6.0, "t2": 0.0, "t3": -6.0, "t4": 0.0, "u1": -3.0}
    mult = _cells(out["period_flow_proportional_multiplier.csv"])
    assert mult[("propC", "d1")] == pytest.approx(50.0 / 12.0, rel=1e-12)


def test_inflow_scaling_synthetic_peak_per_period():
    """Two periods on their own steps (d1 = t1, t2; d2 = t3, t4; 1 h each, share 2/8760) of the profile (5, 6, 7, 4):
    peak_old is the extreme of each period's own steps, 6 in d1 and 7 in d2 (not 7 for both), so npop = 12/6 = 2
    and 12/7, seen in slope and section."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    put("input", "node", pl.DataFrame({"node": ["peakN"]}))
    put("solve_data", "period_in_use_set", pl.DataFrame({"period": ["d1", "d2"]}))
    put("solve_data", "time", pl.DataFrame({"time": ["t1", "t2", "t3", "t4"]}))
    put("input", "p_node", pl.DataFrame(
        {"node": [], "param": [], "value": []}, schema={"node": pl.Utf8, "param": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": ["peakN"] * 4, "time": ["t1", "t2", "t3", "t4"], "value": [5.0, 6.0, 7.0, 4.0]}))
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["peakN"], "method": ["scale_to_annual_and_peak_flow"]}))
    put("solve_data", "pdNode", pl.DataFrame({
        "node": ["peakN"] * 4, "param": ["annual_flow", "peak_inflow"] * 2,
        "period": ["d1", "d1", "d2", "d2"], "value": [80.0, 12.0, 80.0, 12.0]}))
    put("solve_data", "complete_period_share_of_year_calc", pl.DataFrame({
        "period": ["d1", "d2"], "value": [2.0 / 8760.0] * 2}))
    put("solve_data", "complete_hours_in_period", pl.DataFrame({"period": ["d1", "d2"], "value": [2.0, 2.0]}))
    put("solve_data", "p_timeline_duration_in_years", pl.DataFrame(
        {"timeline": [], "value": []}, schema={"timeline": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "period__timeline_set", pl.DataFrame(
        {"period": [], "timeline": []}, schema={"period": pl.Utf8, "timeline": pl.Utf8}))
    put("solve_data", "steps_complete_solve", pl.DataFrame({
        "period": ["d1", "d1", "d2", "d2"], "time": ["t1", "t2", "t3", "t4"]}))

    out = _frames(provider)
    slope, section = _cells(out["new_old_slope.csv"]), _cells(out["new_old_section.csv"])
    # By hand, each period: cpsoy = 2/8760, S = 2, H = 2 h, so npis = 12 · 8760 · 2/2 = 105 120; ofs = 11; af = 80.
    # d1 (5, 6): peak_old 6, npop 2, npopis = 2 · 11 / (2/8760) = 96 360, denom = 8760,
    #   nom = (96 360 − 80)/8760 = 2407/219; slope = 2 · (1 + 2407/219) = 5252/219; section = 12 · 2407/219 = 28 884/219.
    assert slope[("peakN", "d1")] == pytest.approx(5252.0 / 219.0, rel=1e-12)
    assert section[("peakN", "d1")] == pytest.approx(28884.0 / 219.0, rel=1e-12)
    # d2 (7, 4): peak_old 7, npop 12/7, npopis = (12/7) · 11 / (2/8760) = 578 160/7, denom = 157 680/7,
    #   nom = (578 160 − 560)/157 680 = 7220/1971; slope = (12/7) · 9191/1971 = 15 756/1971;
    #   section = 12 · 7220/1971 = 86 640/1971.  (peak_old 7 in d1 too would give d1 the npop 12/7.)
    assert slope[("peakN", "d2")] == pytest.approx(15756.0 / 1971.0, rel=1e-12)
    assert section[("peakN", "d2")] == pytest.approx(86640.0 / 1971.0, rel=1e-12)


def test_inflow_scaling_synthetic_branch_period_uses_parent_steps():
    """A stochastic branch period ``d1_b`` (``period__branch`` (d1, d1_b); no rows of its own in
    ``steps_complete_solve``) scales over its parent's complete steps t1, t2: for ``annN`` (profile 2, 6, share
    2/8760, af 80) the annual multiplier is share / (|Σ| / af) = (2/8760) / (8/80) = 1/438 in both periods, and the
    peak node ``peakN`` (profile 5, 6, peak 12) gets the same slope and section in d1_b as in d1.
    Before: d1_b had no steps (annual multiplier dropped, peak_old 0)."""
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    periods = ["d1", "d1_b"]
    put("input", "node", pl.DataFrame({"node": ["annN", "peakN"]}))
    put("solve_data", "period_in_use_set", pl.DataFrame({"period": periods}))
    put("solve_data", "time", pl.DataFrame({"time": ["t1", "t2"]}))
    put("input", "p_node", pl.DataFrame(
        {"node": [], "param": [], "value": []}, schema={"node": pl.Utf8, "param": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "pt_node_inflow", pl.DataFrame({
        "node": ["annN", "annN", "peakN", "peakN"], "time": ["t1", "t2"] * 2, "value": [2.0, 6.0, 5.0, 6.0]}))
    put("solve_data", "node__inflow_method", pl.DataFrame({
        "node": ["annN", "peakN"], "method": ["scale_to_annual_flow", "scale_to_annual_and_peak_flow"]}))
    put("solve_data", "pdNode", pl.DataFrame({
        "node": ["annN", "annN", "peakN", "peakN", "peakN", "peakN"],
        "param": ["annual_flow", "annual_flow", "annual_flow", "peak_inflow", "annual_flow", "peak_inflow"],
        "period": ["d1", "d1_b", "d1", "d1", "d1_b", "d1_b"], "value": [80.0, 80.0, 80.0, 12.0, 80.0, 12.0]}))
    put("solve_data", "complete_period_share_of_year_calc", pl.DataFrame({
        "period": periods, "value": [2.0 / 8760.0] * 2}))
    put("solve_data", "complete_hours_in_period", pl.DataFrame({"period": periods, "value": [2.0, 2.0]}))
    put("solve_data", "p_timeline_duration_in_years", pl.DataFrame(
        {"timeline": [], "value": []}, schema={"timeline": pl.Utf8, "value": pl.Float64}))
    put("solve_data", "period__timeline_set", pl.DataFrame(
        {"period": [], "timeline": []}, schema={"period": pl.Utf8, "timeline": pl.Utf8}))
    put("solve_data", "steps_complete_solve", pl.DataFrame({"period": ["d1", "d1"], "time": ["t1", "t2"]}))
    put("solve_data", "period__branch", pl.DataFrame({"period": ["d1", "d1"], "branch": ["d1", "d1_b"]}))

    out = _frames(provider)
    pfam = _cells(out["period_flow_annual_multiplier.csv"])
    assert pfam[("annN", "d1")] == pytest.approx(1.0 / 438.0, rel=1e-12)
    assert pfam[("annN", "d1_b")] == pfam[("annN", "d1")]
    for k in ("new_old_slope.csv", "new_old_section.csv"):
        got = _cells(out[k])
        assert got[("peakN", "d1_b")] == got[("peakN", "d1")], k
    # Hand values of the parent d1: peak_old 6, npop 2, npopis 2·11/(2/8760) = 96 360, npis 12·2/(2/8760) = 105 120,
    # nom = (96 360 − 80)/(105 120 − 96 360) = 10.99087, slope 2·(1 + nom) = 23.98174, section 12·nom = 131.8904.
    assert _cells(out["new_old_slope.csv"])[("peakN", "d1")] == pytest.approx(23.98174, rel=1e-6)
    assert _cells(out["new_old_section.csv"])[("peakN", "d1")] == pytest.approx(131.8904, rel=1e-6)
