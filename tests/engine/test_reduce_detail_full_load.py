"""``reduce_unit_detail_method online`` runs every ``min_load_efficiency`` and ``piecewise_linear`` unit as a
``constant_efficiency`` unit at its full-load efficiency (``preprocess._reduce_detail``, "Full-load efficiency"):
the fuel is the weighted output Y times slope' = (full model's fuel of one unit online at full output) / W, W the
weighted output that unit then gives, and the input limits are the full model's.

The cases (``tests/model/_piecewise_oracle_db.py``, built from the schema of ``tests.json``): a unit with its own
nodes each, gas (20 CUR/MWh, input ``conversion_flow_coeff`` 1) -> elec (``conversion_flow_coeff`` c) + heat (0.2),
one 100-MW unit (``virtual_unitsize`` 100, ``existing`` 1), binary start-ups at no cost, ``min_load`` 0.3; elec
demand 100 MW in t01 and 50 MW in t02, heat demand 0, one period p2030 (weight 8760 / 2 = 4380 per step, so the objective is
87600 × the fuel MW summed over the steps and units).  The units do not interact, so they stand side by side in one
model: a change to one unit that reaches another one (a slope rebuilt for the curves beside a ``min_load_efficiency``
unit) then gives wrong fuel, which a model per unit cannot show.  ``W`` fills the outputs in descending
``conversion_flow_coeff`` order up to the sum cap 1: W = c for c ∈ {2, 0.5, 1} (heat 0.2 is below each).  The weighted
output is Y = c × elec: 100 c and 50 c MW on the 1 unit online (load share ℓ = Y / 100).

Hand values (exact fractions; F = fuel MW).

``min_load_efficiency`` (``mle``) with ``efficiency`` 0.4 and ``efficiency_at_min_load`` 0.25, and the single-line
``piecewise_linear`` curve (0.3, 0.25), (1.0, 0.40) (``pw1``: one line, handled as min_load_efficiency): section
s = 0.3 × (1/0.25 − 1/0.4) / (1 − 0.3) = 9/14, slope σ = 1/0.4 − 9/14 = 13/7.  Full: F = σ·Y + s·100.  Reduced:
slope' = σ + s/W, F = slope'·Y.  Input limit per unit of capacity (the full model's): σ·W + s.

* W = 2: full 3050/7, 1300/7 + 450/7 = 250; slope' = 13/7 + 9/28 = 61/28, reduced 3050/7, 1525/7; limit 61/14.
* W = 1/2: full 650/7 + 450/7 = 1100/7, 325/7 + 450/7 = 775/7; slope' = 13/7 + 9/7 = 22/7, reduced 1100/7, 550/7;
  limit 13/14 + 9/14 = 11/7.
* W = 1: full 250, 650/7 + 450/7 = 1100/7; slope' = 5/2 = 1/0.4, reduced 250, 125; limit 5/2.

Multi-line ``piecewise_linear`` curve (``pw``) (0.3, 0.25), (0.6, 0.35), (1.0, 0.40): F(ℓ)/100 = max(12/7·ℓ + 24/35,
55/28·ℓ + 15/28) (online form; the efficiency rises, no origin line).  Reduced: slope' = 1/η(1) = 5/2 for W = 1, else
F(W)/(100·W); limit F(W)/100.

* W = 2: full ℓ = 2: 100 × max(144/35, 125/28) = 3125/7; ℓ = 1: 250.  slope' = (125/28)/2 = 125/56: reduced
  200 × 125/56 = 3125/7, 100 × 125/56 = 3125/14; limit 125/28.
* W = 1/2: full ℓ = 1/2: 100 × max(54/35, 85/56) = 1080/7; ℓ = 1/4: 100 × max(39/35, 115/112) = 780/7.
  slope' = (54/35)/(1/2) = 108/35: reduced 50 × 108/35 = 1080/7, 25 × 108/35 = 540/7; limit 54/35.
* W = 1: full 250, ℓ = 1/2: 1080/7.  slope' = 5/2: reduced 250, 125; limit 5/2.

More efficient at part load (the full-load efficiency is the poorer one, and the reduced unit burns more than the
full model at part load):

* ``mle_neg``: ``efficiency`` 0.25, ``efficiency_at_min_load`` 0.4: s = 0.3 × (1/0.4 − 1/0.25) / 0.7 = −9/14,
  σ = 4 + 9/14 = 65/14.  Full (one unit online): 400 at 100 MW, 3250/14 − 900/14 = 1175/7 at 50 MW.  W = 1 (elec 1
  fills the sum cap; with or without heat): slope' = σ + s = 4 = 1/0.25, reduced 400 and 200.
* ``pw_peak``: (0.3, 0.30), (0.7, 0.40), (1.0, 0.38), best at load 0.7.  Fuel per 100 MW: 100 at ℓ 0.3, 175 at 0.7,
  5000/19 at 1.  Full: 5000/19 at 100 MW; at 50 MW (ℓ = 1/2, the first segment) 100 + 75/2 = 275/2.  W = 1:
  slope' = 1/0.38 = 50/19, reduced 5000/19 and 2500/19.

One output (a direct unit: its only flow is gas -> elec, its fuel shows in the slope, the section and the objective),
``min_load`` 0.5, ``efficiency`` 0.5, ``efficiency_at_min_load`` 0.4: section 0.5 · (1/0.4 − 1/0.5) / 0.5 = 1/2, slope
2 − 1/2 = 3/2 per MW of output.  Its coefficients are folded in: slope · k_sink / k_src, section / k_src
(units.md: input · k_src = output · k_sink · slope + section · online), W = 1.

* k_sink 1, k_src 1: full 150 + 50 = 200, 75 + 50 = 125; slope' = 2: reduced 200, 100.
* k_sink 2: slope 3, section 1/2: full 350, 200; slope' = 7/2: reduced 350, 175.
* k_src 2: slope 3/4, section 1/4: full 100, 62.5; slope' = 1: reduced 100, 50.
"""
from __future__ import annotations

from fractions import Fraction as Fr
from pathlib import Path
from typing import NamedTuple

import polars as pl
import pytest

from tests.engine._unit_db import build, utf8
from tests.model._piecewise_oracle_db import (
    balance_node, commodity_node, curve, make_oracle_db, merge, scalar, text, time_settings, unit,
)

pytestmark = pytest.mark.solver

RTOL = 1e-9
GAS_PRICE = 20.0
DEMAND = (100.0, 50.0)


def _mle(eff: float, eff_min: float) -> dict:
    return {"conversion_method": text("min_load_efficiency"), "efficiency": scalar(eff),
            "efficiency_at_min_load": scalar(eff_min)}


def _pw(points: list[tuple[float, float]]) -> dict:
    return {"conversion_method": text("piecewise_linear"), "piecewise_linear_efficiency": curve(points)}


def _constant(eff: float) -> dict:
    return {"conversion_method": text("constant_efficiency"), "efficiency": scalar(eff)}


class Case(NamedTuple):
    """A unit of 100 MW between the gas node and its own nodes ``elec_<name>`` and (with *heat*) ``heat_<name>``."""
    conversion: dict
    k_sink: float = 1.0
    heat: bool = True
    min_load: float = 0.3
    demand: tuple[float, float] = DEMAND
    k_src: float = 1.0


class Fuel(NamedTuple):
    """MW of gas per step in the full and in the reduced model, and the input limit per unit of capacity."""
    full: list
    reduced: list
    limit: Fr | None = None


MLE, MLE_FALLING = _mle(0.4, 0.25), _mle(0.25, 0.4)
_MLE_FUEL = {2.0: Fuel([Fr(3050, 7), Fr(250)], [Fr(3050, 7), Fr(1525, 7)], Fr(61, 14)),
             0.5: Fuel([Fr(1100, 7), Fr(775, 7)], [Fr(1100, 7), Fr(550, 7)], Fr(11, 7)),
             1.0: Fuel([Fr(250), Fr(1100, 7)], [Fr(250), Fr(125)], Fr(5, 2))}
_PW_FUEL = {2.0: Fuel([Fr(3125, 7), Fr(250)], [Fr(3125, 7), Fr(3125, 14)], Fr(125, 28)),
            0.5: Fuel([Fr(1080, 7), Fr(780, 7)], [Fr(1080, 7), Fr(540, 7)], Fr(54, 35)),
            1.0: Fuel([Fr(250), Fr(1080, 7)], [Fr(250), Fr(125)], Fr(5, 2))}
_W_TAG = {2.0: "w2", 0.5: "w05", 1.0: "w1"}

#: name -> (the unit, its fuel by hand); module docstring.
CURVES: dict[str, tuple[Case, Fuel]] = {
    **{f"mle_{_W_TAG[w]}": (Case(MLE, w), fuel) for w, fuel in _MLE_FUEL.items()},
    # One line: handled as min_load_efficiency.
    **{f"pw1_{_W_TAG[w]}": (Case(_pw([(0.3, 0.25), (1.0, 0.40)]), w), fuel) for w, fuel in _MLE_FUEL.items()},
    **{f"pw_{_W_TAG[w]}": (Case(_pw([(0.3, 0.25), (0.6, 0.35), (1.0, 0.40)]), w), fuel)
       for w, fuel in _PW_FUEL.items()},
    "mle_neg": (Case(MLE_FALLING), Fuel([Fr(400), Fr(1175, 7)], [Fr(400), Fr(200)], Fr(4))),
    "pw_peak": (Case(_pw([(0.3, 0.30), (0.7, 0.40), (1.0, 0.38)])),
                Fuel([Fr(5000, 19), Fr(275, 2)], [Fr(5000, 19), Fr(2500, 19)], Fr(50, 19))),
    "mle_neg_one_output": (Case(MLE_FALLING, heat=False), Fuel([Fr(400), Fr(1175, 7)], [Fr(400), Fr(200)])),
    "one_output": (Case(_mle(0.5, 0.4), heat=False, min_load=0.5), Fuel([200, 125], [200, 100])),
    "one_output_k_sink": (Case(_mle(0.5, 0.4), 2.0, heat=False, min_load=0.5), Fuel([350, 200], [350, 175])),
    "one_output_k_src": (Case(_mle(0.5, 0.4), heat=False, min_load=0.5, k_src=2.0),
                         Fuel([100, Fr(125, 2)], [100, 50])),
}
#: One-output unit -> (slope, section) of the full model and the slope of the reduced one.
DIRECT_SLOPES = {"mle_neg_one_output": (Fr(65, 14), Fr(-9, 14), 4), "one_output": (Fr(3, 2), Fr(1, 2), 2),
                 "one_output_k_sink": (3, Fr(1, 2), Fr(7, 2)), "one_output_k_src": (Fr(3, 4), Fr(1, 4), 1)}


def _solve(tmp_path_factory, name: str, cases: dict[str, Case], level: str | None, *, rolling: bool = False) -> list:
    """The solved sub-solves of one model with a unit per case: two steps, or with *rolling* the two steps twice
    (horizon = jump = 2 h, two rolls)."""
    from flextool.engine import run_chain_from_db

    n_steps = 4 if rolling else 2
    names = [f"t{i:02d}" for i in range(1, n_steps + 1)]
    parts = [time_settings(n_steps, ["p2030"], rolling=(2.0, 2.0) if rolling else None,
                           extra_solve=[["solve", "s1", "reduce_unit_detail_method", text(level)]] if level else []),
             commodity_node("gas", "gas_node", GAS_PRICE)]
    coefficients = []
    for tag, case in cases.items():
        elec, heat = f"elec_{tag}", f"heat_{tag}"
        parts.append(balance_node(elec, {t: -case.demand[i % 2] for i, t in enumerate(names)}))
        if case.heat:
            parts.append(balance_node(heat, {t: 0.0 for t in names}))
            coefficients.append(["unit__outputNode", [tag, heat], "conversion_flow_coeff", scalar(0.2)])
        parts.append(unit(tag, ["gas_node"], [elec, heat] if case.heat else [elec], {
            **case.conversion, "virtual_unitsize": scalar(100.0), "existing": scalar(1.0),
            "startup_method": text("integer"), "startup_cost": scalar(0.0), "min_load": scalar(case.min_load)}))
        coefficients.append(["unit__outputNode", [tag, elec], "conversion_flow_coeff", scalar(case.k_sink)])
        if case.k_src != 1.0:
            coefficients.append(["unit__inputNode", [tag, "gas_node"], "conversion_flow_coeff", scalar(case.k_src)])
    entities, values = merge(*parts)
    url, scenario = make_oracle_db(tmp_path_factory, name, entities, values + coefficients)
    steps = list(run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(f"{name}_work"),
                                   keep_solutions=True).values())
    assert len(steps) == (2 if rolling else 1) and all(s.solution is not None for s in steps)
    return steps


def _cells(param, tag: str) -> pl.DataFrame:
    return utf8(param.frame).filter(pl.col("p") == tag).sort(pl.all())


def _values(param, tag: str) -> list[float]:
    values = _cells(param, tag)["value"].to_list()
    assert len(values) == 2, tag
    return values


def _units_of(frame: pl.DataFrame | None) -> set[str]:
    return set() if frame is None else set(utf8(frame)["p"].to_list())


def _check_fuel(step, cases: dict[str, Case], fuel: dict[str, list], *, rolling: bool = False) -> None:
    """Every unit serves its demand without slack and burns the fuel of its hand values; the objective is the fuel of
    all of them, at 8760 h over the model's steps."""
    flow = utf8(step.solution.value("v_flow")).sort("d", "t")

    def mw(tag: str, source: str, sink: str) -> list[float]:
        rows = flow.filter((pl.col("p") == tag) & (pl.col("source") == source) & (pl.col("sink") == sink))
        return (rows["value"] * 100.0).to_list()

    assert utf8(step.solution.value("vq_state_up"))["value"].abs().max() < 1e-9
    for tag, case in cases.items():
        if case.heat:
            assert mw(tag, tag, f"elec_{tag}") == pytest.approx(list(case.demand), rel=RTOL), tag
            assert mw(tag, "gas_node", tag) == pytest.approx([float(f) for f in fuel[tag]], rel=RTOL), tag
        else:
            assert mw(tag, "gas_node", f"elec_{tag}") == pytest.approx(list(case.demand), rel=RTOL), tag
    hours = 8760 / (4 if rolling else 2)
    assert float(step.solution.obj) == pytest.approx(
        float(sum(sum(fuel[tag]) for tag in cases)) * hours * GAS_PRICE, rel=RTOL)


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
def test_reduced_units_run_at_full_load_efficiency(tmp_path_factory, rolling) -> None:
    """Full and reduced serve the demand; the fuel is the hand value of each (module docstring), the same at full
    output (t01); the reduced units have no online variables, no part-load section and no curve lines; the input
    limits (and the arc bounds built from them) are the full model's."""
    cases = {tag: case for tag, (case, _fuel) in CURVES.items()}
    assert all(fuel.full[0] == fuel.reduced[0] for _case, fuel in CURVES.values())
    full, reduced = (_solve(tmp_path_factory, f"curves_{level or 'none'}", cases, level, rolling=rolling)
                     for level in (None, "online"))
    for f, r in zip(full, reduced, strict=True):
        _check_fuel(f, cases, {tag: fuel.full for tag, (_case, fuel) in CURVES.items()}, rolling=rolling)
        _check_fuel(r, cases, {tag: fuel.reduced for tag, (_case, fuel) in CURVES.items()}, rolling=rolling)
        fd, whole = r.flex_data, f.flex_data
        assert _units_of(whole.process_online) == set(cases)
        assert fd.process_online is None and fd.process_min_load_eff is None and fd.process_piecewise is None
        assert fd.p_piecewise_slope is None
        for tag, (_case, fuel) in CURVES.items():
            if fuel.limit is None:
                slope, section, folded = DIRECT_SLOPES[tag]
                assert _values(whole.p_slope, tag) == pytest.approx([float(slope)] * 2, rel=1e-12), tag
                assert _values(whole.p_section, tag) == pytest.approx([float(section)] * 2, rel=1e-12), tag
                # slope + section, at most one ulp from the exact value.
                assert _values(fd.p_slope, tag) == pytest.approx([float(folded)] * 2, rel=1e-15), tag
                assert _values(fd.p_section, tag) == [0.0, 0.0], tag
                continue
            assert _cells(fd.p_indirect_input_cap, tag).equals(_cells(whole.p_indirect_input_cap, tag)), tag
            assert _cells(fd.p_flow_upper, tag).equals(_cells(whole.p_flow_upper, tag)), tag
            assert _values(fd.p_indirect_input_cap, tag) == pytest.approx([float(fuel.limit)] * 2, rel=RTOL), tag


# ---------------------------------------------------------------------------
# The reduced unit is the constant_efficiency unit at its full-load efficiency, LP byte for byte.
#
# Dyadic curves so that the full-load slope and the input limit are the same floats on both sides: min_load 0.5
# (pw: the first load share), efficiency 0.5, efficiency_at_min_load 0.4: s = 0.5 × (2.5 − 2) × 2 = 1/2, σ = 3/2.
# W = 1: slope' = 2 = 1/0.5; W = 2 (elec coefficient 2): slope' = 3/2 + 1/4 = 7/4 = 1/(4/7), limit 3/2·2 + 1/2 =
# 7/2 = 2·7/4.  Falling (efficiency 0.4, at min load 0.5): s = −1/2, σ = 3, slope' = 5/2 = 1/0.4 (W = 1, also with
# heat).  Curves (W = 1, slope' = 1/η(1)): one line {0.5: 0.4, 1: 0.5} (the mle W = 1 case); rising
# {0.25: 0.25, 0.5: 0.4, 1: 0.5}: lines 1·ℓ + 3/4 and 3/2·ℓ + 1/2, F(1) = 2 = 1/0.5; peaking below full load
# {0.25: 0.4, 0.5: 0.5, 1: 0.4}: lines 3/2·ℓ + 1/4 and 3·ℓ − 1/2, F(1) = 5/2 = 1/0.4.

#: name -> (the unit, the constant_efficiency twin's efficiency, slope' = 1/efficiency).
TWINS = {
    "mle_w1": (Case(_mle(0.5, 0.4), min_load=0.5), 0.5, 2.0),
    "mle_w2": (Case(_mle(0.5, 0.4), 2.0, min_load=0.5), 4.0 / 7.0, 1.75),
    "falling_one_output": (Case(_mle(0.4, 0.5), heat=False, min_load=0.5), 0.4, 2.5),
    "falling_two_outputs": (Case(_mle(0.4, 0.5), min_load=0.5), 0.4, 2.5),
    "pw_single_line": (Case(_pw([(0.5, 0.4), (1.0, 0.5)]), min_load=0.5), 0.5, 2.0),
    "pw_rising": (Case(_pw([(0.25, 0.25), (0.5, 0.4), (1.0, 0.5)]), min_load=0.25), 0.5, 2.0),
    "pw_peak_below_full_load": (Case(_pw([(0.25, 0.4), (0.5, 0.5), (1.0, 0.4)]), min_load=0.25), 0.4, 2.5),
    # Multi-line at W = 2 (elec coefficient 2, heat 0.2): F(2) = max(1·2 + 3/4, 3/2·2 + 1/2) = 7/2, slope' = 7/4,
    # the slope of the W = 2 min_load_efficiency twin (efficiency 4/7); input limit F(2) = 7/2 = 2·7/4.
    "pw_rising_w2": (Case(_pw([(0.25, 0.25), (0.5, 0.4), (1.0, 0.5)]), 2.0, min_load=0.25), 4.0 / 7.0, 1.75),
}
FALLING = ("falling_one_output", "falling_two_outputs")


def _as_constant(tags) -> dict[str, Case]:
    return {tag: TWINS[tag][0]._replace(conversion=_constant(TWINS[tag][1])) for tag in tags}


def _assert_same_lp(reduced: list, reference: list, tmp_path: Path) -> None:
    """The written MPS byte for byte, and the same objective, in every sub-solve."""
    for i, (a, b) in enumerate(zip(reduced, reference, strict=True)):
        for step, path in ((a, tmp_path / f"a{i}.mps"), (b, tmp_path / f"b{i}.mps")):
            build(step.flex_data).write_mps(path)
        assert (tmp_path / f"a{i}.mps").read_bytes() == (tmp_path / f"b{i}.mps").read_bytes(), i
        assert float(a.solution.obj) == float(b.solution.obj), i


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
def test_reduced_units_are_the_constant_efficiency_units(tmp_path_factory, tmp_path, rolling) -> None:
    """Under ``online`` the units give the LP of the same units authored as ``constant_efficiency`` at their full-load
    efficiency, and their slopes are the hand values."""
    reduced = _solve(tmp_path_factory, "twins", {tag: case for tag, (case, _, _) in TWINS.items()}, "online",
                     rolling=rolling)
    for step in reduced:
        assert step.flex_data.process_piecewise is None and step.flex_data.process_min_load_eff is None
        for tag, (_case, _eff, slope) in TWINS.items():
            assert _values(step.flex_data.p_slope, tag) == [slope, slope], tag
    _assert_same_lp(reduced, _solve(tmp_path_factory, "twins_constant", _as_constant(TWINS), "online", rolling=rolling),
                    tmp_path)


# ---------------------------------------------------------------------------
# integers_min_limits / integers_ramps_min_limits: a min_load_efficiency unit more efficient at min load runs at its
# full-load efficiency (its continuous units online would otherwise rise to the units built without a floor).
#
# mle_neg (module docstring): s = −9/14, σ = 65/14.  Demand 10 and 5 MW, below min load: without the fold the LP sets
# the unit online (units online ≤ 1, no floor) and the fuel is σ·Y + s·100 = 650/14 − 900/14 = −125/7 MW at 10 MW
# and 325/14 − 900/14 = −575/14 MW at 5 MW.  With the fold slope' = σ + s = 4: fuel 40 and 20 MW.  The falling dyadic
# twins (slope' = 5/2) burn 250 and 125 MW at 100 and 50 MW and are again the constant_efficiency units at 0.4 (whose
# online variables have no use either).
#
# A rising unit (mle: 0.4 at full load, 0.25 at min load, s = 9/14) keeps its section and its units online: with no
# floor they carry the output at the least units online, Y / 100, so the fuel is (σ + s)·Y = Y/0.4: 250 and 125 MW.

MIN_LIMITS_LEVELS = ["integers_min_limits", "integers_ramps_min_limits"]
BELOW_MIN_LOAD = {"low": Case(MLE_FALLING, demand=(10.0, 5.0)), "low_one_output": Case(MLE_FALLING, heat=False,
                                                                                       demand=(10.0, 5.0))}


@pytest.mark.parametrize("level, rolling", list(zip(MIN_LIMITS_LEVELS, [False, True])))
def test_min_limits_falling_units_run_at_full_load(tmp_path_factory, tmp_path, level, rolling) -> None:
    cases = {tag: TWINS[tag][0] for tag in FALLING} | BELOW_MIN_LOAD
    fuel = dict.fromkeys(FALLING, [250, 125]) | dict.fromkeys(BELOW_MIN_LOAD, [40, 20])
    reduced = _solve(tmp_path_factory, "falling", cases, level, rolling=rolling)
    for step in reduced:
        _check_fuel(step, cases, fuel, rolling=rolling)
        fd = step.flex_data
        assert fd.process_min_load_eff is None and fd.process_online is None
        for tag in cases:
            assert _values(fd.p_section, tag) == [0.0, 0.0], tag
        for tag in FALLING:
            assert _values(fd.p_slope, tag) == [2.5, 2.5], tag
        for tag in BELOW_MIN_LOAD:
            assert _values(fd.p_slope, tag) == pytest.approx([4.0, 4.0], rel=1e-15), tag
    reference = _solve(tmp_path_factory, "falling_constant", _as_constant(FALLING) | BELOW_MIN_LOAD, level,
                       rolling=rolling)
    _assert_same_lp(reduced, reference, tmp_path)


@pytest.mark.parametrize("level", MIN_LIMITS_LEVELS)
def test_min_limits_rising_unit_keeps_its_section(tmp_path_factory, level) -> None:
    """Beside a falling unit, which leaves both sets."""
    cases = {"rising": Case(MLE), "low": BELOW_MIN_LOAD["low"]}
    step, = _solve(tmp_path_factory, "rising", cases, level)
    _check_fuel(step, cases, {"rising": [250, 125], "low": [40, 20]})
    fd = step.flex_data
    assert _units_of(fd.process_min_load_eff) == _units_of(fd.process_online) == {"rising"}
    assert _values(fd.p_slope, "rising") == pytest.approx([13 / 7] * 2, rel=1e-12)
    assert _values(fd.p_section, "rising") == pytest.approx([9 / 14] * 2, rel=1e-12)


# ---------------------------------------------------------------------------
# A stochastic solve: coal_plant of stochastics.json (one input, one output: remapped, process_piecewise_remap) with
# the rising curve {0.4: 0.30, 0.7: 0.40, 1.0: 0.42}, linear start-ups and min_load 0.4, under online.  Every
# sub-solve (the stochastic solve over its branch periods and the realization solve) runs it as a constant_efficiency
# unit at 0.42: p_slope 1/0.42 everywhere, no curve lines, and its fuel is its output / 0.42 in every step.

STOCHASTICS_JSON = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "stochastics.json"
STOCH_CHAIN = ["base", "init", "system", "2day"]


def test_stochastic_reduced_curve_runs_at_full_load_efficiency(tmp_path_factory) -> None:
    from tests.engine._unit_db import RunCache, b64

    curve_value = b64({"index_type": "float", "data": [[0.4, 0.30], [0.7, 0.40], [1.0, 0.42]]}, "map")
    values = [["unit", "coal_plant", "conversion_method", b64("piecewise_linear", "str")],
              ["unit", "coal_plant", "piecewise_linear_efficiency", curve_value],
              ["unit", "coal_plant", "min_load", b64(0.4, "float")],
              ["unit", "coal_plant", "startup_method", b64("linear", "str")],
              ["solve", "2day_dispatch", "reduce_unit_detail_method", b64("online", "str")]]
    steps, _, _ = RunCache().get(tmp_path_factory, alt="stoch_reduce_online", values=values, base_chain=STOCH_CHAIN,
                                 fixture_json=STOCHASTICS_JSON)
    assert steps
    for name, step in steps.items():
        assert step.solution is not None, name
        fd = step.flex_data
        assert fd.process_piecewise is None and fd.p_piecewise_slope is None, name
        assert utf8(fd.process_piecewise_remap)["p"].to_list() == ["coal_plant"], name
        assert fd.process_online is None or "coal_plant" not in set(utf8(fd.process_online)["p"].to_list()), name
        slope = utf8(fd.p_slope.frame).filter(pl.col("p") == "coal_plant")
        assert slope.height == fd.dt.height and set(slope["value"].to_list()) == {1.0 / 0.42}, name
        flow = utf8(step.solution.value("v_flow")).filter(pl.col("p") == "coal_plant")
        fuel = flow.filter(pl.col("sink") == "coal_plant").select("d", "t", fuel="value")
        out = flow.filter(pl.col("source") == "coal_plant").select("d", "t", out="value")
        both = fuel.join(out, on=["d", "t"], how="inner")
        assert both.height == fd.dt.height and both["out"].max() > 0.0, name
        assert both["fuel"].to_list() == pytest.approx((both["out"] / 0.42).to_list(), rel=RTOL, abs=1e-9), name
