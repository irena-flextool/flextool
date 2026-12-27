"""A one-line ``piecewise_linear`` unit is a ``min_load_efficiency`` unit (``specs/piecewise_efficiency_final.md``
§2.2, §3.2; tests T1, T1-R, T4 overwrite part, T8 part).

A two-point curve ``{ℓ₀: η₀, 1: η₁}`` with ``η₀ < η₁`` and ``min_load = ℓ₀`` is the ``min_load_efficiency`` curve
through ``(min_load, efficiency_at_min_load) = (ℓ₀, η₀)`` and ``(1, efficiency) = (1, η₁)``: one line, input =
α·output + β·online with

    β = ℓ₀ · (1/η₀ − 1/η₁) · (1/(1 − ℓ₀)),   α = 1/η₁ − β

the same float operations as ``_derived._process_flows._mle_section`` / ``_mle_slope``.  So the two units give the same model,
bit for bit: the same ``p_slope`` / ``p_section`` / ``process_min_load_eff``, the same capacity parameters
derived from them (``p_indirect_input_cap``, ``p_flow_upper``) and the same LP (every row, column, bound and
coefficient; the written MPS byte for byte).

A model of all the units (:data:`UNITS`, each with a curve of its own) is solved twice, once with ``piecewise_linear``
units and once with ``min_load_efficiency`` units of the same names: as a single solve, under
``reduce_unit_detail_method online``, in rolls, with forecasts (branch periods inherit the anchor's curve) and as an
investment solve that hands its capacity to a dispatch solve.  A curve is given once or per period, by turns
(CLAUDE.md, a parameter with several shapes).

A solve period without a curve stops the run (E11).  A curve with two or more lines gets its lines and capacity
parameters at the load boundary (checked here against the hand-derived O1 lines).

Databases are built from JSON fixtures (``tests/fixtures/tests.json``, ``stochastics.json``), never a checked-in
``.sqlite``.  Every run has ``FLEXTOOL_AUTOSCALE_STRICT=1``.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import FIXTURES, scenario_chain
from tests.engine._lp_rows import lp_by_name
from tests.engine._unit_db import RunCache, b64, build, make_db, utf8

pytestmark = pytest.mark.solver

STOCHASTICS_JSON = FIXTURES / "stochastics.json"
SOLVE = "y2020_2day_dispatch"
_RUNS = RunCache()


# ---------------------------------------------------------------------------
# Values


def curve(points: list[tuple[float, float]]) -> list:
    """A curve (map over load shares, float keys)."""
    return b64({"index_type": "float", "data": [[k, v] for k, v in points]}, "map")


def curve_per_period(per: dict[str, list[tuple[float, float]]]) -> list:
    """A curve per period (map over periods of maps over load shares)."""
    return b64({"index_type": "str", "index_name": "period", "data": [
        [d, {"type": "map", "index_type": "float", "data": [[k, v] for k, v in pts]}] for d, pts in per.items()]},
        "map")


#: unit -> (its curve ``(ℓ₀, η₀, η₁)``, start-ups, its own values, ``conversion_flow_coeff`` per arc).  Direct units
#: burn coal for the electricity node; the units with two outputs, weighted 1 and 2, give heat too.  A rising curve gets
#: automatic linear start-ups (:data:`AUTOMATIC`: none authored on the piecewise unit; min_load_efficiency needs them).
#: ``flat`` has one efficiency at three points (merged to one line, intercept 0): the twin has constant_efficiency.
AUTOMATIC = object()
UNITS = {
    "linear": ((0.4, 0.30, 0.42), "linear", {"startup_cost": 100.0}, {}),
    "binary": ((0.35, 0.28, 0.41), "integer", {"startup_cost": 80.0}, {}),
    "input_coeff_2": ((0.3, 0.31, 0.43), "linear", {}, {"coal_market": 2.0}),
    "two_outputs": ((0.3, 0.6, 0.9), AUTOMATIC, {}, {"power": 1.0, "heat": 2.0}),
    "flat": ((0.3, 0.8, 0.8), None, {}, {"power": 1.0, "heat": 2.0}),
}


def _model(kind: str, units: dict[str, str], *, power: str, heat: str, period: str) -> tuple[list, list]:
    """``(entities, values)`` of the *units* ``{name: shape of the curve}`` (:data:`UNITS`), piecewise_linear for *kind*
    ``pw`` and min_load_efficiency for ``mle``.  *shape* ``constant``, or ``period``: a map with *period* alone."""
    entities, values = [], []
    for unit, shape in units.items():
        (l0, e0, e1), startup, own, coeffs = UNITS[unit]
        nodes = {"coal_market": "coal_market", "power": power, **({"heat": heat} if "heat" in coeffs else {})}
        arcs = {role: ["unit__inputNode" if role == "coal_market" else "unit__outputNode", [unit, node]]
                for role, node in nodes.items()}
        entities += [["unit", unit, None], *([*arc, None] for arc in arcs.values())]
        params = {"existing": 500.0, **own}
        if kind == "pw":
            points = [(l0, e0), (1.0, e1)] if unit != "flat" else [(l0, e0), (0.6, e0), (1.0, e1)]
            params |= {"conversion_method": "piecewise_linear", "piecewise_linear_efficiency":
                       curve(points) if shape == "constant" else curve_per_period({period: points})}
        elif unit == "flat":
            params |= {"conversion_method": "constant_efficiency", "efficiency": e1}
        else:
            params |= {"conversion_method": "min_load_efficiency", "efficiency": e1, "efficiency_at_min_load": e0}
        if unit != "flat":
            params["min_load"] = l0
        if startup is AUTOMATIC:
            startup = "linear" if kind == "mle" else None
        if startup:
            params["startup_method"] = startup
        values += [["unit", unit, name, v if isinstance(v, list) else b64(v)] for name, v in params.items()]
        values += [[*arcs[role], "conversion_flow_coeff", b64(k)] for role, k in coeffs.items()]
    return entities, values


ROLLING = [["solve", SOLVE, "solve_mode", b64("rolling_window")],
           ["solve", SOLVE, "rolling_solve_horizon", b64(24.0)],
           ["solve", SOLVE, "rolling_solve_jump", b64(12.0)]]
_STOCH_HEAT = [["node", "heat_s", "node_type", b64("balance")], ["node", "heat_s", "inflow", b64(-100.0)],
               ["node", "heat_s", "penalty_up", b64(5000.0)], ["node", "heat_s", "penalty_down", b64(5000.0)]]
INVEST = "invest_1year_5weeks"


def _invested(existing: float, unitsize: float | None) -> dict[str, float | str]:
    return {"existing": existing, "invest_method": "invest_total", "invest_cost": 50.0, "invest_max_total": 3000.0,
            "lifetime_technical": 30.0, "lifetime_method": "reinvest_automatic",   # the default before data version 86
            "discount_rate": 0.05, "fixed_cost": 1.0, **({"virtual_unitsize": unitsize} if unitsize else {})}


#: ``invest_1year_5weeks`` (p2020 on the 2day timeset) before the dispatch solve.
_CHAIN = [["model", "flexTool", "solves", b64([INVEST, SOLVE])],
          ["solve", INVEST, "invest_periods", b64(["p2020"])],
          ["solve", INVEST, "realized_invest_periods", b64(["p2020"])],
          ["solve", INVEST, "period_timeset", b64({"index_type": "str", "data": [["p2020", "2day"]]}, "map")],
          ["solve", INVEST, "solve_mode", b64("single_solve")]]
_ON_TESTS = dict(power="west", heat="heat", period="p2020")
_CHP = ["init", "west", "coal_chp", "heat"]
#: case -> (the units' curve shapes, their nodes and period, values of the solve and the units, options of the run, solves)
CASES = {
    "single": (dict.fromkeys(UNITS, "constant"), _ON_TESTS, [], dict(base_chain=_CHP), 1),
    "reduce_online": (dict.fromkeys(UNITS, "period"), _ON_TESTS,
                      [["solve", SOLVE, "reduce_unit_detail_method", b64("online")]], dict(base_chain=_CHP), 1),
    "rolling": ({"linear": "constant", "two_outputs": "period", "flat": "constant"}, _ON_TESTS, ROLLING,
                dict(base_chain=_CHP), 4),
    "stochastic": ({"linear": "period", "two_outputs": "constant", "flat": "period"},
                   dict(power="demand_node", heat="heat_s", period="period1"), _STOCH_HEAT,
                   dict(base_chain=scenario_chain(STOCHASTICS_JSON, "2_day_stochastic_dispatch"),
                        fixture_json=STOCHASTICS_JSON, entities=[["node", "heat_s", None]]), 1),
    "invest_then_dispatch": ({"two_outputs": "period", "linear": "period"}, _ON_TESTS, [
        *_CHAIN, *(["unit", unit, name, b64(value)] for unit, own in (
            ("two_outputs", _invested(0.0, None)), ("linear", _invested(200.0, 100.0))) for name, value in own.items())],
        dict(base_chain=_CHP), 2),
}


def _run(tmp_path_factory, case: str, kind: str, **options) -> tuple[dict, Path]:
    units, nodes, extra, run, solves = CASES[case]
    entities, values = _model(kind, units, **nodes)
    own = {(row[1], row[2]) for row in extra if row[0] == "unit"}       # these replace the unit's
    values = [row for row in values if not (row[0] == "unit" and (row[1], row[2]) in own)]
    steps, folder, _ = _RUNS.get(tmp_path_factory, alt=f"{case}_{kind}", values=values + extra, **options, **{
        **run, "entities": run.get("entities", []) + entities})
    assert len(steps) == solves, list(steps)
    return steps, folder


# ---------------------------------------------------------------------------
# LP and parameter views


def _mps(pb, path: Path) -> bytes:
    pb.write_mps(path)
    return path.read_bytes()


def _frame(value) -> pl.DataFrame | None:
    if value is None:
        return None
    f = value.frame if hasattr(value, "frame") else value
    return utf8(f.collect() if isinstance(f, pl.LazyFrame) else f)


FIELDS = ("p_slope", "p_section", "process_min_load_eff", "p_indirect_input_cap", "p_flow_upper", "p_min_load",
          "process_online", "process_minload")


def _assert_same_model(steps: dict, ref: dict, label: str, tmp_path: Path, *, fields=FIELDS) -> None:
    """Same steps; per step the same ``fields`` (values bit for bit), the same LP and the same written MPS."""
    assert list(steps) == list(ref), f"{label}: steps {list(steps)} vs {list(ref)}"
    for name in ref:
        fd, fd_ref = steps[name].flex_data, ref[name].flex_data
        for field in fields:
            got, want = _frame(getattr(fd, field)), _frame(getattr(fd_ref, field))
            assert (got is None) == (want is None), f"{label} {name}: {field} {got} vs {want}"
            if got is not None:
                assert got.equals(want), f"{label} {name}: {field} differs\n{got}\n{want}"
        pb, pb_ref = build(fd), build(fd_ref)
        assert lp_by_name(pb) == lp_by_name(pb_ref), f"{label} {name}: the LP differs"
        safe = name.replace("/", "_")
        assert _mps(pb, tmp_path / f"{safe}_a.mps") == _mps(pb_ref, tmp_path / f"{safe}_b.mps"), \
            f"{label} {name}: the written MPS differs"
        assert float(steps[name].solution.obj) == float(ref[name].solution.obj), f"{label} {name}: objective"


@pytest.mark.parametrize("case", list(CASES))
def test_a_curve_of_one_line_is_min_load_efficiency(tmp_path_factory, tmp_path, case) -> None:
    results = {"results": True} if case == "single" else {}
    steps, _ = _run(tmp_path_factory, case, "pw", **results)
    ref, _ = _run(tmp_path_factory, case, "mle", **results)
    _assert_same_model(steps, ref, case, tmp_path)


@pytest.mark.parametrize("case", list(CASES))
def test_section_and_slope_by_hand(tmp_path_factory, case) -> None:
    """β and α of the module's docstring for every unit and step, the branch periods of the forecasts included; on
    ``input_coeff_2`` both are folded by the input's conversion_flow_coeff 2 (β / 2, α / 2).  ``flat`` has no section.
    Under *online* the section is 0 and the slope the input per output at full load, α + β / W with W the weighted output
    of a full unit: 1, or 2 for ``two_outputs``, all of whose capacity may go to the output that weighs 2."""
    units = CASES[case][0]
    for name, step in _run(tmp_path_factory, case, "pw", **({"results": True} if case == "single" else {}))[0].items():
        fd = step.flex_data
        assert fd.process_piecewise is None
        curved = set() if case == "reduce_online" else {unit for unit in units if unit != "flat"}
        assert (set() if fd.process_min_load_eff is None else set(utf8(fd.process_min_load_eff)["p"])) == curved, name
        for unit in units:
            (l0, e0, e1), _startup, _own, coeffs = UNITS[unit]
            k_src = coeffs.get("coal_market", 1.0)
            beta = l0 * (1.0 / e0 - 1.0 / e1) * (1.0 / (1.0 - l0))
            full_load = 0.0 if unit in curved else beta / coeffs.get("heat", 1.0)
            for param, value in ((fd.p_section, None if unit == "flat" else beta / k_src if unit in curved else 0.0),
                                 (fd.p_slope, (1.0 / e1 - beta + full_load) / k_src)):
                found = [] if param is None else utf8(param.frame).filter(pl.col("p") == unit)["value"].to_list()
                assert found == ([] if value is None else pytest.approx([value] * fd.dt.height, rel=1e-14)), (name, unit)


def test_a_flat_curve_alone_has_no_section(tmp_path_factory) -> None:
    """Beside a rising curve ``flat`` has no row in the section's table; alone in the model there is no table (a unit of
    constant efficiency has none)."""
    entities, values = _model("pw", {"flat": "constant"}, **_ON_TESTS)
    steps, _, _ = _RUNS.get(tmp_path_factory, alt="flat_alone", values=values, entities=entities, base_chain=_CHP)
    ((_name, step),) = steps.items()
    assert step.flex_data.p_section is None and step.flex_data.process_min_load_eff is None
    slope = utf8(step.flex_data.p_slope.frame).filter(pl.col("p") == "flat")["value"].to_list()
    assert slope == pytest.approx([1.0 / 0.8] * 48, rel=1e-14)


def test_hand_derived_slope_and_section(tmp_path_factory) -> None:
    """``linear`` {0.4: 0.30, 1: 0.42}: β = 0.4·(1/0.3 − 1/0.42)/0.6 = 0.4·(20/21)/0.6 = 40/63, α = 1/0.42 − β =
    50/21 − 40/63 = 110/63 (the oracle's O1 two-point curve; slope + section = 1/0.42)."""
    ((step,), _folder) = (list(x.values()) if isinstance(x, dict) else x for x in _run(
        tmp_path_factory, "single", "pw", results=True))
    for param, value in ((step.flex_data.p_slope, Fraction(110, 63)), (step.flex_data.p_section, Fraction(40, 63))):
        (found,) = set(utf8(param.frame).filter(pl.col("p") == "linear")["value"].to_list())
        assert found == pytest.approx(float(value), rel=1e-15)


def test_written_outputs_are_those_of_min_load_efficiency(tmp_path_factory) -> None:
    """Every output file the single runs write (parquet) is the same for the curve units and their min_load_efficiency
    twins (the reported input of a direct unit adds the section on the units online, process_min_load_eff)."""
    wa, wb = (_run(tmp_path_factory, "single", kind, results=True)[1] for kind in ("mle", "pw"))
    fa = {p.relative_to(wa): p for p in wa.rglob("*.parquet")}
    fb = {p.relative_to(wb): p for p in wb.rglob("*.parquet")}
    assert fa and set(fa) == set(fb), sorted(map(str, set(fa) ^ set(fb)))
    diffs = [str(k) for k in sorted(fa) if not pl.read_parquet(fa[k]).equals(pl.read_parquet(fb[k]))]
    assert not diffs, diffs


# ---------------------------------------------------------------------------
# E11 and the multi-line parameters


PLANT = ["init", "west", "coal", "coal_min_load"]


def _plant(value: list) -> list:
    """coal_plant (coal_market -> west, the alternative's linear start-ups and start-up cost) with the curve *value*."""
    return [["unit", "coal_plant", "conversion_method", b64("piecewise_linear")],
            ["unit", "coal_plant", "piecewise_linear_efficiency", value], ["unit", "coal_plant", "min_load", b64(0.4)]]


def test_E11_no_curve_for_a_solve_period(tmp_path_factory) -> None:
    from flextool.engine import run_chain_from_db

    l0, e0, e1 = UNITS["linear"][0]
    # p2025 is a period of the database (model.periods_available) that the solve does not use.
    url, scen = make_db(tmp_path_factory, alt="e11", base_chain=PLANT, values=_plant(
        curve_per_period({"p2025": [(l0, e0), (1.0, e1)]})) + [
        ["model", "flexTool", "periods_available", b64({"value_type": "str", "data": ["p2020", "p2025"]},
                                                         "array")]])
    with pytest.raises(FlexToolConfigError) as err:
        run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("e11_w"))
    assert ("unit 'coal_plant': piecewise_linear_efficiency has no curve for period p2020 of solve "
            "y2020_2day_dispatch") in str(err.value)


def test_E11_rolling_names_the_user_solve_at_the_first_roll(tmp_path_factory, monkeypatch) -> None:
    """A rolling solve over p2030 and p2035 whose curve per period has p2030 only: the run stops at the load of its
    first roll (the periods of the user's solve are checked once), and the message names the user's solve s1,
    not the roll."""
    from flextool.engine import run_chain_from_db
    from flextool.engine.preprocess.params import _piecewise
    from tests.model._piecewise_oracle_db import (
        balance_node, commodity_node, make_oracle_db, merge, time_settings, unit,
    )

    from pathlib import Path as _Path

    from flextool.engine.preprocess.params import _derived

    loads: list[str] = []
    original = _piecewise.apply_piecewise_curves

    def spy(flex_data, db_reader, provider=None):
        loads.append(str(_derived._scope._read_active_solve(_Path("."), provider=provider)))
        return original(flex_data, db_reader, provider)

    monkeypatch.setattr(_piecewise, "apply_piecewise_curves", spy)
    ents, vals = merge(time_settings(3, ["p2030", "p2035"], rolling=(2.0, 1.0)),
                       commodity_node("fuel", "fuel_node", 10.0), balance_node("elec", -40.0),
                       unit("G", ["fuel_node"], ["elec"], {
                           "conversion_method": b64("piecewise_linear"), "existing": b64(100.0),
                           "piecewise_linear_efficiency": curve_per_period({"p2030": [(0.5, 0.4), (1.0, 0.5)]})}))
    url, scen = make_oracle_db(tmp_path_factory, "e11_roll", ents, vals)
    with pytest.raises(FlexToolConfigError) as err:
        run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("e11_roll_w"))
    assert str(err.value) == "unit 'G': piecewise_linear_efficiency has no curve for period p2035 of solve s1."
    assert len(loads) == 1 and "_roll_" in loads[0], f"the run did not stop at the first roll: {loads}"


def test_multi_line_curve_parameters(tmp_path_factory) -> None:
    """The O1 curve {0.4: 0.30, 0.7: 0.40, 1: 0.42} on coal_plant (online, linear start-ups): the lines and the
    capacity parameters at the load boundary.  Hand-derived (oracle §2): seg 1 α = 25/18, β = 7/9; seg 2 α =
    265/126, β = 5/18 (no origin line, the efficiency rises); p_slope = 1/η(1) = 50/21; the input-arc limit is the
    full-load fuel max_g(α_g·W + β_g) with W = 1, i.e. 265/126 + 5/18 = 50/21 (one input, conversion_flow_coeff 1,
    input_share_max 1); a one-input one-output unit is remapped.  The solve runs (conversion_piecewise)."""
    steps, _, _ = _RUNS.get(tmp_path_factory, alt="multi", base_chain=PLANT,
                            values=_plant(curve([(0.4, 0.30), (0.7, 0.40), (1.0, 0.42)])))
    fd = list(steps.values())[-1].flex_data
    lines = {(seg, d): (a, b) for (seg, d, a), b in zip(
        utf8(fd.p_piecewise_slope.frame).select("seg", "d", "value").iter_rows(),
        utf8(fd.p_piecewise_intercept.frame)["value"].to_list())}
    want = {"1": (Fraction(25, 18), Fraction(7, 9)), "2": (Fraction(265, 126), Fraction(5, 18))}
    assert {seg for seg, _ in lines} == set(want) and {d for _, d in lines} == {"p2020"}
    for (seg, _d), (a, b) in lines.items():
        assert a == pytest.approx(float(want[seg][0]), rel=1e-14)
        assert b == pytest.approx(float(want[seg][1]), rel=1e-14)
    for field in ("process_piecewise", "process_piecewise_needs_online", "process_piecewise_remap"):
        assert utf8(getattr(fd, field))["p"].to_list() == ["coal_plant"], field
    assert set(utf8(fd.p_slope.frame).filter(pl.col("p") == "coal_plant")["value"].to_list()) == {1.0 / 0.42}
    cap = utf8(fd.p_indirect_input_cap.frame).filter(pl.col("p") == "coal_plant")
    assert cap.height > 0 and set(cap.select("source", "sink").unique().rows()) == {("coal_market", "coal_plant")}
    assert cap["value"].to_list() == pytest.approx([float(Fraction(50, 21))] * cap.height, rel=1e-14)
    pts = fd.p_piecewise_points.with_columns(pl.col("d").cast(pl.Utf8)).sort("load")
    assert pts.select("d", "load", "eff").rows() == [("p2020", 0.4, 0.30), ("p2020", 0.7, 0.40),
                                                     ("p2020", 1.0, 0.42)]
