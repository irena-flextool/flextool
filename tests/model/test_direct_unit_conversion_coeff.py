"""The fuel use of a direct (one-input, one-output) unit: its ``conversion_flow_coeff`` is folded into the curve (#10),
and an ``efficiency`` above 1 is a plain output / input ratio (C-6).

A direct unit with non-default input / output ``conversion_flow_coeff`` must behave exactly like the same unit with
coefficients left at their default of 1 and equivalent efficiencies: the coefficient ratio is folded into the unit's
slope (and, for a ``min_load_efficiency`` unit, its section) rather than applied as a second multiplier anywhere else.
Before the fix, the ratio was a no-op for a direct unit (built only for multi-flow / indirect units), so the coefficient
had no effect on the direct unit's fuel, cost or online behaviour.  With ``k_src`` / ``k_sink`` = the input / output
``conversion_flow_coeff``:

    slope   = slope0 * k_sink / k_src
    section = section0 / k_src    (min_load_efficiency only)

``efficiency`` is not bounded to 1: a heat pump with COP 3 has efficiency 3, and a desalination unit with an
electricity input and a water output in m³ has the m³ per MWh ratio (e.g. 250).  No engine code clamps or rounds it:
slope = 1 / efficiency, and every reported input is output / efficiency.

One model of ``tests.json`` (init / west / coal, 48 h) holds all the units, 100 MW each from coal_market to west, once
as a single solve and once in two rolls of 24 h (a roll seeds its curves on a path of its own).
"""
from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

from tests.db_utils import b64
from tests.engine._lp_rows import assert_same_part
from tests.engine._unit_db import PLANT_CHAIN, RunCache, make_db, run, utf8, write_run_outputs

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SOLVE = "y2020_2day_dispatch"
ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(24.0)],
         ["solve", SOLVE, "rolling_solve_jump", b64(24.0)]]
CURVE = {"conversion_method": "min_load_efficiency", "startup_method": "linear", "min_load": 0.3}
STEEP = {"min_load": 0.4, "efficiency": 0.5, "efficiency_at_min_load": 0.4}

#: unit -> (its parameters, k_src and k_sink, slope, section), by hand:
#: constant  1 / 0.4 · 0.5 / 2 = 0.625, the slope of efficiency 1.6
#: curve     section0 = 0.3 · (1/0.35 − 1/0.45) / 0.7 = 0.3 · (40/63) / 0.7 = 40/147, slope0 = 20/9 − 40/147 = 860/441;
#:           slope = 860/441 · 0.25 = 215/441, section = 20/147 = 60/441.  The same curve has the efficiencies
#:           1 / (215/441 + 60/441) = 441/275 at full load and 0.3 / (0.3 · 215/441 + 60/441) = 132.3/124.5 = 441/415 at
#:           minimum load.
#: steep     section0 = 0.4 · (1/0.4 − 1/0.5) / 0.6 = 1/3, slope0 = 2 − 1/3 = 5/3; slope = 5/3 · 3/2 = 2.5, section = 1/6.
#:           A coefficient of 0 leaves both unscaled.  Without an efficiency at minimum load the curve is flat: 2 and 0.
#: no_efficiency  the default efficiency is 1.
UNITS = {
    "constant_coeff": ({"efficiency": 0.4}, (2.0, 0.5), 0.625, None),
    "constant_twin": ({"efficiency": 1.6}, None, 0.625, None),
    "curve_coeff": ({**CURVE, "efficiency": 0.45, "efficiency_at_min_load": 0.35}, (2.0, 0.5), 215 / 441, 60 / 441),
    "curve_twin": ({**CURVE, "efficiency": 441 / 275, "efficiency_at_min_load": 441 / 415}, None, 215 / 441, 60 / 441),
    "cop_3": ({"efficiency": 3.0}, None, 1 / 3, None),
    "m3_per_mwh_250": ({"efficiency": 250.0}, None, 0.004, None),
    "curve_scaled_up": ({**CURVE, **STEEP}, (2.0, 3.0), 2.5, 1 / 6),
    "curve_zero_coeff": ({**CURVE, **STEEP}, (0.0, 3.0), 5 / 3, 1 / 3),
    "curve_flat": ({**CURVE, "min_load": 0.4, "efficiency": 0.5}, None, 2.0, 0.0),
    "no_efficiency": ({}, None, 1.0, None),
}


def _run(tmp_path_factory, rolling: bool):
    entities, values = [], []
    for unit, (params, coeffs, _slope, _section) in UNITS.items():
        ends = [["unit__inputNode", [unit, "coal_market"]], ["unit__outputNode", [unit, "west"]]]
        entities += [["unit", unit, None], *([*end, None] for end in ends)]
        values += [["unit", unit, name, b64(value)] for name, value in {"existing": 100.0, **params}.items()]
        values += [[*end, "conversion_flow_coeff", b64(k)] for end, k in zip(ends, coeffs or ())]
    steps, folder, scenario = _RUNS.get(tmp_path_factory, alt=f"curves_{rolling}", base_chain=PLANT_CHAIN,
                                        values=values + (ROLLS if rolling else []), entities=entities, results=True)
    assert len(steps) == (2 if rolling else 1)
    return steps, folder, scenario


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
def test_curves_of_direct_units(tmp_path_factory, rolling) -> None:
    for name, step in _run(tmp_path_factory, rolling)[0].items():
        slopes, sections = (utf8(param.frame) for param in (step.flex_data.p_slope, step.flex_data.p_section))
        for unit, (_params, _coeffs, slope, section) in UNITS.items():
            for frame, value in ((slopes, slope), (sections, section)):
                found = frame.filter(pl.col("p") == unit)["value"].to_list()
                assert found == ([] if value is None else pytest.approx([value] * step.flex_data.dt.height, rel=1e-9)), (
                    name, unit)


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
@pytest.mark.parametrize("kind", ["constant", "curve"])
def test_a_unit_with_coefficients_is_the_unit_with_the_equivalent_efficiencies(tmp_path_factory, kind, rolling) -> None:
    """Every column of the one has the bounds, the cost and the coefficients of the other's: the ratio acts in the curve
    alone.  (The two curves come from other float operations, so to 1e-9.)"""
    for step in _run(tmp_path_factory, rolling)[0].values():
        assert_same_part(step, f"{kind}_coeff", f"{kind}_twin", rel=1e-9)


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
def test_efficiency_above_one_gives_input_output_over_efficiency(tmp_path_factory, rolling) -> None:
    """In the written ``unit_inputNode_dt_ee`` / ``unit_outputNode_dt_ee`` tables (full precision; the CSV results round
    to 6 decimals)."""
    out_dir = write_run_outputs(*_run(tmp_path_factory, rolling), tmp_path_factory.mktemp("curves_out"))

    def flow(name: str, unit: str, node: str) -> pd.Series:
        frame = pd.read_parquet(out_dir / f"{name}.parquet").set_index(["period", "time"])
        return frame[str((out_dir.name, unit, node))].astype(float)

    for unit, efficiency in (("cop_3", 3.0), ("m3_per_mwh_250", 250.0)):
        fuel = flow("unit_inputNode_dt_ee", unit, "coal_market").abs()
        out = flow("unit_outputNode_dt_ee", unit, "west")
        assert len(out) == 48 and list(fuel.index) == list(out.index)
        assert out.min() > 0.0, "the unit must produce for the ratio to be tested"
        assert fuel.to_list() == pytest.approx((out / efficiency).to_list(), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("rolling", [False, True], ids=["single", "rolling"])
def test_the_csv_dump_shows_the_curves_of_the_solve(tmp_path_factory, tmp_path, rolling) -> None:
    """``--csv-dump`` writes ``pdtProcess_slope.csv`` and ``pdtProcess_section.csv`` of the last sub-solve from the values
    its LP used."""
    step = list(_run(tmp_path_factory, rolling)[0].values())[-1]
    step.flex_data.dump_csvs(tmp_path)
    for name, column in (("slope", 2), ("section", 3)):
        dump = pl.read_csv(tmp_path / "solve_data" / f"pdtProcess_{name}.csv")
        assert dump.columns == ["process", "period", "time", "value"]
        for unit, row in UNITS.items():
            found = dump.filter(pl.col("process") == unit)["value"].to_list()
            want = [] if row[column] is None else [row[column]] * (24 if rolling else 48)
            assert found == pytest.approx(want, rel=1e-9), (name, unit)


def test_a_zero_coefficient_is_reported_once_in_a_run(tmp_path_factory, caplog) -> None:
    """Two rolls, one warning that names the unit with a ``conversion_flow_coeff`` of 0."""
    unit = "zero_coeff"
    ends = [["unit__inputNode", [unit, "coal_market"]], ["unit__outputNode", [unit, "west"]]]
    url, scenario = make_db(tmp_path_factory, alt="zero_coeff_rolls", base_chain=PLANT_CHAIN,
                            entities=[["unit", unit, None], *([*end, None] for end in ends)],
                            values=[["unit", unit, "existing", b64(100.0)],
                                    [*ends[0], "conversion_flow_coeff", b64(0.0)], *ROLLS])
    with caplog.at_level("WARNING", logger="flextool"):
        assert len(run(tmp_path_factory, url, scenario)) == 2
    found = [r.getMessage() for r in caplog.records if "conversion_flow_coeff is 0" in r.getMessage()]
    assert len(found) == 1 and f"['{unit}']" in found[0]
