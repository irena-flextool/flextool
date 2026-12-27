"""User-constraint ``constant`` as a period map (database version 77).

Four ``less_than`` constraints stand side by side on the output flow of one unit: a constant, a period map that repeats it,
a period map with a value of its own per period, and one without a ``constant`` (the default 0).  Every row of every solve,
roll and forecast branch has the flow of its step on the left and the value of its period on the right.  A map that misses
a period of the solve is an error naming the constraint.  Fixtures: ``tests.json`` and ``stochastics.json``, built from JSON.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64_map
from tests.engine._lp_rows import row_bounds, row_terms
from tests.engine._unit_db import FLEXTOOL_ROOT, PLANT, PLANT_CHAIN, b64, build, make_db, run
from tests.model._weekly_rolling import THREE_ROLLS

ROLL_PERIODS = ["p2020", "p2025", "p2030", "p2035"]
# dispatch_fullYear_roll with a 48 h horizon and a 36 h jump instead of 8 h / 4 h: two rolls in each of the four
# 72-h periods (8 rolls, not 72), the second roll of a period reaching into the next period.
ROLL_LONG_JUMP = [["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", b64(48.0, "float")],
                  ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", b64(36.0, "float")]]
STOCH_JSON = {"fixture_json": FLEXTOOL_ROOT / "tests" / "fixtures" / "stochastics.json"}
COAL = ["coal_plant", "demand_node"]

#: ``{case: (alternatives, the arc, its periods, more values, options of make_db)}``
CASES = {
    "single": (PLANT_CHAIN, [PLANT, "west"], ["p2020"], [], {}),
    "rolling": (["init", "west", "battery", "wind", "fullYear", "dispatch_fullYear_roll"], ["wind_plant", "west"], ROLL_PERIODS,
                ROLL_LONG_JUMP, {}),
    "stochastic": (["base", "init", "system", "2day"], COAL, ["period1"], [], STOCH_JSON),
    "rolling_stochastic": (["init", "base", "system", "1week_rolling"], COAL, ["period1"], [THREE_ROLLS], STOCH_JSON),
}


def _steps(tmp_path_factory, case: str, constants: dict) -> list:
    """The solves of ``case`` with a constraint per entry of ``constants`` (``None``: no value)."""
    chain, arc, _, more, options = CASES[case]
    values = [*more, *(["constraint", c, "sense", b64("less_than", "str")] for c in constants),
              *(["constraint", c, "constant", v] for c, v in constants.items() if v is not None),
              ["unit__outputNode", arc, "constraint_flow_coeff", b64_map(dict.fromkeys(constants, 1.0), "constraint")]]
    url, scen = make_db(tmp_path_factory, alt=f"uc_const_{case}", values=values, base_chain=chain,
                        entities=[["constraint", c, None] for c in constants], **options)
    return list(run(tmp_path_factory, url, scen).values())


@pytest.mark.parametrize("case", list(CASES))
def test_each_period_has_its_constant_in_every_solve(tmp_path_factory, case) -> None:
    periods = CASES[case][2]
    own = {d: 310.0 + 10.0 * i for i, d in enumerate(periods)}
    steps = _steps(tmp_path_factory, case, {"c_const": b64(300.0, "float"), "c_map": b64_map(dict.fromkeys(periods, 300.0)),
                                            "c_own": b64_map(own), "c_default": None})
    assert len(steps) == {"single": 1, "rolling": 8, "stochastic": 1, "rolling_stochastic": 3}[case]
    seen = set()
    for step in steps:
        pb = build(step.flex_data)
        bounds = row_bounds(pb, "process_constraint_less_than")
        rows = {tuple(r[r.index("[") + 1:-1].split(",")): (terms, bounds[r][1])
                for r, terms in row_terms(pb, "process_constraint_less_than").items()}
        cells = {key[1:] for key in rows}
        assert set(rows) == {(c, *cell) for c in ("c_const", "c_map", "c_own", "c_default") for cell in cells}
        for d, t in cells:
            period = d.split("_")[0]        # a forecast branch takes the value of its period
            seen.add(period)
            assert [rows[c, d, t][1] for c in ("c_const", "c_map", "c_own", "c_default")] == [300.0, 300.0, own[period], 0.0]
            terms = rows["c_const", d, t][0]
            assert terms and all(rows[c, d, t][0] == terms for c in ("c_map", "c_own", "c_default"))
    assert seen == set(periods)


def test_period_map_missing_a_period_is_an_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match="c_cap.*p2020"):
        _steps(tmp_path_factory, "single", {"c_cap": b64_map({"p2030": 300.0}), "c_other": None})
