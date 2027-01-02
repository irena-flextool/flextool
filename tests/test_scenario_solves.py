"""Tests for :func:`flextool.scenario_solves.read_scenario_solves`.

The Calibrate-investments GUI enumerates the solves a scenario runs and flags
which are investment solves (non-empty ``invest_periods`` Array).  These tests
assert the ordered enumeration, the invest/dispatch flag, and the loud error on
an unknown scenario.

The fixture is built from the FlexTool JSON schema (CLAUDE.md invariant #3 —
never read a checked-in ``.sqlite``): a model whose ``solves`` Array lists an
investment solve (non-empty ``invest_periods``) followed by a dispatch solve
(no ``invest_periods``), all pinned to one alternative in one scenario.
"""

from __future__ import annotations

import logging

import pytest
from spinedb_api import Array

from flextool._errors import FlexToolConfigError
from flextool.engine.input._solve_config import SolveConfig
from flextool.input_data import load_input
from flextool.scenario_solves import SolveInfo, read_scenario_solves

from tests.db_utils import new_db

SCENARIO = "calib_scen"
ALT = "calib_base"
MODEL = "flexModel"
INVEST_SOLVE = "invest_solve"
DISPATCH_SOLVE = "dispatch_solve"


def _build_db(db_path: str) -> str:
    """Schema-complete DB: model.solves = [invest, dispatch]; one scenario."""

    entities = [
        ("model", MODEL, None),
        ("solve", INVEST_SOLVE, None),
        ("solve", DISPATCH_SOLVE, None),
    ]
    parameter_values = [
        # Ordered solve list the scenario runs.
        ("model", MODEL, "solves", Array([INVEST_SOLVE, DISPATCH_SOLVE]), ALT),
        # Investment solve: non-empty invest_periods.
        ("solve", INVEST_SOLVE, "invest_periods", Array(["y2050"]), ALT),
        # Dispatch solve: invest_periods intentionally absent.
    ]

    return new_db(db_path, alternatives=[(ALT, "calibrate fixture")],
                  scenarios=[(SCENARIO, True, "calibrate scenario")], scenario_alternatives=[(SCENARIO, ALT)],
                  entities=entities, parameter_values=parameter_values)


def test_enumerates_solves_in_order_with_invest_flags(tmp_path):
    url = _build_db(str(tmp_path / "calib.sqlite"))
    solves = read_scenario_solves(url, SCENARIO)

    # Both solves returned, in the scenario's model.solves order.
    assert [s.name for s in solves] == [INVEST_SOLVE, DISPATCH_SOLVE]
    # Invest solve flagged True; dispatch solve (absent invest_periods) False.
    assert solves[0].has_invest_periods is True
    assert solves[1].has_invest_periods is False


def test_missing_scenario_raises(tmp_path):
    url = _build_db(str(tmp_path / "calib.sqlite"))
    with pytest.raises(FlexToolConfigError, match="no scenario 'no_such_scenario'"):
        read_scenario_solves(url, "no_such_scenario")


def test_an_emptied_solve_list_gives_the_sole_solve_as_a_run_does(tmp_path):
    """A higher alternative with an empty ``model.solves``: an empty array is no value, so the one solve is the model's.
    Before, the list was empty, and the net-load iteration found no invest solve."""
    url = new_db(str(tmp_path / "emptied.sqlite"), alternatives=[(ALT, ""), ("emptied", "")],
                 scenarios=[(SCENARIO, True, "")],
                 scenario_alternatives=[(SCENARIO, ALT, "emptied"), (SCENARIO, "emptied")],
                 entities=[("model", MODEL, None), ("solve", INVEST_SOLVE, None)],
                 parameter_values=[("model", MODEL, "solves", Array([INVEST_SOLVE]), ALT),
                                   ("model", MODEL, "solves", Array([]), "emptied"),
                                   ("solve", INVEST_SOLVE, "invest_periods", Array(["y2050"]), ALT)])
    config = SolveConfig.load(load_input(url, SCENARIO), logging.getLogger(__name__))
    assert list(config.model_solve.values()) == [[INVEST_SOLVE]]
    assert read_scenario_solves(url, SCENARIO) == [SolveInfo(INVEST_SOLVE, True)]
