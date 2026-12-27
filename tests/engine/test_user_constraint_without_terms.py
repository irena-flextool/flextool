"""A user constraint whose terms all vanish in a solve.

``wind_plant`` has no ``invest_method`` in these scenarios, so a user constraint whose only term is its
``constraint_invested_capacity_coeff`` has no variable in the solve: each of its rows would read
``0 sense constant``.

* When that cannot hold (0 >= 600, 0 = 3, 0 <= -1, or one period of a period-map constant at 5 with >=), the
  build stops with a configuration error naming the constraint, the solve and the period.
* When it always holds (0 >= 0, 0 <= 5), the constraint gets no row and one warning (W-0004) per run names it.  The
  fixture's other constraints, which have no coefficient in these scenarios, are left out without a warning.
* The outcome does not depend on other constraints: ``c_other`` (``coal_plant`` invested coefficient, a variable
  in every period) is added beside it in the parametrised twin.

Built from ``tests/fixtures/tests.json`` (never a checked-in ``.sqlite``).
"""
from __future__ import annotations

import logging
import re

import polars as pl
import pytest

from flextool import run_warnings

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64_map
from tests.engine._unit_db import b64, build, make_db, run

SINGLE = ["init", "west", "wind", "coal", "coal_invest", "battery", "battery_invest", "5weeks",
          "invest_solveSequence_5weeks", "invest_allYears_5weeks"]
CHAIN = ["init", "west", "wind", "coal", "coal_invest", "battery", "battery_invest", "5weeks",
         "invest_solveSequence_5weeks"]
SINGLE_SOLVE = "y2020_2035_5week"
FAMILIES = [f"process_constraint_{s}{p}" for s in ("equal", "less_than", "greater_than") for p in ("", "_period")]


def _coef(cns: list[str]) -> list:
    return b64({"index_type": "str", "index_name": "constraint", "data": [[cn, 1.0] for cn in cns]}, "map")


def _values(constraints: dict[str, tuple[str, object]], *, other: bool) -> tuple[list, list]:
    """The constraints ``{name: (sense, packed constant)}`` with wind_plant's invested coefficient; with *other* ``c_other``
    too."""
    entities = [["constraint", cn, None] for cn in constraints]
    values = [["unit", "wind_plant", "constraint_invested_capacity_coeff", _coef(list(constraints))]]
    for cn, (sense, constant) in constraints.items():
        values += [["constraint", cn, "sense", b64(sense, "str")], ["constraint", cn, "constant", constant]]
    if other:
        entities.append(["constraint", "c_other", None])
        values += [["constraint", "c_other", "sense", b64("greater_than", "str")],
                   ["constraint", "c_other", "constant", b64(0.0, "float")],
                   ["unit", "coal_plant", "constraint_invested_capacity_coeff", _coef(["c_other"])]]
    return entities, values


def _rows_of(pb, cn: str) -> int:
    total = 0
    for family in FAMILIES:
        for rec in pb.cstrs_named(family):
            if rec.name == family and rec.over is not None:
                total += rec.over.filter(pl.col("cn").cast(pl.Utf8) == cn).height
    return total


OTHER = pytest.mark.parametrize("other", [False, True], ids=["alone", "beside_other_constraint"])


@OTHER
def test_vanished_constraint_that_cannot_hold_is_an_error(tmp_path_factory, other):
    """One error with each constraint that cannot hold: 0 >= 600, 0 = 3 and 0 <= -1 in every period, and, beside the other
    constraint, a constant per period in p2030 only (0 >= 5; the periods with 0 are not named).  A constraint of the same
    model that holds is not named."""
    constraints = {"c_1": ("greater_than", b64(600.0, "float")), "c_2": ("equal", b64(3.0, "float")),
                   "c_3": ("less_than", b64(-1.0, "float"))}
    if other:
        constraints |= {"c_4": ("greater_than", b64_map({"p2020": 0.0, "p2025": 0.0, "p2030": 5.0, "p2035": 0.0})),
                        "c_5": ("less_than", b64(7.0, "float"))}
    entities, values = _values(constraints, other=other)
    url, scen = make_db(tmp_path_factory, alt="uc_gone", values=values, base_chain=SINGLE, entities=entities)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    text = str(err.value)
    assert f"'{SINGLE_SOLVE}'" in text, text
    named: dict[str, list[str]] = {}
    for cn, row in re.findall(r"(c_\w+) \((.*?)\)", text):
        named.setdefault(cn, []).append(row)
    want = {cn: [f"period {d}: {shown}" for d in ("p2020", "p2025", "p2030", "p2035")]
            for cn, shown in (("c_1", "0 >= 600"), ("c_2", "0 = 3"), ("c_3", "0 <= -1"))}
    assert named == want | ({"c_4": ["period p2030: 0 >= 5"]} if other else {}), text


@OTHER
def test_vanished_constraint_that_always_holds_warns_once_and_has_no_row(tmp_path_factory, caplog, other):
    """0 >= 0 and 0 <= 5 in the chain of solves."""
    entities, values = _values({"c_1": ("greater_than", b64(0.0, "float")), "c_2": ("less_than", b64(5.0, "float"))}, other=other)
    url, scen = make_db(tmp_path_factory, alt="uc_idle", values=values, base_chain=CHAIN, entities=entities)
    caplog.set_level(logging.DEBUG, logger=run_warnings.LOGGER_NAME)
    steps = run(tmp_path_factory, url, scen)
    records = [r for r in caplog.records if r.name == run_warnings.LOGGER_NAME]
    lines = [r.getMessage() for r in records if r.levelno == logging.WARNING and "W-0004" in r.getMessage()]
    assert len(steps) > 1
    # One coded line in the run (each constraint once per run, however many solves leave it without variables).
    assert len(lines) == 1, lines
    assert lines[0].startswith("Warning: user constraint has no variable in solve '"), lines
    # The fixture's other constraints are idle too, but none of them has a coefficient in this scenario: the line
    # counts these two only, the debug log names them and gives the rows of each once.
    assert lines[0].endswith("'; left out (2 cases, e.g. 'c_1') [W-0004]"), lines
    debug = [r.getMessage() for r in records if r.levelno == logging.DEBUG and r.getMessage().startswith("W-0004 ")]
    assert [m.split(": ")[-1] for m in debug if m.startswith("W-0004 all cases")] == ["c_1; c_2"], debug
    assert [m.split(": period ")[0] for m in debug if not m.startswith("W-0004 all cases")] == ["W-0004 c_1", "W-0004 c_2"], debug
    for step in steps.values():
        pb = build(step.flex_data)
        assert _rows_of(pb, "c_1") == _rows_of(pb, "c_2") == 0
        assert (_rows_of(pb, "c_other") > 0) == other
