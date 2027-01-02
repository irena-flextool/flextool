"""The maps of the time structure are read by the position of their level: any index name gives the results of the usual one.

``timeset.timeset_duration``, ``timeline.timestep_duration`` and ``solve.period_timeset`` have one level each, so their
index name is the user's free text.  Until 4.10.0 the readers knew ``t``, ``x``, ``step`` and ``timestep`` (or ``period``
and ``x``); with any other name they found no timeset blocks, without a message.  The case: one day with forecasts only
(``2_day_stochastic_dispatch``), where the solve realizes nothing, so its tables per period are empty
(``docs/results.md``).  Without the blocks they had a row for period1.
"""
from __future__ import annotations

import base64
import json

import polars as pl
import pytest

from tests.db_utils import b64, new_db
from tests.engine._unit_db import FLEXTOOL_ROOT, write_run_outputs

FIXTURE = FLEXTOOL_ROOT / "tests" / "fixtures" / "stochastics.json"
SCENARIO = "2_day_stochastic_dispatch"
MAPS = ("timeset_duration", "timestep_duration", "period_timeset")


def _tables(tmp_path_factory, index_names: dict[str, str]) -> dict[str, pl.DataFrame]:
    """The result tables of the scenario with these index names of the maps ``{parameter: name}``."""
    from flextool.engine import run_chain_from_db

    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    named = set()
    for row in data["parameter_values"]:
        if row[2] in index_names:
            value = json.loads(base64.b64decode(row[3][0]))
            row[3] = b64({**value, "index_name": index_names[row[2]]}, "map")
            named.add(row[2])
    assert named == set(index_names)
    url = new_db(tmp_path_factory.mktemp("db") / "names.sqlite", data)
    work = tmp_path_factory.mktemp("work")
    steps = run_chain_from_db(url, SCENARIO, work_folder=work, keep_solutions=True)
    folder = write_run_outputs(steps, work, SCENARIO, tmp_path_factory.mktemp("out"))
    return {path.name: pl.read_parquet(path) for path in folder.glob("*.parquet")}


@pytest.fixture(scope="module")
def usual(tmp_path_factory) -> dict[str, pl.DataFrame]:
    return _tables(tmp_path_factory, {"timeset_duration": "time", "timestep_duration": "time", "period_timeset": "period"})


def test_a_solve_that_realizes_nothing_has_no_period_rows(usual) -> None:
    assert usual["CO2_d.parquet"].height == 0


@pytest.mark.parametrize("parameter", MAPS)
def test_any_index_name_gives_the_same_tables(tmp_path_factory, usual, parameter) -> None:
    tables = _tables(tmp_path_factory, {parameter: "t_start"})
    assert tables.keys() == usual.keys()
    assert [name for name in sorted(usual) if not tables[name].equals(usual[name])] == []
