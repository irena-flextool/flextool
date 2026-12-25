"""The weekly rolling solve ``1week_rolling`` of ``tests/fixtures/stochastics.json`` and the packed maps that the tests
of parameter shapes give it, with the nested investment chain of ``tests/fixtures/tests.json`` they use beside it.

``1week_rolling``: one period ``period1`` of 168 one-hour steps in a rolling window of 96 h.  The fixture's jump of 24 h
gives seven rolls.  :data:`THREE_ROLLS` makes it 72 h: rolls t0001-t0096, t0073-t0168 and t0145-t0168, whose first steps
are analysis times of the fixture's forecasts; as with seven, the last roll has its jump only (no look-ahead).
Scenario ``1_week_rolling_wind`` (:data:`ROLL_CHAIN`) has the forecasts :data:`BRANCHES`, of which ``realized`` takes the
jump; :func:`deterministic_rolling_json` has none.
"""
from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from tests.engine._unit_db import RunCache, b64, utf8

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
STOCHASTICS_JSON = FIXTURES / "stochastics.json"
TESTS_JSON = FIXTURES / "tests.json"

ROLL_CHAIN = ["init", "base", "system", "1week_rolling"]
PERIOD = "period1"
BRANCHES = ("realized", "upper", "lower", "mid")
BRANCH_PERIODS = tuple(f"{PERIOD}_{b}" for b in BRANCHES)
T168 = [f"t{i:04d}" for i in range(1, 169)]
#: Every analysis time of the fixture's forecasts -> the steps a stochastic-time map gives from there on.
ANALYSIS_TIMES = {f"t{s:04d}": T168[s - 1:] for s in range(1, 169, 24)}
THREE_ROLLS = ["solve", "1week_rolling", "rolling_solve_jump", b64(72.0, "float")]
SINGLE_SOLVE = ["solve", "1week_rolling", "solve_mode", b64("single_solve", "str")]
#: Entity rows that put ``coal_plant`` / ``demand_node`` in the group with ``include_stochastics``.
STOCH_UNIT = [["group__unit", ["add_stochastics", "coal_plant"], None]]
STOCH_NODE = [["group__node", ["add_stochastics", "demand_node"], None]]

#: The nested investment ``invest_5weeks``: a sub-solve ``invest_5weeks_<p>`` per period.
NESTED_CHAIN = ["init", "west", "coal", "coal_invest", "wind", "battery", "5weeks", "invest_solveSequence_5weeks",
                "invest_allYears_5weeks", "invest_oneYear4Times_5weeks", "invest_twoYears4Times_5weeks"]
NESTED_PERIODS = ["p2020", "p2025", "p2030", "p2035"]
NO_CHILD_SOLVES = ["solve", "invest_5weeks", "contains_solves", b64({"value_type": "str", "data": []}, "array")]


# ---------------------------------------------------------------------------
# Packed values


def scalar(v: float) -> list:
    return b64(float(v), "float")


def _level(data: list, index_name: str | None) -> dict:
    m: dict = {"type": "map", "index_type": "str", "data": data}
    if index_name is not None:
        m["index_name"] = index_name
    return m


def pmap(values: dict, index_name: str | None = "period") -> list:
    """1-D map (``index_name=None``: Spine's silent ``x`` index)."""
    return b64(_level([[k, v] for k, v in values.items()], index_name), "map")


def tmap(tv: dict) -> list:
    return pmap(tv, index_name="time")


def ptmap(per: dict) -> list:
    """2-D map period -> time -> value."""
    return b64(_level([[d, _level([[t, v] for t, v in tv.items()], "time")] for d, tv in per.items()], "period"), "map")


def stoch_map(branch_values: dict, analysis_times: dict, *, labelled: bool) -> list:
    """3-D stochastic-time map branch -> analysis time -> time -> value (constant per branch).

    ``analysis_times`` maps each analysis time to its timesteps.  ``labelled``: index names
    ``branch / analysis_time / time`` (as ``docs/how_to/stochastics.md`` names them); otherwise Spine's silent ``x``.
    """
    def name(label: str) -> str | None:
        return label if labelled else None
    return b64(_level([
        [b, _level([[at, _level([[t, v] for t in ts], name("time"))] for at, ts in analysis_times.items()],
                   name("analysis_time"))]
        for b, v in branch_values.items()], name("branch")), "map")


# ---------------------------------------------------------------------------
# Databases and runs


def scenario_chain(fixture_json: Path, scenario: str) -> list[str]:
    """The alternatives of *scenario* in their order."""
    data = json.loads(fixture_json.read_text(encoding="utf-8"))
    rows = [r for r in data["scenario_alternatives"] if r[0] == scenario]
    nxt = {a: b for _, a, b in rows}
    alt = next(a for a in nxt if a not in set(nxt.values()))
    chain = []
    while alt is not None:
        chain.append(alt)
        alt = nxt.get(alt)
    return chain


def deterministic_rolling_json(tmp_path_factory) -> Path:
    """``stochastics.json`` without its stochastic data, plus the connection ``link`` (gas_market -> coal_market);
    written once per session (one path, so that :class:`RunCache` recognises the model)."""
    path = tmp_path_factory.getbasetemp() / "deterministic_week.json"
    if path.exists():
        return path
    data = json.loads(STOCHASTICS_JSON.read_text(encoding="utf-8"))
    data["parameter_values"] = [
        pv for pv in data["parameter_values"]
        if pv[2] not in ("stochastic_branches", "include_stochastics")
        and not (pv[0] == "profile" and pv[1] == "wind" and pv[4] in ("1week_rolling", "2day"))]
    data["entities"] += [["connection", "link", None],
                         ["connection__node__node", ["link", "gas_market", "coal_market"], None]]
    data["entity_alternatives"].append(["connection", ["link"], "1week_rolling", True])
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def run_deterministic(runs: RunCache, tmp_path_factory, values: list, *, single: bool = False,
                      entities: list | None = None, **run_kwargs) -> dict:
    """The steps of :func:`deterministic_rolling_json` with *values*, solved once per *runs*: its rolls, or with
    *single* the same week as one solve."""
    steps, _work_folder, _scenario = runs.get(
        tmp_path_factory, alt="week", values=values + ([SINGLE_SOLVE] if single else []), base_chain=ROLL_CHAIN,
        entities=entities, fixture_json=deterministic_rolling_json(tmp_path_factory), **run_kwargs)
    assert steps and all(step.solution is not None for step in steps.values())
    return steps


# ---------------------------------------------------------------------------
# Frames


def frame(x) -> pl.DataFrame:
    """The Utf8 frame of a Param or a frame."""
    assert x is not None, "parameter is None"
    f = getattr(x, "frame", x)
    if isinstance(f, pl.LazyFrame):
        f = f.collect()
    return utf8(f)


def canon(x) -> pl.DataFrame:
    """:func:`frame`, sorted by all its columns."""
    f = frame(x)
    return f.sort(f.columns)


def value_set(x, **keys) -> set[float]:
    """The values of the rows with *keys*, rounded to 9 decimals."""
    f = frame(x)
    for col, val in keys.items():
        f = f.filter(pl.col(col) == val)
    return {round(float(v), 9) for v in f["value"]}
