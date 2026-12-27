"""An ``override_provider`` value of ``handoff/divest_cumulative`` shadows the cascade's own handoff
(``docs/dev/inject_between_solves.md``: "a non-empty override shadows the cascade-produced handoff for that key"):
every sub-solve reads ``p_entity_divested`` = the override, on a solve declared in the database and on
the nested and rolling sub-solves (``invest_5weeks_<period>``, ``storage_fullYear_6h_<period>``,
``dispatch_fullYear_roll_roll_<n>``, which skip the per-solve passes).  Before, the loader read the
override and then the handoff overlay replaced it with the predecessor's in-memory ``divest_cumulative``.

Database: ``tests/fixtures/tests.json``.  Sequence: the scenario ``multi_year`` (solves ``y2020_5week`` …
``y2035_5week``) with coal_plant retiring (the ``retire_built_chain`` case of ``tools/lp_snapshot``:
``invest_retire_period_total``, lifetime 10, ``reinvest_choice``, ``retire_max_period`` 200, ``retire_max_total`` 500,
``retire_min_period`` 50 in p2035, ``net_salvage_value`` 100), so the solves hand a ``divest_cumulative`` on.  Nested: the scenario ``multi_fullYear_battery_nested_multi_invest`` (an investment
sub-solve per period, its storage sub-solve, the dispatch rolls under it).
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.preprocess import _provider_keys as K
from tests.db_utils import scenario_chain
from tests.engine._unit_db import BASE_FIXTURE_JSON, FULLYEAR_DAY_ROLLS, b64, make_db

pytestmark = pytest.mark.solver

OVERRIDE = 123.0
PERIODS = ["p2020", "p2025", "p2030", "p2035"]


def _per(values: dict[str, float]) -> list:
    return b64({"index_type": "str", "index_name": "period", "data": [[p, values.get(p, 0.0)] for p in PERIODS]},
               "map")


RETIRING = [["unit", "coal_plant", "lifetime_method", b64("reinvest_choice", "str")],
            ["unit", "coal_plant", "invest_method", b64("invest_retire_period_total", "str")],
            ["unit", "coal_plant", "lifetime_technical", b64(10.0, "float")],
            ["unit", "coal_plant", "retire_max_period", _per(dict.fromkeys(PERIODS, 200.0))],
            ["unit", "coal_plant", "retire_max_total", b64(500.0, "float")],
            ["unit", "coal_plant", "retire_min_period", _per({"p2035": 50.0})],
            ["unit", "coal_plant", "net_salvage_value", b64(100.0, "float")]]


def _run(tmp_path_factory, alt: str, chain: list[str], values: list) -> dict:
    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=chain)
    calls: list[int] = []

    def override() -> dict[str, pl.DataFrame]:
        calls.append(len(calls))
        return {K.HANDOFF_DIVEST_CUMULATIVE: pl.DataFrame({"entity": ["coal_plant"], "value": [OVERRIDE]})}

    steps = run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"{alt}_w"), keep_solutions=True,
                              override_provider=override)
    assert len(calls) == len(steps) >= 2
    # Every sub-solve, the first one too (a rolling or nested first sub-solve skips the per-solve passes and
    # continues no handoff).
    return steps


def _divested(step) -> dict[str, float]:
    p = step.flex_data.p_entity_divested
    return {} if p is None else {str(e): float(v) for e, v in p.frame.select("e", "value").iter_rows()}


def test_divest_override_reaches_the_later_solves_of_a_sequence(tmp_path_factory) -> None:
    steps = _run(tmp_path_factory, "divest_override_seq", scenario_chain(BASE_FIXTURE_JSON, "multi_year"), RETIRING)
    names = list(steps)
    assert names == ["y2020_5week", "y2025_5week", "y2030_5week", "y2035_5week"]
    for name in names:
        assert _divested(steps[name]) == {"coal_plant": OVERRIDE}, name


def test_divest_override_reaches_the_nested_and_rolling_sub_solves(tmp_path_factory) -> None:
    steps = _run(tmp_path_factory, "divest_override_nested",
                 scenario_chain(BASE_FIXTURE_JSON, "multi_fullYear_battery_nested_multi_invest"), FULLYEAR_DAY_ROLLS)
    names = list(steps)
    # Per period an investment solve, its storage solve and three rolls of 24 h in the period's 72 h.
    assert [sum(name.startswith(level) for name in names) for level in ("invest", "storage", "dispatch")] == [4, 4, 12], names
    assert names[:3] == ["invest_5weeks_p2020", "storage_fullYear_6h_p2020", "dispatch_fullYear_roll_roll_0"], names
    for name in names:
        assert _divested(steps[name]) == {"coal_plant": OVERRIDE}, name
