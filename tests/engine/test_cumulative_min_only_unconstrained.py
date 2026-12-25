"""A ``cumulative_limits`` entity whose ``cumulative_max_capacity`` is ``inf`` (only ``cumulative_min_capacity``
limits it) can invest up to the unconstrained bound: the variable is not pinned to 0, nor to ``inf``.

The per-(entity, period) ceiling on invested units, ``p_entity_max_units``, is the cumulative maximum itself where it
is finite; ``inf`` reads as ``existing + max_flow_for_unconstrained_variables``, as under a method without limits.
Two readers compute it: ``p_entity_max_units_from_source`` (``flextool/engine/preprocess/params/_derived/
_invest_sets.py``) and, for the synthetic sub-solves of a nested investment, ``_chain_params.
_compute_p_entity_capacity_max_chain``.  A missing maximum is an input error (``test_input_sanity_checks.py``).

By hand: ``wind_plant`` of ``tests.json`` has 1000 MW existing and the default unit size 1000 MW, so with the default
bound of 1,000,000 MW the ceiling is (1000 + 1,000,000) / 1000 = 1001 units.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

import polars as pl

from flextool.engine.preprocess.emit import _chain_params as cp
from flextool.engine.preprocess.params import _derived as dp
from flextool.engine.input._spinedb_reader import SpineDbReader

FLEXTOOL_ROOT = Path(__file__).resolve().parents[2]
TESTS_DIR = FLEXTOOL_ROOT / "tests"
BASE_FIXTURE_JSON = TESTS_DIR / "fixtures" / "tests.json"

# From tests.json / test_max_flow_unconstrained_override.py: wind_plant has existing = 1000 and
# the default unitsize (1000.0).
WIND_EXISTING = 1000.0
UNITSIZE = dp.UNITSIZE_DEFAULT  # 1000.0
MIN_CAPACITY = 1200.0  # above existing, so it is a real floor
ACTIVE_SOLVE = "invest_1year_5weeks"  # invest_periods == ['p2020']
INVEST_PERIOD = "p2020"

_OVERRIDE_ALT = "cum_min_only_override"
_SCENARIO = "cum_min_only_test"
# Same chain as test_max_flow_unconstrained_override.py (known-good entity/solve activation),
# with our override appended as the highest-priority layer.
_CHAIN = [
    "init", "west", "coal", "coal_invest", "wind", "wind_invest",
    "fullYear", "5weeks", "5weeks_only_invest", _OVERRIDE_ALT,
]


def _b64_float(x: float) -> list:
    return [base64.b64encode(json.dumps(x).encode()).decode(), "float"]


def _b64_str(x: str) -> list:
    return [base64.b64encode(json.dumps(x).encode()).decode(), "str"]


@pytest.fixture(scope="module")
def min_only_source(tmp_path_factory: pytest.TempPathFactory) -> SpineDbReader:
    """``tests.json`` + an override alternative: ``wind_plant`` becomes a ``cumulative_limits``
    entity with ``cumulative_min_capacity`` and the maximum ``inf``."""
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))
    from db_utils import json_to_db  # noqa: E402

    data = json.loads(BASE_FIXTURE_JSON.read_text())
    data["alternatives"].append([_OVERRIDE_ALT, ""])
    data["parameter_values"].append([
        "unit", "wind_plant", "invest_method", _b64_str("cumulative_limits"), _OVERRIDE_ALT,
    ])
    data["parameter_values"].append([
        "unit", "wind_plant", "cumulative_min_capacity", _b64_float(MIN_CAPACITY), _OVERRIDE_ALT,
    ])
    data["parameter_values"].append([
        "unit", "wind_plant", "cumulative_max_capacity", _b64_float(float("inf")), _OVERRIDE_ALT,
    ])
    data["scenarios"].append([_SCENARIO, False, ""])
    for alt, before in zip(_CHAIN, _CHAIN[1:] + [None]):
        data["scenario_alternatives"].append([_SCENARIO, alt, before])

    work = tmp_path_factory.mktemp("cum_min_only_db")
    json_path = work / "cum_min_only.json"
    json_path.write_text(json.dumps(data))
    db_path = work / "cum_min_only.sqlite"
    url = json_to_db(json_path, db_path)
    return SpineDbReader(url, _SCENARIO)


def test_an_infinite_cumulative_maximum_is_the_unconstrained_ceiling(min_only_source: SpineDbReader) -> None:
    ed_invest = dp.ed_invest_set_from_source(min_only_source, ACTIVE_SOLVE)
    assert ed_invest is not None
    assert ("wind_plant", INVEST_PERIOD) in set(ed_invest.iter_rows())
    pmu = dp.p_entity_max_units_from_source(
        min_only_source, ed_invest, active_solve=ACTIVE_SOLVE,
        workdir=None, provider=None,
    )
    assert pmu is not None
    ceiling_by_e = {(e, d): v for e, d, v in pmu.frame.iter_rows()}
    assert ceiling_by_e[("wind_plant", INVEST_PERIOD)] == pytest.approx(1001.0)


class _FakeProvider:
    """Minimal stand-in for ``FlexDataProvider.get`` keyed by ``_provider_key``."""

    def __init__(self, frames: dict) -> None:
        self._frames = frames

    def get(self, key: str) -> pl.DataFrame | None:
        return self._frames.get(key)


def test_the_chain_reader_gives_the_same_ceiling() -> None:
    """``_compute_p_entity_capacity_max_chain`` with an in-memory fake Provider (every read goes through
    ``provider.get``), so independent of the database above."""
    input_dir = Path("input")
    solve_data_dir = Path("solve_data")

    def k(path: Path) -> str:
        return cp._provider_key(path)

    frames = {
        k(input_dir / "entity.csv"): pl.DataFrame({"e": ["wind_plant"]}),
        k(solve_data_dir / "period_set.csv"): pl.DataFrame({"d": [INVEST_PERIOD]}),
        k(solve_data_dir / "period_in_use_set.csv"): pl.DataFrame({"d": [INVEST_PERIOD]}),
        k(solve_data_dir / "p_entity_all_existing.csv"): pl.DataFrame(
            {"e": ["wind_plant"], "d": [INVEST_PERIOD], "v": [WIND_EXISTING]}
        ),
        k(solve_data_dir / "ed_cumulative_max_capacity.csv"): pl.DataFrame(
            {"e": ["wind_plant"], "d": [INVEST_PERIOD], "v": [float("inf")]}
        ),
        k(solve_data_dir / "p_entity_unitsize.csv"): pl.DataFrame(
            {"e": ["wind_plant"], "v": [UNITSIZE]}
        ),
        k(solve_data_dir / "ed_invest_cumulative.csv"): pl.DataFrame(
            {"e": ["wind_plant"], "d": [INVEST_PERIOD]}
        ),
    }
    mu_rows = cp._compute_p_entity_capacity_max_chain(input_dir, solve_data_dir, provider=_FakeProvider(frames))
    mu_by_ed = {(e, d): v for e, d, v in mu_rows}
    assert mu_by_ed[("wind_plant", INVEST_PERIOD)] == pytest.approx(1001.0)
