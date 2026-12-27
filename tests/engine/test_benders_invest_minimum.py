"""Item 286: an entity investment or retirement floor under Benders decomposition.

Fixture ``lh2_three_region.json``, chain ``lh2_three_region_invest``: ``lh2_invest`` (one period y2030,
decomposition benders over the three ``benders_regional`` groups region_A / region_B / region_C), then the
monolithic ``lh2_dispatch`` of y2030.  wind_A lives in region_A (its node elec_A).  Each region subproblem
holds only its own entities' capacity columns, so the floor of wind_A belongs to region_A alone: in region_B and
region_C it has nothing to bound (before the fix it was emitted there as ``0 >= floor``, infeasible).

Oracles are relational: the Benders solve meets the floor and its objective equals the same solve without
decomposition (``decomposition none``) within the Benders convergence gap.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64_map
from tests.engine._unit_db import FLEXTOOL_ROOT, RunCache, b64, make_db, utf8

LH2_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "lh2_three_region.json"
BASE_CHAIN = ["lh2_three_region", "lh2_three_region_invest"]
WIND = "wind_A"
MONOLITH = [["solve", "lh2_invest", "decomposition", b64("none", "str")]]

_RUNS = RunCache()


def _invested(step, entity: str) -> float:
    cohorts = step.handoff.realized_cohort
    rows = cohorts.filter((pl.col("entity").cast(pl.Utf8) == entity) & (pl.col("kind").cast(pl.Utf8) == "invest"))
    return float(rows["size"].sum())


def _existing(steps: dict, entity: str) -> dict[str, float]:
    dispatch = next(s for name, s in steps.items() if "lh2_dispatch" in name)
    capacity = utf8(dispatch.flex_data.p_entity_all_existing.frame).filter(pl.col("e") == entity)
    return dict(zip(capacity["d"], capacity["value"]))


#: wind_A with no existing capacity and an invest_cost of 1e7 CUR/kW: one MW costs about 7e8 CUR a year (5 % over 25
#: years), far above what it can earn (at most every hour at the 8000 CUR/MWh shortage penalty times its ~0.4
#: capacity factor, about 3e7 CUR a year), so without a floor it builds nothing and with invest_min_period 100 MW in
#: y2030 it builds exactly the 100 MW.
INVEST_FLOOR = [["unit", WIND, "existing", b64(0.0, "float")],
                ["unit", WIND, "invest_method", b64("invest_period", "str")],
                ["unit", WIND, "invest_cost", b64(1.0e7, "float")],
                ["unit", WIND, "invest_max_period", b64_map({"y2030": 1000.0})],
                ["unit", WIND, "invest_min_period", b64_map({"y2030": 100.0})]]


#: wind_B keeps its 800 MW of existing capacity and may retire up to all of it in y2030 (retire_period), at least
#: 80 MW (retire_min_period).  A retirement saves nothing here (no fixed cost, no salvage) and loses energy worth up
#: to the shortage penalty, so the solve retires exactly the 80 MW and the dispatch solve starts from 720 MW.
RETIRE_FLOOR = [["unit", "wind_B", "invest_method", b64("retire_period", "str")],
                ["unit", "wind_B", "retire_max_period", b64_map({"y2030": 800.0})],
                ["unit", "wind_B", "retire_min_period", b64_map({"y2030": 80.0})]]


@pytest.mark.solver
def test_a_minimum_of_one_region_leaves_the_other_regions_feasible(tmp_path_factory) -> None:
    """The floor row of wind_A's investment is in region_A only and that of wind_B's retirement in region_B only, so
    region_C solves and each region builds or retires for its own floor: the Benders solve builds the 100 MW and retires the
    80 MW (what the dispatch solve starts from), as the solve without decomposition, and its objective equals that one
    within the Benders tolerance."""
    runs = [_RUNS.get(tmp_path_factory, alt=alt, values=INVEST_FLOOR + RETIRE_FLOOR + more, base_chain=BASE_CHAIN,
                      fixture_json=LH2_JSON)[0] for alt, more in (("r286_floors", []), ("r286_floors_mono", MONOLITH))]
    benders, monolith = (next(s for name, s in steps.items() if "lh2_invest" in name) for steps in runs)
    assert benders.is_benders and not monolith.is_benders
    for steps, step in zip(runs, (benders, monolith)):
        assert _invested(step, WIND) == pytest.approx(100.0, rel=1e-6)
        assert _existing(steps, WIND) == pytest.approx({"y2030": 100.0}, rel=1e-6)
        assert _existing(steps, "wind_B") == pytest.approx({"y2030": 720.0}, rel=1e-9)
    # The Benders objective is its upper bound, a feasible plan: not below the monolithic optimum.
    assert monolith.obj * (1.0 - 1e-9) <= benders.obj <= monolith.obj + benders.benders_tol * abs(monolith.obj)


@pytest.mark.solver
def test_a_group_invest_minimum_straddling_regions_is_refused(tmp_path_factory) -> None:
    """A group invest_min_period over wind_A (region_A) and wind_B (region_B) cannot be split between the region
    subproblems (each would have to build the whole minimum from its own members): split refuses it."""
    values = [["group", "wind_AB", "invest_method", b64("invest_period", "str")],
              ["group", "wind_AB", "invest_min_period", b64_map({"y2030": 100.0})],
              ["group", "wind_AB", "invest_max_period", b64(float("inf"), "float")],  # no limit
              ["unit", "wind_B", "invest_method", b64("invest_period", "str")],
              ["unit", WIND, "invest_method", b64("invest_period", "str")],
              # the units' own maxima: 0, as a missing one was
              ["unit", "wind_B", "invest_max_period", b64(0.0, "float")],
              ["unit", WIND, "invest_max_period", b64(0.0, "float")]]
    entities = [["group", "wind_AB", None], ["group__unit", ["wind_AB", WIND], None],
                ["group__unit", ["wind_AB", "wind_B"], None]]
    url, scen = make_db(tmp_path_factory, alt="r286_group", values=values, base_chain=BASE_CHAIN,
                        entities=entities, fixture_json=LH2_JSON)
    from flextool.engine import run_chain_from_db

    with pytest.raises(FlexToolConfigError, match=r"investment limit group 'wind_AB' has entities in regions "
                                           r"region_A, region_B"):
        run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp("r286_group_w"))


def _run_with(tmp_path_factory, alt: str, values: list, entities: list):
    from flextool.engine import run_chain_from_db

    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=BASE_CHAIN, entities=entities,
                        fixture_json=LH2_JSON)
    return run_chain_from_db(url, scen, work_folder=tmp_path_factory.mktemp(f"{alt}_w"))


_WIND_AB = [["group", "wind_AB", None], ["group__unit", ["wind_AB", WIND], None],
            ["group__unit", ["wind_AB", "wind_B"], None]]
#: The units' own maxima: 0, as a missing one was.
_NO_WIND = [["unit", u, param, value] for u in (WIND, "wind_B")
            for param, value in (("invest_method", b64("invest_total", "str")), ("invest_max_total", b64(0.0, "float")))]


@pytest.mark.solver
def test_a_straddling_group_without_a_limit_to_split_is_not_refused(tmp_path_factory) -> None:
    """Two groups over wind_A (region_A) and wind_B (region_B): wind_AB with ``invest_method`` and no binding limit
    (``invest_max_total`` inf, the value its method needs) makes no limit row, and a maximum of 0, that of wind_none, splits
    exactly.  Split refuses neither: the Benders solve runs."""
    values = [*(["group", g, "invest_method", b64("invest_total", "str")] for g in ("wind_AB", "wind_none")),
              ["group", "wind_AB", "invest_max_total", b64(float("inf"), "float")],
              ["group", "wind_none", "invest_max_total", b64(0.0, "float")], *_NO_WIND]
    steps = _run_with(tmp_path_factory, "straddling_split", values, _WIND_AB + [
        ["group", "wind_none", None], *(["group__unit", ["wind_none", u], None] for u in (WIND, "wind_B"))])
    assert any(s.is_benders for s in steps.values())


@pytest.mark.solver
def test_a_group_invest_maximum_straddling_regions_is_refused_as_a_maximum(tmp_path_factory) -> None:
    """A straddling group with only a maximum is refused too (each region could use the whole maximum), with a message that
    names it a maximum."""
    values = [["group", "wind_AB", "invest_method", b64("invest_total", "str")],
              ["group", "wind_AB", "invest_max_total", b64(50.0, "float")], *_NO_WIND]
    with pytest.raises(FlexToolConfigError, match=r"investment maximum group 'wind_AB' has entities in regions region_A, "
                                           r"region_B.*each region could use all of a group's maximum"):
        _run_with(tmp_path_factory, "m2_max", values, _WIND_AB)


@pytest.mark.solver
@pytest.mark.parametrize("what", ["flow_limit", "user_constraint"])
def test_a_flow_limit_or_user_constraint_on_a_cross_region_pipe_is_refused(what, tmp_path_factory) -> None:
    """Review m9: pipe_AB (lh2_A in region_A to lh2_B in region_B) becomes half-flows in each region, which no flow
    limit and no user constraint sees: refused instead of silently dropped."""
    if what == "flow_limit":
        entities = [["flowGroup", "pipes", None], ["flowGroup__connection__node", ["pipes", "pipe_AB", "lh2_B"], None]]
        values = [["flowGroup", "pipes", "max_instant_flow", b64(1.0e6, "float")]]
        match = r"flowGroup 'pipes' \(connection 'pipe_AB'\)"
    else:
        entities = [["constraint", "pipe_cap", None], ["connection__node", ["pipe_AB", "lh2_B"], None]]
        values = [["constraint", "pipe_cap", "sense", b64("less_than", "str")],
                  ["constraint", "pipe_cap", "constant", b64(1.0e6, "float")],
                  ["connection__node", ["pipe_AB", "lh2_B"], "constraint_flow_coeff",
                   b64({"index_type": "str", "index_name": "constraint", "data": [["pipe_cap", 1.0]]}, "map")]]
        match = r"user constraint 'pipe_cap' \(connection 'pipe_AB'\)"
    with pytest.raises(Exception, match=match):
        _run_with(tmp_path_factory, f"m9_{what}", values, entities)
