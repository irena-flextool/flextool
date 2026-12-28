"""Group limits follow their method / flag (#69).

The capacity margin, inertia and non-synchronous rows are built for

    groupCapacityMargin = groups with capacity_margin_method = absolute
    groupInertia        = groups with has_inertia = yes
    groupNonSync        = groups with has_non_synchronous = yes

and nowhere else.  A flagged group needs its limit (an input error, ``test_input_sanity_checks.py``); 0 is a value
(capacity margin: capacity covers the peak net load; non-synchronous: no non-synchronous infeed without the
penalised slack; inertia: no requirement), with a warning in the log (W-0112).

Before the fix the sets were derived from the limit values when no group had the method / flag: a scalar limit
(and, for inertia and non-synchronous, a period map) built its constraint without the method or flag on every
solve type.

The groups stand side by side on one node, each switched in its own way (:data:`GROUPS`); a second model has only groups
without any switch.  Both are solved as

- ``single``: ``tests/fixtures/tests.json`` init / west / coal / wind, one investment solve of two periods of 12 h, every
  limit a period map;
- ``roll``: the same as a rolling dispatch, a roll per period (no capacity margin: ``test_capacity_margin_invest_periods``),
  constants next to maps;
- ``stoch``: ``stochastics.json`` ``2_day_stochastic_dispatch`` (branch periods, dispatch), every limit a constant.
"""
from __future__ import annotations

import pytest

from tests._support.coded_warnings import capture_coded
from tests.db_utils import FIXTURES, b64_map, scenario_chain
from tests.engine._lp_rows import assert_same_lp, lp_by_name
from tests.engine._unit_db import RunCache, b64, utf8

pytestmark = pytest.mark.solver

_RUNS = RunCache()
SOLVE = "y2020_2day_dispatch"
STOCHASTICS_JSON = FIXTURES / "stochastics.json"
PERIODS = ["p2020", "p2025"]
_TWO_PERIODS = [["timeset", "2day", "timeset_duration", b64_map({"t0001": 12.0}, None)],
                ["solve", SOLVE, "period_timeset", b64_map({d: "2day" for d in PERIODS})],
                ["solve", SOLVE, "realized_periods", b64(PERIODS)],
                ["solve", SOLVE, "years_represented", b64_map({d: 5.0 for d in PERIODS})]]
_INVEST = [["solve", SOLVE, name, b64(PERIODS)] for name in ("invest_periods", "realized_invest_periods")]
_ROLLS = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_horizon", b64(12.0)],
          ["solve", SOLVE, "rolling_solve_jump", b64(12.0)]]
_CHAIN = ["init", "west", "coal", "wind"]
#: vehicle -> (options of the run, node of the groups, periods of a period map, values of the solve, solves).  coal_plant
#: gives inertia and wind_plant is non-synchronous.
VEHICLES = {
    "single": (dict(base_chain=_CHAIN), "west", PERIODS, _TWO_PERIODS + _INVEST, 1),
    "roll": (dict(base_chain=_CHAIN), "west", PERIODS, _TWO_PERIODS + _ROLLS, 2),
    "stoch": (dict(base_chain=scenario_chain(STOCHASTICS_JSON, "2_day_stochastic_dispatch"),
                   fixture_json=STOCHASTICS_JSON), "demand_node", ["period1"], [], 1),
}
#: Demand of the groups' node in the first 12 h (tests.json) and in every hour (stochastics.json).
DEMAND = {"west": [589.0, 537.0, 506.0, 482.0, 472.0, 454.0, 423.0, 438.0, 474.0, 518.0, 538.0, 558.0],
          "demand_node": [3000.0] * 48}

ROWS = {"capacity_margin_absolute": "capacityMargin", "inertia_limit": "inertia_constraint",
        "non_synchronous_limit": "non_sync_constraint"}
SLACKS = ("vq_capacity_margin", "vq_inertia", "vq_non_synchronous")
SETS = {"capacity_margin_absolute": "groupCapacityMargin", "inertia_limit": "groupInertia",
        "non_synchronous_limit": "groupNonSync"}

ON = {"capacity_margin_method": "absolute", "has_inertia": "yes", "has_non_synchronous": "yes"}
OFF = {"capacity_margin_method": "none", "has_inertia": "no", "has_non_synchronous": "no"}
LIMITS = {"capacity_margin_absolute": 100.0, "inertia_limit": 200.0, "non_synchronous_limit": 0.5}
#: The same per period, a tuple with the value of each.
MAPS = {"capacity_margin_absolute": (100.0, 300.0), "inertia_limit": (150.0, 250.0), "non_synchronous_limit": (0.4, 0.3)}
#: group -> its switches and limits.
GROUPS = {
    "on": {**ON, **LIMITS},
    "on_map": {**ON, **MAPS},
    "zero": {**ON, **dict.fromkeys(LIMITS, 0.0)},
    "zero_in_a_period": {**ON, "capacity_margin_absolute": (0.0, 100.0), "inertia_limit": (0.0, 200.0),
                         "non_synchronous_limit": float("inf")},
    "margin_only": {"capacity_margin_method": "absolute", **LIMITS},
    "inertia_only": {"has_inertia": "yes", **LIMITS},
    "off": {**OFF, **LIMITS},
    "unset": LIMITS,
    "unset_zero": {**dict.fromkeys(LIMITS, 0.0), "capacity_margin_relative": 0.0},
}
WITHOUT_SWITCHES = {"unset": LIMITS, "unset_map": MAPS}


def _packed(veh: str, v, periods: list[str]) -> list:
    if isinstance(v, str) or (veh != "single" and not isinstance(v, tuple)):
        return b64(v)
    per_period = v if isinstance(v, tuple) else (v,) * 2
    return b64(per_period[0]) if veh == "stoch" else b64_map(dict(zip(periods, per_period)))


def _run(tmp_path_factory, veh: str, name: str, groups: dict[str, dict]) -> dict:
    options, node, periods, solve, n_solves = VEHICLES[veh]
    values = [["unit__outputNode", ["coal_plant", node], "inertia_constant", b64(4.0)],
              ["unit__outputNode", ["wind_plant", node], "is_non_synchronous", b64("yes")]]
    values += [["group", g, param, _packed(veh, v, periods)] for g, params in groups.items() for param, v in params.items()]
    entities = [row for g in groups for row in (["group", g, None], ["group__node", [g, node], None])]
    steps, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"gating_{name}_{veh}", values=solve + values,
                                          entities=entities, **options)
    assert len(steps) == n_solves, list(steps)
    return steps


def _groups(step, limit: str) -> list[str] | None:
    frame = getattr(step.flex_data, SETS[limit])
    return None if frame is None else sorted(utf8(frame)["g"].to_list())


def _assert_nothing_built(steps: dict) -> None:
    for name, step in steps.items():
        rows, cols = lp_by_name(step.flex_data)
        assert not [row for row in rows if row.startswith(tuple(ROWS.values()))], name
        assert not [col for col in cols if col.startswith(SLACKS)], name
        assert [_groups(step, limit) for limit in LIMITS] == [None] * 3, name


# ---------------------------------------------------------------------------
# No group has a method / flag: nothing is built


@pytest.mark.parametrize("veh", list(VEHICLES))
def test_limits_without_flag_build_nothing(tmp_path_factory, veh) -> None:
    """Before: a row per step of each family for a scalar limit, and of inertia and non-synchronous for a map."""
    _assert_nothing_built(_run(tmp_path_factory, veh, "unset", WITHOUT_SWITCHES))


@pytest.mark.parametrize("switches", [{}, OFF], ids=["unset", "off"])
def test_the_model_is_the_one_without_limits(tmp_path_factory, switches) -> None:
    (step,) = _run(tmp_path_factory, "single", f"limits_{len(switches)}", {"g": {**switches, **LIMITS}}).values()
    (without,) = _run(tmp_path_factory, "single", "no_limits", {"g": {}}).values()
    _assert_nothing_built({SOLVE: step})
    assert_same_lp(step, without)


# ---------------------------------------------------------------------------
# Some groups have them


@pytest.fixture(scope="module")
def warned():
    return {}


def _switched(tmp_path_factory, veh: str, warned: dict) -> dict:
    with capture_coded() as got:
        steps = _run(tmp_path_factory, veh, "switched", GROUPS)
    warned.setdefault(veh, got)             # the first call makes the run
    return steps


@pytest.mark.parametrize("veh", list(VEHICLES))
def test_only_the_groups_with_the_switch_have_rows(tmp_path_factory, warned, veh) -> None:
    """Each family has a row in every step for the groups with its switch and none for another; a limit of inf has none."""
    flagged = {"capacity_margin_absolute": ["margin_only", "on", "on_map", "zero", "zero_in_a_period"],
               "inertia_limit": ["inertia_only", "on", "on_map", "zero", "zero_in_a_period"],
               "non_synchronous_limit": ["on", "on_map", "zero", "zero_in_a_period"]}
    for name, step in _switched(tmp_path_factory, veh, warned).items():
        steps = utf8(step.flex_data.dt).select("d", "t").rows()
        rows = lp_by_name(step.flex_data)[0]
        for limit, family in ROWS.items():
            assert _groups(step, limit) == flagged[limit], (name, limit)
            built = {"capacity_margin_absolute": flagged[limit] if veh == "single" else [],
                     "inertia_limit": flagged[limit], "non_synchronous_limit": ["on", "on_map", "zero"]}[limit]
            assert {row for row in rows if row.startswith(family)} == {
                f"{family}[{g},{d},{t}]" for g in built for d, t in steps}, (name, limit)


@pytest.mark.parametrize("veh", list(VEHICLES))
def test_each_row_has_the_limit_of_its_group_and_period(tmp_path_factory, warned, veh) -> None:
    """By hand: inertia ≥ the limit, with a slack counted in it; the infeed of wind ≤ the limit times the demand of the
    step; the margin adds the limit to what capacity must cover, which is group ``zero``'s right-hand side.  A limit of 0:
    no requirement of inertia (≥ 0, no slack in the row), and no infeed without slack."""
    _options, node, periods, _solve, _n = VEHICLES[veh]
    for name, step in _switched(tmp_path_factory, veh, warned).items():
        rows = lp_by_name(step.flex_data)[0]
        first = {}          # the first step of each period: its place in the demand
        for i, (d, t) in enumerate(utf8(step.flex_data.dt).select("d", "t").iter_rows()):
            hour = i - first.setdefault(d, i)
            at = next(k for k, p in enumerate(periods) if d.startswith(p))

            def limit(g: str, param: str) -> float:
                value = GROUPS[g][param]
                return value[at] if isinstance(value, tuple) else value

            for g in ("on", "on_map", "zero", "zero_in_a_period", "inertia_only"):
                lower, upper, terms = rows[f"inertia_constraint[{g},{d},{t}]"]
                need = limit(g, "inertia_limit")
                assert (lower, upper) == (need, float("inf")), (name, g, d, t)
                assert terms.get(f"vq_inertia[{g},{d},{t}]", 0.0) == need, (name, g, d, t)
            for g in ("on", "on_map", "zero"):
                lower, upper, terms = rows[f"non_sync_constraint[{g},{d},{t}]"]
                share = limit(g, "non_synchronous_limit")
                assert (lower, upper) == (float("-inf"), pytest.approx(share * DEMAND[node][hour], rel=1e-12)), (name, g, d, t)
                assert terms[f"vq_non_synchronous[{g},{d},{t}]"] == -1.0
            if veh == "single":
                covered = rows[f"capacityMargin[zero,{d},{t}]"]
                for g in ("on", "on_map", "margin_only", "zero_in_a_period"):
                    lower, upper, terms = rows[f"capacityMargin[{g},{d},{t}]"]
                    assert (lower - covered[0], upper) == (
                        pytest.approx(limit(g, "capacity_margin_absolute"), abs=1e-9), covered[1]), (name, g, d, t)
                    slack = f"vq_capacity_margin[{g},{d}]"
                    assert {k: v for k, v in terms.items() if k != slack} == {
                        k: v for k, v in covered[2].items() if k != f"vq_capacity_margin[zero,{d}]"}
                    assert terms[slack] == 1.0


def test_a_zero_inertia_limit_next_to_an_unflagged_group_with_a_limit(tmp_path_factory) -> None:
    """The only flagged group has the limit 0, another a limit without the flag: no requirement anywhere (no crash)."""
    (step,) = _run(tmp_path_factory, "single", "zero_and_unset", {
        "f": {"has_inertia": "yes", "inertia_limit": 0.0}, "u": {"inertia_limit": 200.0}}).values()
    assert _groups(step, "inertia_limit") == ["f"]
    rows = lp_by_name(step.flex_data)[0]
    assert {row.split(",")[0] for row in rows if row.startswith("inertia_constraint")} <= {"inertia_constraint[f"}
    assert {rows[row][0] for row in rows if row.startswith("inertia_constraint")} <= {0.0}


# ---------------------------------------------------------------------------
# Warnings


def test_warnings_about_switches_and_zeros(tmp_path_factory, warned) -> None:
    """W-0101: a limit whose method / flag is not set at all is ignored, a forgotten switch.  A 0 counts where it would
    limit something: a non-synchronous limit of 0 allows nothing, a margin of 0 asks for capacity to cover the demand,
    an inertia limit of 0 asks for nothing.  The method / flag set explicitly off is a choice: no warning.

    W-0112 (in the log): the method / flag on with a limit that is 0 throughout, and what the 0 does.  A 0 among other
    values is an hour or a period without a requirement: no warning."""
    _switched(tmp_path_factory, "single", warned)
    got = warned["single"]
    assert {limit: got.names("W-0101", limit=limit) for limit in (*LIMITS, "capacity_margin_relative")} == {
        "capacity_margin_absolute": ["inertia_only", "unset", "unset_zero"],
        "inertia_limit": ["margin_only", "unset"],
        "non_synchronous_limit": ["inertia_only", "margin_only", "unset", "unset_zero"],
        "capacity_margin_relative": ["unset_zero"]}
    assert got.detail("W-0101", "unset") == (
        "capacity_margin_method is not set; has_inertia is not set; has_non_synchronous is not set")
    assert {limit: got.names("W-0112", limit=limit) for limit in LIMITS} == dict.fromkeys(LIMITS, ["zero"])
    assert got.detail("W-0112", "zero").startswith(
        "capacity_margin_method absolute: 0 asks for capacity to cover the demand without a margin")
