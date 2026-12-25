"""A group whose members can only retire gets its group rows.

groups.md: ``retire_max_period`` / ``retire_min_period`` need a *retire …_period* option in the group's
``invest_method``; ``cumulative_{min,max}_capacity`` apply with ``cumulative_limits`` and consider existing,
invested and retired capacity.  The rows used to need a member with an investment variable: the per-period retire
rows took their (group, period) domain from the groups that allow investing × the members' investment options, and
the cumulative rows from the periods with an alive investment.  A retire-only group got no row and retired past its
limit without a warning.

Vehicles (``tests/fixtures/tests.json`` plus one override alternative):
- single: ``coal_retire`` (one period p2020, 2-day dispatch).  ``coal_plant`` has 2000 MW existing, unitsize 2000
  (``v_divest_p`` counts units of 2000 MW), ``fixed_cost`` 100 and ``net_salvage_value`` 200 make retiring
  profitable: without a group limit the model retires the entity's own cap (1000 MW).
- nested: ``invest_5weeks`` with nested ``invest_periods`` runs as the synthetic sub-solves ``invest_5weeks_<p>``
  (``contains_solves`` emptied); ``coal_plant`` (500 MW existing) may retire up to all of it per period.
Rolling solves build no investment or retirement, so they have no retirement cells and no such rows.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import RunCache, b64, build, cstr_over, utf8

pytestmark = pytest.mark.solver

RETIRE_CHAIN = ["init", "west", "coal", "retire"]
NESTED_CHAIN = ["init", "west", "coal", "coal_invest", "wind", "battery", "5weeks", "invest_solveSequence_5weeks",
                "invest_allYears_5weeks", "invest_oneYear4Times_5weeks", "invest_twoYears4Times_5weeks"]
NESTED_PERIODS = ["p2020", "p2025", "p2030", "p2035"]
GROUP = [["group", "firm", None], ["group__unit", ["firm", "coal_plant"], None]]

_RUNS = RunCache()


@pytest.fixture(scope="module", autouse=True)
def _free_runs():
    yield
    _RUNS.clear()


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


def S(v: float) -> list:
    return b64(float(v), "float")


def method(cls: str, ent: str, m: str) -> list:
    return [cls, ent, "invest_method", b64(m, "str")]


def _run(tmp_path_factory, alt: str, values: list, chain: list[str], entities=GROUP) -> dict:
    steps, _wf, _scen = _RUNS.get(tmp_path_factory, alt=alt, values=values, base_chain=chain, entities=entities)
    return steps


def _divest(step) -> dict[str, float]:
    """``v_divest_p[coal_plant, d]`` (units of the unitsize) per period."""
    try:
        frame = utf8(step.solution.value("v_divest_p"))
    except KeyError:
        return {}
    frame = frame.filter(pl.col("p") == "coal_plant")
    return {d: v for d, v in frame.select("d", "value").iter_rows()}


def _rows(step, name: str) -> set[tuple[str, str]]:
    over = cstr_over(build(step.flex_data), name)
    return set() if over is None else {(g, d) for g, d in over.select("g", "d").iter_rows()}


def _single(steps: dict):
    assert len(steps) == 1
    return next(iter(steps.values()))


# ---------------------------------------------------------------------------
# retire_max_period of a retire-only group


RETIRE_PERIOD = [method("group", "firm", "retire_period"), ["group", "firm", "retire_max_period", S(500)],
                 ["unit", "coal_plant", "retire_max_period", S(1000)]]


@pytest.mark.parametrize("member", ["retire_period", "invest_retire_period"])
def test_retire_period_group_limits_a_retire_only_group(tmp_path_factory, member) -> None:
    """Group cap 500 MW below the entity cap 1000 MW: Σ v_divest_p·2000 ≤ 500 ⇒ v_divest_p ≤ 0.25 (500 MW).

    The member's own method decides only which variables it has: with ``invest_retire_period`` it may also invest
    (``invest_max_period`` 5000), and the row is still the group's."""
    values = RETIRE_PERIOD + [method("unit", "coal_plant", member)]
    if member == "invest_retire_period":
        values.append(["unit", "coal_plant", "invest_max_period", S(5000)])
    step = _single(_run(tmp_path_factory, f"grp_ret_{member}", values, RETIRE_CHAIN))
    assert _rows(step, "maxDivestGroup_entity_period_p") == {("firm", "p2020")}
    assert _divest(step)["p2020"] * 2000.0 == pytest.approx(500.0, abs=1e-6)


def test_retire_period_control_without_group(tmp_path_factory) -> None:
    """The same model without the group retires the entity cap, 1000 MW (v_divest_p = 0.5): the group row binds."""
    values = [v for v in RETIRE_PERIOD if v[0] != "group"] + [method("unit", "coal_plant", "retire_period")]
    step = _single(_run(tmp_path_factory, "grp_ret_control", values, RETIRE_CHAIN, entities=[]))
    assert _divest(step)["p2020"] * 2000.0 == pytest.approx(1000.0, abs=1e-6)


# ---------------------------------------------------------------------------
# cumulative_min_capacity of a retire-only group


def test_cumulative_min_capacity_limits_a_retire_only_group(tmp_path_factory) -> None:
    """2000 MW existing, floor 1500 MW (maximum inf, no limit): 2000 − 2000·v_divest_p ≥ 1500 ⇒ retired ≤ 500 MW (was 1000 MW: the fixture's
    retire_max_total)."""
    values = [method("group", "firm", "cumulative_limits"), ["group", "firm", "cumulative_min_capacity", S(1500)],
              ["group", "firm", "cumulative_max_capacity", S(float("inf"))]]
    step = _single(_run(tmp_path_factory, "grp_cum_min", values, RETIRE_CHAIN))
    assert not _rows(step, "maxInvestGroup_entity_cumulative")
    assert _rows(step, "minInvestGroup_entity_cumulative") == {("firm", "p2020")}
    assert _divest(step)["p2020"] * 2000.0 == pytest.approx(500.0, abs=1e-6)


def test_cumulative_max_capacity_limits_a_retire_only_group(tmp_path_factory) -> None:
    """Retiring made unprofitable (no salvage value, no fixed cost): without a limit nothing retires.  A cap of
    1200 MW on 2000 MW existing: 2000 − 2000·v_divest_p ≤ 1200 ⇒ retired ≥ 800 MW, and no more (each retired MW
    loses the dispatch value of the plant)."""
    values = [method("group", "firm", "cumulative_limits"), ["group", "firm", "cumulative_max_capacity", S(1200)],
              ["unit", "coal_plant", "net_salvage_value", S(0)], ["unit", "coal_plant", "fixed_cost", S(0)]]
    step = _single(_run(tmp_path_factory, "grp_cum_max", values, RETIRE_CHAIN))
    assert _rows(step, "maxInvestGroup_entity_cumulative") == {("firm", "p2020")}
    assert _divest(step)["p2020"] * 2000.0 == pytest.approx(800.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Nested sub-solves (the synthetic producer path)

NESTED_COMMON = [
    ["solve", "invest_5weeks", "contains_solves", b64({"type": "array", "value_type": "str", "data": []}, "array")],
    method("unit", "coal_plant", "retire_period"),
    ["unit", "coal_plant", "retire_max_period", S(500)],
    ["unit", "coal_plant", "fixed_cost", S(1000)],
    ["unit", "coal_plant", "net_salvage_value", S(500)],
]
NESTED_CAP = 50.0


def test_retire_period_group_on_nested_sub_solves(tmp_path_factory) -> None:
    """Every sub-solve ``invest_5weeks_<p>`` with a retirement option of coal_plant has the group row in each of its
    retirement periods, and Σ v_divest_p·unitsize ≤ 50 MW there.  The control without the group retires more than
    50 MW in some period, so the rows bind."""
    group = [method("group", "firm", "retire_period"), ["group", "firm", "retire_max_period", S(NESTED_CAP)]]
    steps = _run(tmp_path_factory, "grp_ret_nested", NESTED_COMMON + group, NESTED_CHAIN)
    control = _run(tmp_path_factory, "grp_ret_nested_ctl", NESTED_COMMON, NESTED_CHAIN, entities=[])
    assert list(steps) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    unitsize = 500.0  # coal_plant: existing 500 MW, no unit_size -> the existing capacity
    checked = 0
    for name, step in steps.items():
        divest = _divest(step)
        assert _rows(step, "maxDivestGroup_entity_period_p") == {("firm", d) for d in divest}, name
        for d, v in divest.items():
            assert v * unitsize <= NESTED_CAP + 1e-6, (name, d, v)
            checked += 1
    assert checked > 0
    assert max(v for st in control.values() for v in _divest(st).values()) * unitsize > NESTED_CAP + 1.0


def test_cumulative_min_capacity_on_nested_sub_solves(tmp_path_factory) -> None:
    """Floor 450 MW on 500 MW existing: in every sub-solve the group row holds in every period where a retirement
    counts, 500 − Σ_{d′ ≤ d} v_divest_p[d′]·500 − (earlier sub-solves' retirements) ≥ 450; at the end of the chain
    at most 50 MW is retired in all.  The control retires more than 50 MW."""
    group = [method("group", "firm", "cumulative_limits"), ["group", "firm", "cumulative_min_capacity", S(450)],
             ["group", "firm", "cumulative_max_capacity", S(float("inf"))]]
    steps = _run(tmp_path_factory, "grp_cum_nested", NESTED_COMMON + group, NESTED_CHAIN)
    control = _run(tmp_path_factory, "grp_ret_nested_ctl", NESTED_COMMON, NESTED_CHAIN, entities=[])
    unitsize = 500.0

    def realized(all_steps) -> float:
        # Each sub-solve invest_5weeks_<p> realizes its own period p only.
        return sum(_divest(st).get(p, 0.0) for p, st in zip(NESTED_PERIODS, all_steps.values())) * unitsize

    for name, step in steps.items():
        if _divest(step):
            assert _rows(step, "minInvestGroup_entity_cumulative"), name
    assert realized(steps) <= 50.0 + 1e-6
    assert realized(control) > 50.0 + 1.0
