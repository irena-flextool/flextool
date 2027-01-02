"""What a run says about N-1 security beside its tables: the warning about unserved energy (W-0419), the outages that lack reserve only because a requirement pays for
its largest shortfall (W-0411), the run-log line of the outages of a group, and the overloads in ``summary_solve.csv``.

**Triangle** of ``_n_1_db``: equal lines ab, ac, cb of 100 MW, demand 140 at B and only gA at A.  Without an outage ab carries two thirds, 93 MW.  After any outage one
path of 100 MW is left, so N-1 security allows 100 MW.  1 MW more is 1 MW above the rating on each of the three lines: 15 000 CUR/MWh at the default penalty of 5000, more
than the 10 000 of unserved energy, so 40 MW stay unserved.  With a penalty of 1000 nothing does: 40 MW above the rating on each line.

**Scarce everywhere**: demand 100 at B and 60 at A, and gA has 120 of its 400 MW.  Unserved energy costs 1 CUR/MWh more at B and C than at A, so B gets its 100 MW, which fill the lines after an
outage, and 40 MW are missing at A.  All of gA is used: N-1 security is not the cause.
"""
from __future__ import annotations

from typing import NamedTuple

import pytest

from flextool.engine.model._n_1_flows import Steps, uncovered_losses
from flextool.engine.output._n_1_report import uncovered_report
from flextool.run_record import set_log_only_sink
from tests.engine._unit_db import RunCache, b64, write_run_outputs
from tests.model._n_1_db import ROLLING, SOLVE, triangle
from tests.model._split_units import side_by_side
from tests.model.test_n_1_injection import LINK, Model

pytestmark = pytest.mark.solver

_RUNS = RunCache()
GA = {"gA": 20.0}


def _write(tmp_path_factory, alt: str, model: tuple[list, list]):
    """Solve *model* and write its result files; the folder of all of them."""
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1], results=True)
    out = tmp_path_factory.mktemp(f"{alt}_out")
    write_run_outputs(steps, work, scenario, out, write_methods=("parquet", "csv"))
    return out


class _Rows(NamedTuple):
    entities: list
    values: list


def _unserved(log: str) -> list[str]:
    """What W-0419 says."""
    return [line.partition("Warning: ")[2] for line in log.splitlines() if "unserved energy" in line]


# ─── unserved energy ───────────────────────────────────────────────────────


@pytest.mark.parametrize("extra", [pytest.param([], marks=pytest.mark.release_only), ROLLING], ids=["one solve", "rolls"])
def test_unserved_energy_behind_lines_that_are_full_after_an_outage(tmp_path_factory, coded_log, extra) -> None:
    """One warning for the solve, also for its two rolls."""
    _write(tmp_path_factory, "n1m_full", triangle(140.0, units=GA, extra=extra))
    [said] = _unserved(coded_log())
    assert said == (f"solve '{SOLVE}' has unserved energy; N-1 limits may be the cause: 2 steps, worst 40 MW at B in p2020, t0001; to find out, solve with "
                    "reduce_network_detail_method n_1 or a lower penalty_n_1_overload ('B') [W-0419]")


@pytest.mark.parametrize("demand, extra", [
    # 50 of 400 MW are there, 90 are missing.  Unserved energy costs the same at A and may then fill the lines, but the price is 10 000 at every node.
    (140.0, [["unit", "gA", "availability", b64(0.125)]]),
    (180.0, [["solve", SOLVE, "reduce_network_detail_method", b64("n_1")]]),        # 150 fit without N-1 security, 30 are missing
    (140.0, [["group", "net", "penalty_n_1_overload", b64(1000.0)]]),               # all is served
], ids=["too little capacity", "without N-1", "overload"])
def test_no_warning_where_n_1_is_not_the_cause(tmp_path_factory, coded_log, demand, extra) -> None:
    _write(tmp_path_factory, "n1m_other", triangle(demand, units=GA, extra=extra))
    assert _unserved(coded_log()) == []


def _scarce() -> tuple[list, list]:
    entities, values = triangle(100.0, units=GA, extra=[["unit", "gA", "availability", b64(0.3)], ["node", "A", "inflow", b64(-60.0)]])
    return entities, [[*v[:3], b64(10001.0)] if v[0] == "node" and v[1] in "BC" and v[2] == "penalty_up" else v for v in values]


def _whole_start_ups(model: tuple[list, list]) -> tuple[list, list]:
    """gA as four units of 100 MW that start whole: the prices are those with one of them online, which has nothing to spare."""
    more = {"startup_method": "integer", "existing": 4.0, "virtual_unitsize": 100.0, "startup_cost": 1.0}
    return model[0], [v for v in model[1] if v[:3] != ["unit", "gA", "existing"]] + [["unit", "gA", name, b64(value)] for name, value in more.items()]


def test_power_that_is_scarce_beside_a_network_with_enough(tmp_path_factory, coded_log) -> None:
    """The other network has a price of 20, but no line leads from there."""
    alone, other = _Rows(*_scarce()), _Rows(*triangle(50.0, units=GA))
    both = side_by_side({"x ": alone, "y ": other})
    _write(tmp_path_factory, "n1m_beside", (both.entities, both.values))
    assert _unserved(coded_log()) == []


@pytest.mark.parametrize("model, nodes", [(_scarce(), []), (triangle(140.0, units=GA), ["B"])], ids=["scarce", "behind full lines"])
def test_a_solve_with_integers_looks_for_unused_power(tmp_path_factory, coded_log, model, nodes) -> None:
    _write(tmp_path_factory, "n1m_whole", _whole_start_ups(model))
    said = _unserved(coded_log())
    assert len(said) == len(nodes) and all(f"worst 40 MW at {n} in p2020, t0001;" in line for n, line in zip(nodes, said, strict=True))


@pytest.mark.parametrize("profile, mw", [(0.35, 0.0), (0.5, 40.0)], ids=["used", "left"])
def test_a_profile_says_what_a_plant_could_give(tmp_path_factory, coded_log, profile, mw) -> None:
    """Behind the full lines gA can give a share of its 400 MW: 100 go to B.  A needs 40: with 140 MW nothing is left for the 40 that are missing at B, with 200 it is."""
    entities, values = triangle(140.0, units=GA, extra=[["node", "A", "inflow", b64(-40.0)], ["profile", "sun", "profile", b64(profile)],
                                                         ["unit__node__profile", ["gA", "A", "sun"], "profile_method", b64("upper_limit")]])
    _write(tmp_path_factory, "n1m_sun", _whole_start_ups(([*entities, ["profile", "sun", None], ["unit__node__profile", ["gA", "A", "sun"], None]], values)))
    assert [f"worst {mw:g} MW at B" in line for line in _unserved(coded_log())] == ([True] if mw else [])


def test_unserved_energy_where_a_line_that_splits_the_network_must_be_replaced(tmp_path_factory, coded_log) -> None:
    """Demand 80 at B over the only line ab, of 100 MW.  B must replace all that the line brings and has nothing for it, and a shortfall of reserve costs more than unserved
    energy.  So no line is full, but nothing is served."""
    model = Model(lines={"ab": ("AB", {"existing": 100.0})}, demand={"B": 80.0}).unit("gA", "A").reserve("ab", "B", 0.0, cls=LINK, large_failure_ratio=1.0)
    [penalty] = [row for row in model.values if row[2] == "penalty_reserve"]
    penalty[3] = b64(50000.0)
    _write(tmp_path_factory, "n1m_behind", model.rows())
    [said] = _unserved(coded_log())
    assert ": 2 steps, worst 80 MW at B in p2020, t0001;" in said


# ─── reserve that is short ─────────────────────────────────────────────────


def _uncovered(tmp_path_factory, alt: str, model: Model, report) -> dict[str, set[float]]:
    entities, values = model.rows()
    steps, _work, _scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=entities, values=values)
    [step] = steps.values()
    found = report(step.flex_data, step.solution, Steps(step.flex_data, None))
    return {name: {round(mw, 3) for mw in rows["uncovered"].to_list()} for (name,), rows in found.group_by(found.columns[2] if "outage" in found.columns else "o")}


def test_a_smaller_loss_that_nothing_can_cover_stays_named(tmp_path_factory) -> None:
    """U (100 MW) and V (80 MW) serve 180 at A without any reserve: both losses are short, the smaller one too."""
    model = Model(demand={"A": 180.0}).unit("U", "A", 100.0).unit("V", "A", 80.0)
    for unit in "UV":
        model.reserve(unit, "A", 0.0, large_failure_ratio=1.0)
    assert _uncovered(tmp_path_factory, "n1m_both", model, uncovered_report) == {"U (fast up)": {100.0}, "V (fast up)": {80.0}}


@pytest.mark.parametrize("known", [True, False], ids=["free capacity", "ramp limit"])
def test_a_loss_that_the_units_could_cover_is_left_out(tmp_path_factory, known) -> None:
    """U (100 MW) and V (30 MW) serve 130 at A.  W at A has 40 MW, not used because it is dear, and may hold them all as reserve.  U lacks 60, whatever W does; V lacks
    nothing when W holds 30 or more, which the shortfall of 60 does not ask for.  So V is never named where the room of W is known; with a ramp limit it is not
    known, and V is named where the solution holds less than 30."""
    model = Model(demand={"A": 130.0}).unit("U", "A", 100.0).unit("V", "A", 30.0).unit("W", "A", 40.0)
    for unit in "UV":
        model.reserve(unit, "A", 0.0, large_failure_ratio=1.0)
    model.reserve("W", "A", 1.0)
    model.values.append(["unit__outputNode", ["W", "A"], "other_operational_cost", b64(100.0)])
    if not known:
        model.values += [["unit__outputNode", ["W", "A"], "ramp_method", b64("ramp_limit")], ["unit__outputNode", ["W", "A"], "ramp_speed_up", b64(1.0)]]
    alt = f"n1m_room_{known}"
    named, short = (_uncovered(tmp_path_factory, alt, model, report) for report in (uncovered_report, uncovered_losses))
    assert named["U (fast up)"] == {60.0}
    assert named.keys() == ({"U (fast up)"} if known else short.keys())


# ─── the outages of a group ────────────────────────────────────────────────


def _said_of_outages(tmp_path_factory, alt: str, model: tuple[list, list]) -> list[str]:
    from flextool.engine import run_chain_from_db
    from tests.engine._unit_db import make_db

    url, scenario = make_db(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1])
    lines: list[str] = []
    set_log_only_sink(lines.append)
    try:
        run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(alt))
    finally:
        set_log_only_sink(None)
    return [line for line in lines if line.startswith("N-1 outages of group")]


def _with_plant() -> Model:
    """The triangle with the plant U, whose loss a reserve covers, and an is_DC link that leaves the network, whose loss none does."""
    model = Model().unit("U", "A").node("far").link("k", "A", "far", existing=10.0, is_DC="yes")
    return model.reserve("U", "A", 0.0, large_failure_ratio=1.0)


@pytest.mark.parametrize("extra, said", [
    ([], "3 lines, 1 plant, 0 storages, 0 links (no members in the group, so its lines and what a large_failure reserve covers, by n_1_outage_method lines_and_plants)"),
    ([["group", "net", "n_1_outage_method", b64("lines")]], "3 lines, 0 plants, 0 storages, 0 links (no members in the group, so its lines, by n_1_outage_method lines)"),
], ids=["lines_and_plants", "lines"])
def test_the_run_log_says_where_the_outages_come_from(tmp_path_factory, extra, said) -> None:
    assert _said_of_outages(tmp_path_factory, "n1m_method", _with_plant().rows(*extra)) == [f"N-1 outages of group 'net': {said}"]


def test_the_run_log_says_that_the_members_are_the_outages(tmp_path_factory) -> None:
    model = _with_plant().add("group__connection", ["net", "ab"]).add("group__unit", ["net", "U"])
    assert _said_of_outages(tmp_path_factory, "n1m_members", model.rows()) == [
        "N-1 outages of group 'net': 1 line, 1 plant, 0 storages, 0 links (the members of the group (group__connection, group__unit, group__storage))"]


# ─── the overloads in the summary ──────────────────────────────────────────


@pytest.mark.parametrize("extra", [pytest.param([], marks=pytest.mark.release_only), ROLLING], ids=["one solve", "rolls"])
def test_the_summary_has_the_overloads_beside_the_other_slacks(tmp_path_factory, extra) -> None:
    """40 MW above the rating on each line in two hours, 80 MWh; not in a run without one."""
    def rows(alt: str, model) -> list[str]:
        [path] = _write(tmp_path_factory, alt, model).rglob("summary_solve.csv")
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("N1Overload")]

    free = [["group", "net", "penalty_n_1_overload", b64(1000.0)], *extra]
    assert rows("n1m_sum", triangle(140.0, units=GA, extra=free)) == [f"N1Overload, {line}, p2020, 80" for line in ("ab", "ac", "cb")]
    assert rows("n1m_sum_none", triangle(140.0, units=GA, extra=extra)) == []
