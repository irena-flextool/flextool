"""What a run says about N-1 security beside its tables: the warning about unserved energy (W-0419), the outages that lack reserve only because a requirement pays for
its largest shortfall (W-0411), the run-log line of the outages of a group, and the overloads in ``summary_solve.csv``.

**Triangle** of ``_n_1_db``: equal lines ab, ac, cb of 100 MW, demand 140 at B and only gA at A.  Without an outage ab carries two thirds, 93 MW.  After any outage one
path of 100 MW is left, so N-1 security allows 100 MW.  1 MW more is 1 MW above the rating on each of the three lines: 15 000 CUR/MWh at the default penalty of 5000, more
than the 10 000 of unserved energy, so 40 MW stay unserved.  With a penalty of 1000 nothing does: 40 MW above the rating on each line.
"""
from __future__ import annotations

import pytest

from flextool.engine.model._n_1_flows import Steps, uncovered_losses
from flextool.engine.output._n_1_report import uncovered_report
from tests.engine._unit_db import RunCache, b64, write_run_outputs
from tests.model._n_1_db import ROLLING, triangle
from tests.model.test_n_1_injection import Model

pytestmark = pytest.mark.solver

_RUNS = RunCache()
GA = {"gA": 20.0}


def _write(tmp_path_factory, alt: str, model: tuple[list, list]):
    """Solve *model* and write its result files; the folder of all of them."""
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1], results=True)
    out = tmp_path_factory.mktemp(f"{alt}_out")
    write_run_outputs(steps, work, scenario, out, write_methods=("parquet", "csv"))
    return out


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


# ─── the overloads in the summary ──────────────────────────────────────────


@pytest.mark.parametrize("extra", [[], ROLLING], ids=["one solve", "rolls"])
def test_the_summary_has_the_overloads_beside_the_other_slacks(tmp_path_factory, extra) -> None:
    """40 MW above the rating on each line in two hours, 80 MWh; not in a run without one."""
    def rows(alt: str, model) -> list[str]:
        [path] = _write(tmp_path_factory, alt, model).rglob("summary_solve.csv")
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("N1Overload")]

    free = [["group", "net", "penalty_n_1_overload", b64(1000.0)], *extra]
    assert rows("n1m_sum", triangle(140.0, units=GA, extra=free)) == [f"N1Overload, {line}, p2020, 80" for line in ("ab", "ac", "cb")]
    assert rows("n1m_sum_none", triangle(140.0, units=GA, extra=extra)) == []
