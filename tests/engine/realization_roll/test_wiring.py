"""The realization roll wired in (design rev 7.1 §2.6, §8.2 T-w1 / T-w3 / T-w4, §8.3 jump = 1): no test seam.

A rolling ``within_solve`` solve is one solve per roll (no realization solve is added); the two-stage market design
that a rolling ``separate_dispatch`` solve becomes (data version 88) runs the stochastic stage's roll, then the
realization stage's roll, which looks ahead after its jump with the forecasts made at the jump end.  Models: ``test_split_roll_lp._tw1`` (T-w1) and ``test_trunk_sites._spec``.
Every expected value is derived by hand in the docstrings.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64
from tests.engine import _solve_copy_models as scm
from tests.engine._unit_db import as_market_design
from tests.engine.realization_roll import test_split_roll_lp as srl
from tests.engine.realization_roll import test_trunk_sites as ts


def _set_solve(spec: dict, name: str, value) -> dict:
    for row in spec["parameter_values"]:
        if row[:3] == ["solve", "st", name]:
            row[3] = value
            return spec
    spec["parameter_values"].append(["solve", "st", name, value, "init"])
    return spec


def _state(step) -> float:
    return srl._value(step.solution.value("v_state"), n="elec", d="p1", t="t01")


def _listed(monkeypatch, solve: str = "st") -> None:
    """The database carries the marker of W-0635 (v83 part 3) listing *solve*."""
    from flextool.engine import _behaviour_changes

    marker = '{"since": 83, "solves": ["%s"]}' % solve
    markers = {"rolling_within_solve_one_solve": marker}
    monkeypatch.setattr(_behaviour_changes, "read_markers_from_url", lambda url: dict(markers))


@pytest.fixture(scope="module")
def jump_one(tmp_path_factory):
    """``jump_one(w_b)``: ``(built, steps, coded warnings)`` of T-w1 with the weight *w_b* of forecast B, solved once.  The database's
    marker of W-0635 lists the solve (0.5) or another one (0.25); ``None``: 0.5 without a marker."""
    from flextool.engine import _behaviour_changes
    from tests._support.coded_warnings import capture_coded

    runs: dict = {}

    def get(w_b: float | None) -> tuple:
        if w_b not in runs:
            with pytest.MonkeyPatch.context() as patch, capture_coded() as got:
                if w_b is None:
                    patch.setattr(_behaviour_changes, "read_markers_from_url", lambda url: {})
                else:
                    _listed(patch, "st" if w_b == 0.5 else "other")
                runs[w_b] = (*scm.run_spec(srl._tw1(w_b or 0.5), tmp_path_factory.mktemp("tw1")), got)
        return runs[w_b]

    return get


@pytest.mark.parametrize(("w_b", "state", "objectives"), [
    (0.5, 1.0, [87_600.0, 0.0]),
    (0.25, 0.0, [76_650.0, 131_400.0])])
def test_within_solve_is_one_solve_per_roll(jump_one, w_b, state, objectives):
    """T-w1 (jump 1, two rolls): 2 solves, no realization solve (today 4).  Factor 8760 / 2 = 4380 per step.

    R_0 = p1 t01 on R (wind 0) + p1_A / p1_B t02 (forecasts made at t02: A wind 1, B wind 0, weights 1 - w_B, w_B).
    gas covers t01 at 10 and can charge 1 MWh more (2 MW); storing saves 30 at t02 only under B.  w_B 0.5: 15 > 10,
    the realized storage at the end of t01 is 1, cost 20 x 4380 = 87 600; R_1 (t02, deterministic on R) discharges:
    0.  w_B 0.25: 7.5 < 10, storage 0, cost (10 + 0.25 x 30) x 4380 = 76 650; R_1 buys 1 MWh at 30: 131 400.
    No price is asserted (gas is capped: the t01 price lies anywhere in [10, 15])."""
    built, steps, _got = jump_one(w_b)
    names = [s for s, _, _ in built]
    assert len(names) == 2 and not any("realized_dispatch" in s for s in names), names
    first = list(steps.values())[0]
    assert _state(first) == pytest.approx(state, abs=1e-9)
    assert srl._objectives(steps) == pytest.approx(objectives, rel=1e-9, abs=1e-6)


def test_two_stage_design_realization_looks_ahead_jump_one(tmp_path):
    """T-w1 as the two-stage market design (w_B 0.5), jump 1, with forecasts also made at t01 (A wind 0 at t01, 1 at
    t02; B wind 0 at both; weights 0.5 / 0.5) for the stochastic stage's roll 0.  4 solves: the stochastic and the
    realization roll per jump.

    Stochastic roll 0: both forecasts from t01, storage per forecast (no unit online, so nothing is tied): A buys 1
    MWh at 10; B also stores 1 MWh at 10 for t02 (instead of 30): 0.5 x 10 + 0.5 x 20 = 15 -> 65 700.  Realization
    roll 0: the group fix_in_uc is empty, so nothing is held: R_0 of T-w1, 87 600, realized storage 1.  Stochastic
    roll 1 (t02, from the realized storage 1): discharge, 0.  Realization roll 1 (t02, deterministic on R): 0."""
    spec = srl._tw1(0.5)
    _set_solve(spec, "stochastic_branches", srl._fan([
        ("A", {"t01": 0.5, "t02": 0.5}, "no"), ("B", {"t01": 0.5, "t02": 0.5}, "no"),
        ("R", {"t01": 0.0, "t02": 0.0}, "yes")]))
    for row in spec["parameter_values"]:
        if row[:3] == ["profile", "wp", "profile"]:
            row[3] = srl._series({"A": {"t01": {"t01": 0.0, "t02": 1.0}, "t02": {"t02": 1.0}},
                                  "B": {"t01": {"t01": 0.0, "t02": 0.0}, "t02": {"t02": 0.0}},
                                  "R": {"t01": {"t01": 0.0, "t02": 0.0}, "t02": {"t02": 0.0}}})
    as_market_design(spec, "st")
    built, steps = scm.run_spec(spec, tmp_path)
    names = [s for s, _, _ in built]
    assert names == ["st_uc", "st_dispatch", "st_uc", "st_dispatch"], names
    assert srl._objectives(steps) == pytest.approx([65_700.0, 87_600.0, 0.0, 0.0], rel=1e-9, abs=1e-6)
    assert _state(list(steps.values())[1]) == pytest.approx(1.0, abs=1e-9)


def test_a_jump_ending_without_forecasts_stops(tmp_path):
    """T-w3: test_trunk_sites' model, jump 1 / horizon 2, forecasts made at t01 and t03 only: roll 0 (t01-t02)
    ends its jump at t02, where no forecast is made."""
    spec = ts._spec(real_at=ts.OVERLAP, forecast_at={"t01": ts.STEPS, "t03": ts.STEPS[2:]}, rolling=(1.0, 2.0))
    with pytest.raises(FlexToolConfigError, match=r"Solve 'st', roll 0 \(time steps t01 to t01\): no forecast of "
                                                  r"stochastic_branches is made at t02, the end of its jump"):
        scm.run_spec(spec, tmp_path)


def test_within_solve_without_a_realized_branch_stops(tmp_path):
    """T-w4 (W3): T-w1 without its ``realized: yes`` row."""
    spec = _set_solve(srl._tw1(0.5), "stochastic_branches",
                      srl._fan([("A", {"t02": 0.5}, "no"), ("B", {"t02": 0.5}, "no")]))
    with pytest.raises(FlexToolConfigError, match=r"Solve 'st' is a rolling stochastic solve with "
                                                  r"dispatch_realization_method within_solve, but its "
                                                  r"stochastic_branches have no branch with realized: yes"):
        scm.run_spec(spec, tmp_path)


# ---------------------------------------------------------------------------
# W-0635 (design rev 7.1 §6.2): announced for a listed solve that runs with the new realization, only
# after the checks of §6.4 have passed; a stopped solve never reaches the notice.
# ---------------------------------------------------------------------------

def test_listed_solves_get_their_notice(jump_one):
    """T-w1 ``within_solve`` runs (2 rolls): W-0635 names 'st' once."""
    assert jump_one(0.5)[2].names("W-0635") == ["st"]


def test_a_stopped_solve_gets_no_notice(tmp_path, monkeypatch):
    """The listed solve stops with a §6.4 error before it runs, so no notice is announced: ``within_solve`` without
    its ``realized: yes`` row (W3)."""
    from tests._support.coded_warnings import capture_coded

    _listed(monkeypatch)
    no_realized = _set_solve(srl._tw1(0.5), "stochastic_branches",
                             srl._fan([("A", {"t02": 0.5}, "no"), ("B", {"t02": 0.5}, "no")]))
    with capture_coded() as got, pytest.raises(FlexToolConfigError, match=(
            r"^Solve 'st' is a rolling stochastic solve with dispatch_realization_method within_solve, but its "
            r"stochastic_branches have no branch with realized: yes")):
        scm.run_spec(no_realized, tmp_path)
    assert not got.names("W-0635")


@pytest.mark.parametrize("w_b", [0.25, None], ids=["another_solve", "no_marker"])
def test_an_unlisted_solve_gets_no_notice(jump_one, w_b):
    """Runs like the one of :func:`test_listed_solves_get_their_notice` (``within_solve``), but the database's marker lists
    only a solve 'other' (or the database carries no marker: it was made at 83, nothing was upgraded): 'st' runs with
    the new realization, yet is in no list, so W-0635 is not announced."""
    _built, steps, got = jump_one(w_b)
    assert steps and all(s.solution.optimal for s in steps.values())
    assert not got.names("W-0635")


def test_listed_rolling_within_solve_with_delays_gets_realization_rolls(tmp_path, monkeypatch):
    """test_trunk_sites' model (``within_solve``, jump 2, horizon 4, forecasts and the realized row made at t01, t03,
    t05, the roll starts; listed in both markers) with ``gen`` fed from ``fuel`` with a 1 h delay: a delay no longer
    keeps a solve from realization rolls (its flows reach the next roll through the realized timeline and each tail
    through the shift table), so 'st' realizes each jump in the roll itself, no realization solve is added, and
    W-0635 names it as for any listed ``within_solve`` solve."""
    from tests._support.coded_warnings import capture_coded

    _listed(monkeypatch)
    spec = ts._spec(real_at=ts.OVERLAP, forecast_at=ts.OVERLAP)
    spec["entities"] += [["node", "fuel", None], ["unit__inputNode", ["gen", "fuel"], None]]
    spec["entity_alternatives"].append(["node", ["fuel"], "init", True])
    spec["parameter_values"] += [*srl._node("fuel", "balance", b64(100.0, "float")),
                                 ["unit", "gen", "delay", b64(1.0, "float"), "init"]]
    with capture_coded() as got:
        built, _steps = scm.run_spec(spec, tmp_path)
    assert not any("__realized_dispatch" in s for s, _, _ in built)
    assert got.names("W-0635") == ["st"]


def test_rolling_solve_with_invest_branching_is_refused(tmp_path, monkeypatch):
    """T-w1 with ``invest_solve_branching_method`` investments_after_reveal_period: the setting applies to investment
    solves only, and a rolling solve is never one, so the run stops before any solve with an error that names 'st',
    says it is a rolling solve and points to ``dispatch_realization_method`` (``SolveConfig.check_invest_branching``)."""
    _listed(monkeypatch)
    spec = _set_solve(srl._tw1(0.5), "invest_solve_branching_method",
                      b64("investments_after_reveal_period", "str"))
    with pytest.raises(FlexToolConfigError) as err:
        scm.run_spec(spec, tmp_path)
    text = str(err.value)
    assert "Solve 'st' sets invest_solve_branching_method investments_after_reveal_period" in text
    assert "it is a rolling solve" in text and "dispatch_realization_method" in text
