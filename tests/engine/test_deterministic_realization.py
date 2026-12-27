"""``dispatch_realization_method`` ``deterministic`` (the default since 4.7.0) on a solve with ``stochastic_branches``.

The solve ignores the forecasts and reads only its ``realized: yes`` branch (one W-0593 line), flattened into one
timeline: each step reads the realized series that covers it, where several do the one made nearest to the solve's
(a roll's) start.  So the LP of each build is the LP of the same model written by hand without
``stochastic_branches``, with that roll's flattened realized series as a plain time series (the independent oracle:
no stochastic data in it at all).  Without a ``realized: yes`` branch, or at a step no realized series covers, the
run stops with an error naming the solve.  Without ``stochastic_branches`` the members give the same LP.

Model: one balance node ``elec`` (demand 100 MW, penalty 10 000 EUR/MWh), ``gen`` (200 MW, 10 EUR/MWh) and ``wind``
(100 MW, upper-limit profile ``wp``, in the group ``sg`` with ``include_stochastics``), one period ``p1`` on 1 h
steps t01..t06.  The forecasts ``high`` (0.9 everywhere) and ``low`` (0.05 everywhere) differ from the realized
series ``real``: the series made at analysis time ``at`` is ``REAL[t] + 0.01 * position of at`` (t01: +0, t03:
+0.02, t05: +0.04), with REAL = 0.3, 0.5, 0.2, 0.6, 0.4, 0.1, so a build tells which analysis time each step read.
The rolling cases of one solve stand side by side: copies of the node, the units and the profile, some with forecasts,
some with a plain profile, and each roll of a copy with forecasts is the part of the LP of a plain copy.
"""
from __future__ import annotations

import logging

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import b64
from tests.engine import _solve_copy_models as scm
from tests.engine._lp_rows import assert_same_part, lp_by_name, lp_snapshot

STEPS = ("t01", "t02", "t03", "t04", "t05", "t06")
REAL = dict(zip(STEPS, (0.3, 0.5, 0.2, 0.6, 0.4, 0.1)))
FORECAST = {"high": 0.9, "low": 0.05}
#: Forecasts made at t01, t03 and t05, each up to the end of the timeline (they overlap).
OVERLAP = {at: STEPS[STEPS.index(at):] for at in ("t01", "t03", "t05")}
#: Forecasts made at t01, t03 and t05, each up to the next one (no overlap).
ABUTTING = {"t01": ("t01", "t02"), "t03": ("t03", "t04"), "t05": ("t05", "t06")}


def _real(at: str, t: str) -> float:
    """The realized value at *t* of the series made at analysis time *at*."""
    return round(REAL[t] + 0.01 * STEPS.index(at), 6)


def _made_at(at: str) -> dict[str, float]:
    """The plain profile of the realized series made at *at*, over the whole timeline (an oracle profile)."""
    return {t: _real(at, t) for t in STEPS}


def _spec(*, stochastic: bool, rolling: bool | tuple[float, float] = False, realized_row: bool = True,
          method: str | None = None, forecasts: "dict[str, tuple[str, ...]] | None" = None,
          plain: "dict[str, float] | None" = None, start: str = "t01", invest: bool = False,
          invest_method: str | None = None, fan: tuple[str, ...] = ()) -> dict:
    """The model; *stochastic*: ``stochastic_branches`` with the forecasts made at the analysis times of
    *forecasts* (``{analysis time: steps it covers}``, default t01 over all steps) and the profile as a branch map,
    else *plain* (default the series made at t01) as a plain profile.  *rolling*: ``(jump, horizon)``, ``True`` =
    ``(2, 4)``.  *start*: the first step of the timeset (it runs to t06).  *invest*: ``gen`` starts at 0 MW and
    invests (``invest_periods`` = ``realized_invest_periods`` = [p1]), so a single solve is an investment solve;
    *invest_method*: its ``invest_solve_branching_method``.  *fan*: the analysis times of ``stochastic_branches``, when
    they are not those of *forecasts*, or for a plain profile next to one with forecasts."""
    forecasts = forecasts or {"t01": STEPS}
    plain = plain or _made_at("t01")
    from flextool.update_flextool.fixture_schema import schema_sections

    pmap, nested = scm.pmap, scm.nested
    spec = schema_sections("packed")
    spec["alternatives"] = [["init", ""]]
    spec["scenarios"] = [["base", False, ""]]
    spec["scenario_alternatives"] = [["base", "init", None]]
    spec["entities"] = [["model", "flextool", None], ["node", "elec", None], ["timeline", "tl", None],
                        ["timeset", "ts", None], ["unit", "gen", None], ["unit", "wind", None],
                        ["group", "sg", None], ["profile", "wp", None], ["solve", "st", None],
                        ["unit__outputNode", ["gen", "elec"], None], ["unit__outputNode", ["wind", "elec"], None],
                        ["group__unit", ["sg", "wind"], None], ["unit__node__profile", ["wind", "elec", "wp"], None]]
    spec["entity_alternatives"] = [["node", ["elec"], "init", True], ["unit", ["gen"], "init", True],
                                   ["unit", ["wind"], "init", True]]
    times = fan or tuple(forecasts)
    if stochastic:
        branches = [(b, nested([(at, nested([(t, v) for t in steps])) for at, steps in forecasts.items()]))
                    for b, v in FORECAST.items()]
        branches.append(("real", nested([(at, nested([(t, _real(at, t)) for t in steps]))
                                         for at, steps in forecasts.items()])))
        profile = b64(pmap(branches), "map")
    else:
        profile = b64(pmap(list(plain.items()), index_name="time"), "map")
    pv = [
        ["model", "flextool", "solves", b64(["st"]), "init"],
        ["timeline", "tl", "timestep_duration", b64(pmap([(t, 1.0) for t in STEPS], index_name="time"), "map"),
         "init"],
        ["timeset", "ts", "timeline", b64("tl", "str"), "init"],
        ["timeset", "ts", "timeset_duration", b64(pmap([(start, 7.0 - int(start[1:]))], index_name="time"),
                                                    "map"), "init"],
        ["node", "elec", "node_type", b64("balance", "str"), "init"],
        ["node", "elec", "penalty_up", b64(10000.0, "float"), "init"],
        ["node", "elec", "penalty_down", b64(10000.0, "float"), "init"],
        ["node", "elec", "inflow", b64(-100.0, "float"), "init"],
        ["unit", "gen", "efficiency", b64(1.0, "float"), "init"],
        ["unit", "gen", "existing", b64(200.0, "float"), "init"],
        ["unit__outputNode", ["gen", "elec"], "other_operational_cost", b64(10.0, "float"), "init"],
        ["unit", "wind", "efficiency", b64(1.0, "float"), "init"],
        ["unit", "wind", "existing", b64(100.0, "float"), "init"],
        ["unit__node__profile", ["wind", "elec", "wp"], "profile_method", b64("upper_limit", "str"), "init"],
        ["profile", "wp", "profile", profile, "init"],
        ["group", "sg", "include_stochastics", b64("yes", "str"), "init"],
        ["solve", "st", "solve_mode", b64("rolling_window" if rolling else "single_solve", "str"), "init"],
        ["solve", "st", "period_timeset", b64(pmap([("p1", "ts")], index_name="period"), "map"), "init"],
        ["solve", "st", "realized_periods", b64(["p1"]), "init"],
        ["solve", "st", "years_represented", b64(pmap([("p1", 1.0)], index_name="period"), "map"), "init"],
    ]
    if invest:
        pv = [row for row in pv if row[:3] != ["unit", "gen", "existing"]]
        pv += [["unit", "gen", "existing", b64(0.0, "float"), "init"],
               ["unit", "gen", "virtual_unitsize", b64(1.0, "float"), "init"],
               ["unit", "gen", "invest_method", b64("invest_total", "str"), "init"],
               ["unit", "gen", "invest_cost", b64(1.0, "float"), "init"],
               ["unit", "gen", "discount_rate", b64(0.05, "float"), "init"],
               ["unit", "gen", "lifetime_technical", b64(20.0, "float"), "init"],
               ["unit", "gen", "invest_max_total", b64(1000.0, "float"), "init"],
               ["solve", "st", "invest_periods", b64(["p1"]), "init"],
               ["solve", "st", "realized_invest_periods", b64(["p1"]), "init"]]
    if invest_method is not None:
        pv.append(["solve", "st", "invest_solve_branching_method", b64(invest_method, "str"), "init"])
    if rolling:
        jump, horizon = (2.0, 4.0) if rolling is True else rolling
        pv += [["solve", "st", "rolling_solve_jump", b64(jump, "float"), "init"],
               ["solve", "st", "rolling_solve_horizon", b64(horizon, "float"), "init"]]
    if stochastic or fan:
        rows = [(b, w, "no") for b, w in (("high", 1.0), ("low", 3.0))]
        if realized_row:
            rows.append(("real", 0.0, "yes"))
        branches = pmap([("p1", nested([(b, nested([(at, nested([(yes, w)])) for at in times])) for b, w, yes in rows]))])
        pv.append(["solve", "st", "stochastic_branches", b64(branches, "map"), "init"])
    if method is not None:
        pv.append(["solve", "st", "dispatch_realization_method", b64(method, "str"), "init"])
    spec["parameter_values"] = pv
    return spec


def _w0593(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "[W-0593]" in r.getMessage()]


def _assert_same_lp(case: list, oracle: list) -> None:
    """Tier A: the same builds, each MPS byte for byte (after the canonical diff, which names a difference)."""
    assert [s for s, _, _ in case] == [s for s, _, _ in oracle]
    assert not scm.lp_differences(case, oracle, rtol=0.0)
    for (solve, a, off_a), (_, b, off_b) in zip(case, oracle):
        assert a.read_bytes() == b.read_bytes(), solve
        assert off_a == off_b, solve


def _side_by_side(tmp_path_factory, name: str, cases: dict[str, dict], **shared) -> tuple[list, dict]:
    """``(builds, the LP of each build)`` of one solve with a copy of the node, the units and the profile per case."""
    spec = scm.side_by_side({case: _spec(**shared, **own) for case, own in cases.items()}, ("elec", "gen", "wind", "wp"))
    built, steps = scm.run_spec(spec, tmp_path_factory.mktemp(name))
    return [s for s, _, _ in built], [lp_by_name(step) for step in steps.values()]


W0593 = "Warning: solve 'st' has dispatch_realization_method deterministic: forecasts not solved [W-0593]"


def test_deterministic_solve_reads_the_realized_branch(tmp_path_factory, caplog) -> None:
    """The single stochastic solve under the default method builds the oracle's LP (one build ``st``, no
    ``st__realized_dispatch``), with one W-0593 line naming the solve.  The oracle has no ``stochastic_branches``, and an
    explicit ``within_solve``, which changes nothing without them."""
    caplog.set_level(logging.WARNING)
    case, _ = scm.run_spec(_spec(stochastic=True), tmp_path_factory.mktemp("case"))
    lines = _w0593(caplog)
    oracle, _ = scm.run_spec(_spec(stochastic=False, method="within_solve"), tmp_path_factory.mktemp("oracle"))
    assert [s for s, _, _ in case] == ["st"]
    _assert_same_lp(case, oracle)
    assert lines == [W0593], lines


# The rolling cases: the forecasts, and the analysis time whose series each roll reads, hand-derived from the rule "each
# step reads the nearest analysis time (to the roll's start, in steps; a tie: the earlier) whose realized series covers it".
# *Jump 2, horizon 4*: rolls start at t01 / t03 / t05, each an analysis time.
# * overlap: at distance 0 a series that covers the roll's whole horizon, so roll k reads the series made at its own start;
# * once: only t01's series, over the whole timeline: every roll reads it;
# * abutting (t01: t01..t02, t03: t03..t04, t05: t05..t06): every roll reads the one flattened series, the only one that
#   covers each step, even where its own start's series ends inside its horizon.
# *Jump 3, horizon 4*: rolls start at t01 / t04, which is no analysis time.
# * overlap: t03 and t05 are both one step from t04, the earlier (t03) wins, and its series covers t04..t06;
# * later (t01: t01..t06, t05: t05..t06): t05 is one step from t04, t01 three, so t05's series is read first where it covers
#   (t05: 0.4 + 0.04 = 0.44, t06: 0.1 + 0.04 = 0.14) and t01's at t04 (0.6).  Roll 1 (t01..t04) reads t01's.  A rule "the
#   latest made at or before the start" would read t01's 0.4 / 0.1 at t05 / t06.
LATER = {"t01": STEPS, "t05": ("t05", "t06")}
PLAIN = {**{at: _made_at(at) for at in OVERLAP},
         "flat": {t: _real(at, t) for at, steps in ABUTTING.items() for t in steps},
         "latest": {t: _real("t05" if t in ("t05", "t06") else "t01", t) for t in STEPS}}


def _rolls_read(tmp_path_factory, name: str, cases: "dict[str, tuple[dict, list[str]]]", **shared) -> None:
    """Each roll of a case ``(forecasts, reads)`` is the part of the LP of the plain profile (``PLAIN``) it reads."""
    fan = tuple(OVERLAP)
    systems = {case: dict(stochastic=True, forecasts=forecasts, fan=fan) for case, (forecasts, _) in cases.items()}
    systems |= {at: dict(stochastic=False, plain=PLAIN[at], fan=fan) for _, reads in cases.values() for at in reads}
    builds, lps = _side_by_side(tmp_path_factory, name, systems, **shared)
    for case, (_, reads) in cases.items():
        assert builds == ["st"] * len(reads)
        for lp, at in zip(lps, reads, strict=True):
            assert_same_part(lp, f"_{case}", f"_{at}")


def test_rolls_read_the_series_made_at_their_start(tmp_path_factory, caplog) -> None:
    """Jump 2.  The solve has ``invest_periods``, and units that may invest: a rolling solve builds no investment, so it is
    a dispatch solve all the same, runs ``deterministic`` without a method, and says so."""
    caplog.set_level(logging.WARNING)
    _rolls_read(tmp_path_factory, "jump2", {
        "overlap": (OVERLAP, ["t01", "t03", "t05"]), "once": ({"t01": STEPS}, ["t01"] * 3),
        "abutting": (ABUTTING, ["flat"] * 3)}, rolling=(2.0, 4.0), invest=True)
    assert _w0593(caplog) == [W0593]


def test_rolls_between_analysis_times_read_the_nearest_series(tmp_path_factory) -> None:
    """Jump 3."""
    _rolls_read(tmp_path_factory, "jump3", {
        "overlap": (OVERLAP, ["t01", "t03"]), "later": (LATER, ["t01", "latest"])}, rolling=(3.0, 4.0))


def test_a_rolling_solve_is_the_model_without_branches(tmp_path_factory) -> None:
    """The whole LP of each roll is that of the model without ``stochastic_branches`` and without a method; the forecasts
    are made at t01 only, so rolls 2 and 3 have none of their own."""
    case, _ = scm.run_spec(_spec(stochastic=True, rolling=True), tmp_path_factory.mktemp("case"))
    oracle, _ = scm.run_spec(_spec(stochastic=False, rolling=True), tmp_path_factory.mktemp("oracle"))
    assert [s for s, _, _ in case] == ["st"] * 3
    _assert_same_lp(case, oracle)


def test_realized_series_made_before_the_solve_starts(tmp_path_factory) -> None:
    """The timeset starts at t03 (t03..t06) and the only realized series is made at t01 (two steps before the
    solve's first step, off its active steps) over t01..t06: it covers every step, so the solve reads its values at
    t03..t06 (0.22, 0.62, 0.42, 0.12 -- REAL + 0 for t01) -- the LP of the plain profile made at t01."""
    builds, (lp,) = _side_by_side(tmp_path_factory, "late_start", {
        "case": dict(stochastic=True), "t01": dict(stochastic=False, fan=("t01",))}, start="t03")
    assert builds == ["st"]
    assert_same_part(lp, "_case", "_t01")


def test_step_no_realized_series_covers_is_an_error(tmp_path_factory) -> None:
    """A gap: t03's series covers only t03, so t04 (in the first roll's horizon) has no realized value."""
    gap = {"t01": ("t01", "t02"), "t03": ("t03",), "t05": ("t05", "t06")}
    with pytest.raises(FlexToolConfigError, match=(
            r"profile 'wp', parameter 'profile': solve 'st[^']*' has stochastic_branches and "
            r"dispatch_realization_method deterministic, .* No realized series covers time step 't04'")):
        scm.run_spec(_spec(stochastic=True, rolling=True, forecasts=gap), tmp_path_factory.mktemp("gap"))


def _has_forecast_columns(mps) -> bool:
    cols = set(lp_snapshot().parse_mps(mps).cols)
    return any("p1_high" in c for c in cols) and any("p1_low" in c for c in cols)


def test_within_solve_still_solves_the_forecasts(tmp_path_factory) -> None:
    """``within_solve`` keeps the forecasts (the branch periods p1_high / p1_low) and the realization solve."""
    built, steps = scm.run_spec(_spec(stochastic=True, method="within_solve"), tmp_path_factory.mktemp("within"))
    assert [s for s, _, _ in built] == ["st", "st__realized_dispatch"]
    assert _has_forecast_columns(built[0][1])


def test_forecasts_only_fan_under_deterministic_is_an_error(tmp_path_factory) -> None:
    with pytest.raises(FlexToolConfigError, match=(
            r"Solve 'st' has stochastic_branches and dispatch_realization_method deterministic \(the default "
            r"of a dispatch solve since FlexTool 4\.7\.0\), but no branch with realized: yes\.")):
        scm.run_spec(_spec(stochastic=True, realized_row=False), tmp_path_factory.mktemp("noreal"))


def test_resolver_and_guard() -> None:
    from types import SimpleNamespace

    from flextool.engine.input._solve_config import SolveConfig
    from flextool.engine.solve._orchestration._guards import _dispatch_realization_raw_guard

    cfg = SimpleNamespace(dispatch_realization_method={"a": "Deterministic", "b": " within_solve ", "c": "",
                                                       "d": "separate_dispatch"})
    resolve = SolveConfig.dispatch_realization_method_for
    # "d": the former separate_dispatch (a market design since data version 88) is no method.
    assert [resolve(cfg, s) for s in "abcde"] == [
        "deterministic", "within_solve", "deterministic", "deterministic", "deterministic"]
    for s in "abc":
        _dispatch_realization_raw_guard(cfg, s)
    for bad in ("d", "x"):
        cfg.dispatch_realization_method["x"] = "determinstic"
        with pytest.raises(FlexToolConfigError, match="Supported: 'deterministic' \\(default\\) and 'within_solve'"):
            _dispatch_realization_raw_guard(cfg, bad)


@pytest.mark.parametrize("invest_method, method", [(None, "deterministic"), ("investments_after_reveal_period", None)])
def test_investment_solve_does_not_read_the_method(tmp_path_factory, caplog, invest_method, method) -> None:
    """An investment solve (single, ``invest_periods`` [p1]) does not read ``dispatch_realization_method``: without
    one, and with an explicit ``deterministic``, it builds the LPs of the same solve with ``within_solve`` byte for
    byte, as it did before ``deterministic`` became the default of dispatch solves.  It keeps its forecasts (the
    branch periods p1_high / p1_low) and gives no W-0593 (a perfect-foresight benchmark is a scenario without
    ``stochastic_branches``).  The ``realized: yes`` branch adds the realization solve under
    ``invest_solve_branching_method`` ``operations_only`` (absent) and under ``investments_after_reveal_period``
    (p1 is the reveal period, its investment one decision of both forecasts, so it is realized)."""
    caplog.set_level(logging.WARNING)
    case, _ = scm.run_spec(_spec(stochastic=True, invest=True, invest_method=invest_method, method=method),
                           tmp_path_factory.mktemp("case"))
    lines = _w0593(caplog)
    twin, _ = scm.run_spec(_spec(stochastic=True, invest=True, invest_method=invest_method, method="within_solve"),
                           tmp_path_factory.mktemp("twin"))
    assert [s for s, _, _ in case] == ["st", "st__realized_dispatch"]
    assert _has_forecast_columns(case[0][1])
    _assert_same_lp(case, twin)
    assert lines == [], lines
