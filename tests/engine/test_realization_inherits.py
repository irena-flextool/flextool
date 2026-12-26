"""What the realization stage of a rolling two-stage market design (the form of a rolling ``separate_dispatch``
solve since data version 88) keeps of its stochastic stage: the units online of the group ``fix_in_uc``, which the
stochastic stage fixes (``fixes`` online -> fix_in_uc).

Units in ``fix_in_uc``: each realization roll holds the units online over its jump at the stochastic roll's reference
forecast (``online_fix_eq_linear`` / ``online_fix_eq_integer``); the realization roll also looks ahead after the
jump with the forecasts made at its end, where nothing is fixed.  Units outside the group: nothing is held; the
realization decides the units online again with the realized data, their minimum up and down times and the previous
realization's history.  A realization solve that FlexTool adds after a single stochastic solve keeps only the
investments; when there are none, note W-0588 says that it keeps nothing.

Fixture: ``rolling_separate_dispatch.json`` as the reported two-stage case (one forecast ``mid`` + the ``realized:
yes`` branch at each roll start, 24-h jump, 48-h horizon, 10-h minimum up / down times; no investment), built from
JSON under the pytest tmp dir (``tests.engine.online.test_online_free_first_step``).  No rolling optimum is
hand-derived; the first rolls start free in both cases, so the untied, re-decided objectives cannot be above the
tied and held ones (the held commitment is feasible for the LPs without the ties and fixes).  Later rolls start from
different histories and are not compared.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from tests._support.coded_warnings import capture_coded
from tests.engine._lp_rows import row_terms
from tests.engine._unit_db import as_single_within_solve, build, make_db, run, utf8
from tests.engine.online.test_online_free_first_step import ROLLS, _reporter, _run_rolling

pytestmark = pytest.mark.solver

UNITS = ("coal_plant", "gas_plant")
#: Whole units run at night: on a pull request test_realization_startup_methods holds them, by hand.
STARTUPS = ["linear", pytest.param("integer", marks=pytest.mark.nightly_heavy)]
NOINVEST = Path(__file__).resolve().parents[1] / "fixtures" / "separate_dispatch_noinvest.json"


@pytest.fixture(autouse=True)
def _strict_autoscale(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """``{(startup_method, in fix_in_uc): (steps, coded warnings)}``, each run once."""
    cache: dict = {}

    def get(startup: str, fixed: bool):
        key = (startup, fixed)
        if key not in cache:
            mp = pytest.MonkeyPatch()
            mp.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
            try:
                tmp = tmp_path_factory.mktemp(f"inherits_{startup}_{fixed}")
                with capture_coded() as got:
                    steps = _run_rolling(tmp, _reporter(startup, fixed))
            finally:
                mp.undo()
            cache[key] = (steps, got)
        return cache[key]
    return get


def _pairs(steps: dict) -> list:
    """``[(stochastic roll k, realization roll k)]``."""
    return [(steps[ROLLS[2 * k]], steps[ROLLS[2 * k + 1]]) for k in range(len(ROLLS) // 2)]


def _jump(step) -> set[tuple[str, str]]:
    """The realization roll's realized (jump) steps ``(period, step)``."""
    rd = utf8(step.flex_data.realized_dispatch)
    return set(zip(rd["period"], rd["step"]))


@pytest.mark.parametrize("startup", STARTUPS)
def test_units_outside_the_group_are_decided_again_in_the_realization(runs, startup) -> None:
    """Out of fix_in_uc: every realization roll has no units-online fix (no p_fix_online, no online_fix_eq row) but
    its own minimum up time rows (2 units × its 48 steps: the 24 of the jump and the 24 of the forecast ``mid`` after
    it; the last roll, t0049-t0072, is its jump only: 2 × 24), and all six solves are optimal."""
    steps, _got = runs(startup, False)
    assert list(steps) == ROLLS and all(s.solution.optimal for s in steps.values())
    pairs = _pairs(steps)
    for k, (_, real) in enumerate(pairs):
        assert real.flex_data.p_fix_online is None
        pb = build(real.flex_data)
        assert not row_terms(pb, "online_fix_eq_linear") and not row_terms(pb, "online_fix_eq_integer")
        assert len(row_terms(pb, f"minimum_uptime_{startup}")) == (48 if k == len(pairs) - 1 else 96), k


@pytest.mark.parametrize("startup", STARTUPS)
def test_units_of_the_group_are_held_over_the_jump(runs, startup) -> None:
    """In fix_in_uc: each realization roll holds both units at exactly the 24 steps of its jump (one online_fix_eq
    row per unit and step, none of the other class), each fix equals the stochastic roll's units online of the
    reference forecast ``<period>_mid`` at that step, the realization's units online equal the fixes, and no note
    is given."""
    steps, got = runs(startup, True)
    other = "integer" if startup == "linear" else "linear"
    assert all(s.solution.optimal for s in steps.values())
    for k, (stoch, real) in enumerate(_pairs(steps)):
        jump = _jump(real)
        assert len(jump) == 24, k
        pb = build(real.flex_data)
        rows = {tuple(r[r.index("[") + 1:-1].split(",")) for r in row_terms(pb, f"online_fix_eq_{startup}")}
        assert rows == {(p, d, t) for p in UNITS for d, t in jump}, k
        assert not row_terms(pb, f"online_fix_eq_{other}"), k
        pin = utf8(real.flex_data.p_fix_online.frame).join(
            pl.DataFrame(sorted(jump), schema={"d": pl.Utf8, "t": pl.Utf8}, orient="row"), on=["d", "t"])
        ref = (utf8(stoch.solution.value(f"v_online_{startup}"))
               .with_columns(pl.col("d").str.replace(r"_mid$", ""))
               .select("p", "d", "t", pl.col("value").alias("ref")))
        joined = pin.join(ref, on=["p", "d", "t"], how="left")
        assert joined.height == 48 and joined["ref"].null_count() == 0, k
        assert joined["value"].to_list() == pytest.approx(joined["ref"].to_list(), abs=1e-9), k
        got_online = (utf8(real.solution.value(f"v_online_{startup}"))
                      .join(pin.select("p", "d", "t", pl.col("value").alias("pin")), on=["p", "d", "t"]))
        assert got_online["value"].to_list() == pytest.approx(got_online["pin"].to_list(), abs=1e-6), k
    assert "W-0588" not in got.codes()


@pytest.mark.parametrize("startup", STARTUPS)
def test_first_rolls_untied_are_not_dearer_than_held(runs, startup) -> None:
    """The first rolls (a free start in both runs, the same data): without the group the stochastic roll ties no
    units online and the realization holds none, so both objectives are at most the tied / held ones (module
    docstring)."""
    plain, _ = runs(startup, False)
    held, _ = runs(startup, True)
    for name in ROLLS[:2]:
        assert float(plain[name].obj) <= float(held[name].obj) * (1 + 1e-9), name


def test_a_realization_solve_that_keeps_nothing_is_noted(tmp_path_factory) -> None:
    """A single within_solve solve without investments (separate_dispatch_noinvest made a single solve again): the
    realization solve FlexTool adds keeps nothing of it (only investments are kept, and it has none), and W-0588 says
    so once (entityless), naming the realization solve and its stochastic solve."""
    url, scen = make_db(tmp_path_factory, alt="keeps_nothing", values=[], base_chain=["init", "base", "stoch"],
                        fixture_json=NOINVEST, mutate=lambda d: as_single_within_solve(d, "stoch_rd"))
    with capture_coded() as got:
        steps = run(tmp_path_factory, url, scen)
    assert list(steps) == ["stoch_rd", "stoch_rd__realized_dispatch"]
    assert got.entityless("W-0588") and len(got.lines("W-0588")) == 1
    assert "'stoch_rd__realized_dispatch'" in got.lines("W-0588")[0] and "'stoch_rd'" in got.lines("W-0588")[0]
