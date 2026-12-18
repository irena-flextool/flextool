"""OC1 #1 — the ONLINE commitment tie over the JUMP, and the realization holding it.

Unit commitment on the committed/realized section (the "jump") is here-and-now: it is chosen before the scenario is
known, so ``v_online`` is tied EQUAL across the forecast branches over the whole jump.  The fixture's
``separate_dispatch`` solve is, since data version 89, the market design ``stoch_rd`` with the single-solve stages
``stoch_rd_uc`` (the stochastic stage: ties across its forecasts only the units online of the group ``fix_in_uc``,
which it fixes, the ``market`` role of ``_non_anticipativity.na_role``) and ``stoch_rd_dispatch`` (the realization:
holds those units online, ``online_fix_eq``, and dispatches the realized branch); a ``linear`` peaker outside the
group is decided per forecast in the stochastic stage, and again in the realization.

Mechanism (``_non_anticipativity.add_dispatch_constraints``): the online non-
anticipativity families join the tied steps ``dt_non_anticipativity``, ELSE
the FULL set of online ``(d, t)`` steps for the anchor forecast periods.  The
tied steps inside a fan are the committed cells of its period label
(``solve_data/committed_in_fan``), whether or not a realization solve takes
over the realized window, so here the tie holds over the whole jump.

Realization fix: the stochastic stage writes its tied ``v_online`` (read from the first sorted FORECAST branch —
the NA-tied value, NOT the degenerate weight-0 realized branch — under the period label) to the fix ledger, and the
realization's ``online_fix_eq`` holds its ``v_online`` at it.

Fixture (``stoch_t0_commit.json``, built from JSON per CLAUDE.md invariant 3):
a fan-at-first ``separate_dispatch`` stochastic dispatch solve (no invest periods:
an investment solve does not read ``separate_dispatch``) on ``p2035`` (branches
``rlz`` w=0, ``high`` w=0.5, ``low`` w=0.5; reveal at t0001) over 3 steps.
A committable ``peaker`` (existing 2 units of virtual_unitsize 50 MW = 100 MW,
min_load 0.5, startup_cost 1, other_operational_cost 10 CUR/MWh) backs up
``wind`` (existing 100 MW, upper_limit, CF rlz 0.5 / high 0.8 / low 0.0)
against 100 MW demand.

Hand-calc (H = 8760/3 = 2920 h/step):
  * PARENT ``stoch_rd_uc`` (linear peaker, ``sep_chain``): its units online are
    not tied (not in ``fix_in_uc``).  ``low`` has no wind -> peaker covers the
    full 100 MW -> v_online = 2.0 every step.  ``high`` has wind 80 MW, so the
    peaker serves 20 MW with 0.4 <= v_online <= 0.8 (min_load 0.5*v*50 <= 20 <=
    v*50).  The ``rlz`` branch is the realized designation, not a forecast: the
    period label p2035 has no dispatch.  Objective = Σ_branch w * 10 * 2920 * Σ_t output
      = 0.5*10*2920*(20*3)  [high]  =   876 000
      + 0.5*10*2920*(100*3) [low]   = 4 380 000  ->  5 256 000.
    (t0001 is a free start in both forecasts; nothing gains from a start-up later.)
  * PARENT with an ``integer`` peaker in ``fix_in_uc`` and high wind CF 1.0
    (``integer_chain``) or the single ``within_solve`` solve ``stoch_rd`` (``plain_chain``, every tie): the
    jump tie forces ``high`` to low's 2 units (hedge); min_load floors high's
    output at 0.5*2*50 = 50 MW: 0.5*10*2920*(50*3) + 4 380 000 = 6 570 000.
  * SIBLING ``stoch_rd_dispatch`` (in ``plain_chain`` the engine-added ``stoch_rd__realized_dispatch``): dispatches the realized rlz wind
    0.5 -> wind 50, peaker 50.  The peaker is linear, so its units online are
    not pinned: the sibling decides them again, anywhere in [1, 2] (50 MW needs
    one unit of 50 MW, the min_load floor 0.5*v*50 <= 50 allows two, and the
    first step is a free start: a tie).  Objective =
    50 MW * 10 * 2920 * 3 = 4 380 000.  With the integer peaker in ``fix_in_uc``
    (``integer_chain``) the realization holds the stochastic stage's tied commitment.
"""
from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

import polars as pl
import pytest

FLEXTOOL_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = FLEXTOOL_ROOT / "tests" / "fixtures" / "stoch_t0_commit.json"

SCENARIO = "stoch_t0_commit"
PARENT = "stoch_rd_uc_roll_0"
SIBLING = "stoch_rd_dispatch_roll_0"
PLAIN_PARENT = "stoch_rd"   # plain_chain: the single within_solve solve
REALIZED = "p2035"          # the period label: no dispatch in the parent, the sibling's realized period
HIGH = "p2035_high"
LOW = "p2035_low"
STEPS = ("t0001", "t0002", "t0003")

TIED_COMMIT = 2.0           # low needs the full 2 units -> the tied value
PARENT_OBJECTIVE = 5_256_000.0      # sep_chain: the linear peaker untied (module docstring)
TIED_PARENT_OBJECTIVE = 6_570_000.0  # integer_chain / plain_chain: the peaker tied to low's 2 units
SIBLING_OBJECTIVE = 4_380_000.0


def _build_db(fixture_json: Path, tmp_path: Path) -> str:
    """Build-from-JSON + migrate (CLAUDE.md invariant 3; never read a
    checked-in .sqlite)."""
    if not fixture_json.exists():
        pytest.skip(f"fixture JSON not present: {fixture_json}")
    tests_dir = FLEXTOOL_ROOT / "tests"
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))
    from db_utils import json_to_db  # noqa: E402
    from flextool.update_flextool.db_migration import migrate_database

    db_path = tmp_path / f"{fixture_json.stem}.sqlite"
    url = json_to_db(fixture_json, db_path)
    migrate_database(url)
    return url


def _run_chain(fixture_json: Path, tmp_path: Path):
    """Run the chain once under ``FLEXTOOL_AUTOSCALE_STRICT=1`` (warm=False,
    keep_solutions=True); return ``(steps, work_folder)``."""
    from flextool.engine import run_chain_from_db

    url = _build_db(fixture_json, tmp_path)
    work_folder = tmp_path / "work"
    work_folder.mkdir()
    prev = os.environ.get("FLEXTOOL_AUTOSCALE_STRICT")
    os.environ["FLEXTOOL_AUTOSCALE_STRICT"] = "1"
    try:
        steps = run_chain_from_db(
            url, SCENARIO, work_folder=work_folder,
            warm=False, keep_solutions=True,
        )
    finally:
        if prev is None:
            os.environ.pop("FLEXTOOL_AUTOSCALE_STRICT", None)
        else:
            os.environ["FLEXTOOL_AUTOSCALE_STRICT"] = prev
    assert steps, "run_chain_from_db produced no orchestration steps"
    return steps, work_folder


def _write_variant(tmp_path: Path, name: str, mutate) -> Path:
    d = json.loads(FIXTURE.read_text())
    mutate(d)
    out = tmp_path / name
    out.write_text(json.dumps(d))
    return out


def _plain_within_solve(d: dict) -> None:
    """``stoch_rd`` a single ``within_solve`` solve in place of the market design: the ``realized: yes``
    designation of ``rlz`` adds a realization solve (keeping only the investments), and the tie holds over the
    whole realized window (deterministic, the default since 4.7.0, would ignore the forecasts)."""
    from tests.engine._unit_db import as_single_within_solve

    as_single_within_solve(d, "stoch_rd")


def _to_integer_online(d: dict) -> None:
    """Integer online: ``startup_method=integer`` (-> METHOD_MIP ->
    v_online_integer) in the group ``fix_in_uc`` (as an upgraded integer_fix_in_uc unit is), and ``high`` wind
    CF -> 1.0 so high's own optimum is 0 units — the jump tie forces it UP to low's 2 units (a genuine integer
    hedge: ``low`` has no wind, so 100 MW of demand / 50 MW per unit = 2)."""
    d["entities"].append(["group__unit", ["fix_in_uc", "peaker"], None])
    def _encs(x):
        return [base64.b64encode(json.dumps(x).encode()).decode(), "str"]
    for r in d["parameter_values"]:
        if r[1] == "peaker" and r[2] == "startup_method":
            r[3] = _encs("integer")
        if r[1] == "wprof" and r[2] == "profile":
            m = json.loads(base64.b64decode(r[3][0]).decode())
            for branch in m["data"]:
                if branch[0] == "high":
                    for ts in branch[1]["data"]:
                        for cell in ts[1]["data"]:
                            cell[1] = 1.0
            r[3] = [base64.b64encode(json.dumps(m).encode()).decode(), r[3][1]]


def _online(chain, solve: str, var: str) -> pl.DataFrame:
    steps, _ = chain
    assert solve in steps, f"no {solve!r} step in {list(steps)}"
    sol = steps[solve].solution
    assert var in sol._vars, f"{var} not in {solve} vars: {list(sol._vars)}"
    return sol.value(var)


def _at(fr: pl.DataFrame, d: str, t: str) -> float:
    row = fr.filter((pl.col("d") == d) & (pl.col("t") == t))
    assert row.height == 1, f"expected one ({d},{t}) row, got {row.height}"
    return float(row["value"][0])


def _obj(chain, solve: str) -> float:
    """The objective of sub-solve *solve* (a planning stage writes no output, so the step's own)."""
    steps, _ = chain
    return float(steps[solve].obj)


@pytest.fixture(scope="module")
def sep_chain(tmp_path_factory):
    return _run_chain(FIXTURE, tmp_path_factory.mktemp("stoch_t0_commit_sep"))


@pytest.fixture(scope="module")
def plain_chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stoch_t0_commit_plain")
    jf = _write_variant(tmp, "stoch_t0_commit_plain.json",
                        _plain_within_solve)
    return _run_chain(jf, tmp)


@pytest.fixture(scope="module")
def integer_chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("stoch_t0_commit_int")
    jf = _write_variant(tmp, "stoch_t0_commit_integer.json", _to_integer_online)
    return _run_chain(jf, tmp)


# ---------------------------------------------------------------------------
# separate_dispatch PARENT — the jump tie (the broken-case fix)
# ---------------------------------------------------------------------------

@pytest.mark.solver
def test_parent_linear_v_online_not_tied(sep_chain):
    """The stochastic stage does not tie the units online of a linear peaker outside its group (the realization
    decides them again): ``low`` commits its 2 units,
    ``high`` only what its 20 MW need (0.4..0.8 units, module docstring), at
    every step of the jump."""
    fr = _online(sep_chain, PARENT, "v_online_linear")
    for t in STEPS:
        assert _at(fr, LOW, t) == pytest.approx(TIED_COMMIT, abs=1e-9), t
        assert 0.4 - 1e-9 <= _at(fr, HIGH, t) <= 0.8 + 1e-9, t


@pytest.mark.solver
def test_parent_realized_branch_excluded(sep_chain):
    """The period label is NOT part of the forecast-to-forecast tie: it has no
    dispatch, so no v_online at all in the parent (this is why the carried
    commitment is read from a forecast branch, fixing the first prototype's
    VOLL blocker where pinning the sibling to a degenerate weight-0 copy
    forced VOLL)."""
    fr = _online(sep_chain, PARENT, "v_online_linear")
    assert fr.filter(pl.col("d") == REALIZED).height == 0


@pytest.mark.solver
def test_first_step_is_a_free_start_in_every_forecast(sep_chain):
    """The fan starts at the solve's first step: t0001 is a free start in each forecast (no online_change row,
    start-up and shut-down 0).  The realization's first step is a free start too."""
    for solve, periods in ((PARENT, (HIGH, LOW)), (SIBLING, (REALIZED,))):
        for var in ("v_startup_linear", "v_shutdown_linear"):
            fr = _online(sep_chain, solve, var)
            for d in periods:
                assert _at(fr, d, "t0001") == 0.0, (solve, var, d)


@pytest.mark.solver
def test_parent_objective(sep_chain):
    """Hand-calc parent objective (operational only; no start-up: a free first step): high's peaker untied."""
    assert _obj(sep_chain, PARENT) == pytest.approx(PARENT_OBJECTIVE, rel=1e-6)


@pytest.mark.solver
def test_tied_parent_objectives(integer_chain, plain_chain):
    """An integer peaker of fix_in_uc stays tied in the stochastic stage, and within_solve keeps every tie: both
    hedge high to low's 2 units (6 570 000, module docstring)."""
    for chain, parent in ((integer_chain, PARENT), (plain_chain, PLAIN_PARENT)):
        assert _obj(chain, parent) == pytest.approx(TIED_PARENT_OBJECTIVE, rel=1e-6)


@pytest.mark.solver
def test_integer_sibling_objective(integer_chain):
    """The pinned sibling runs both units at min_load: 50 MW = the realized residual demand (4 380 000)."""
    assert _obj(integer_chain, SIBLING) == pytest.approx(SIBLING_OBJECTIVE, rel=1e-6)


# ---------------------------------------------------------------------------
# separate_dispatch SIBLING — the v_online PIN (the #1 payoff)
# ---------------------------------------------------------------------------

@pytest.mark.solver
def test_sibling_linear_v_online_decided_again(sep_chain):
    """A linear peaker's units online are not pinned in the sibling (no
    ``p_fix_online``): it decides them again for the realized 50 MW, between
    1 and 2 units (a tie, see the module docstring), and the peaker serves the
    realized 50 MW at every step."""
    steps, _ = sep_chain
    assert steps[SIBLING].flex_data.p_fix_online is None
    sib = _online(sep_chain, SIBLING, "v_online_linear")
    flow = _online(sep_chain, SIBLING, "v_flow").filter(pl.col("p").cast(pl.Utf8) == "peaker")
    for t in STEPS:
        assert 1.0 - 1e-9 <= _at(sib, REALIZED, t) <= 2.0 + 1e-9
        assert _at(flow, REALIZED, t) * 50.0 == pytest.approx(50.0, abs=1e-6)


@pytest.mark.solver
def test_sibling_integer_v_online_pinned_to_parent_commitment(integer_chain):
    """The integer peaker of fix_in_uc has its units online held in the realization at the stochastic stage's
    tied commitment over the jump (the realized period ``p2035``), every step."""
    parent = _online(integer_chain, PARENT, "v_online_integer")
    sib = _online(integer_chain, SIBLING, "v_online_integer")
    for t in STEPS:
        assert _at(sib, REALIZED, t) == pytest.approx(_at(parent, HIGH, t), abs=1e-9)


@pytest.mark.solver
def test_sibling_feasible_no_voll_and_objective(sep_chain):
    """The pin is feasible — the sibling stays OPTIMAL with ZERO balance
    slack (no VOLL) — and lands the realized-dispatch objective."""
    steps, _ = sep_chain
    sol = steps[SIBLING].solution
    for vq in ("vq_state_up", "vq_state_down"):
        if vq in sol._vars:
            nz = sol.value(vq).filter(pl.col("value") > 1e-6)
            assert nz.height == 0, f"sibling {vq} has {nz.height} nonzero rows"
    assert _obj(sep_chain, SIBLING) == pytest.approx(SIBLING_OBJECTIVE, rel=1e-6)


# ---------------------------------------------------------------------------
# plain stochastic (no separate_dispatch) — pins the EXISTING whole-window tie
# ---------------------------------------------------------------------------

@pytest.mark.solver
def test_plain_stochastic_ties_online_over_realized_window(plain_chain):
    """Without separate_dispatch the solve's ``dt_non_anticipativity`` is its
    whole realized window, so online is already tied over it by the existing
    machinery (``dtna_online`` == ``dtna``) — the jump path leaves this
    UNCHANGED.  The parent's v_online is equal across forecasts every step."""
    fr = _online(plain_chain, PLAIN_PARENT, "v_online_linear")
    for t in STEPS:
        assert _at(fr, HIGH, t) == pytest.approx(_at(fr, LOW, t), abs=1e-9)
        assert _at(fr, HIGH, t) == pytest.approx(TIED_COMMIT, abs=1e-9)


# ---------------------------------------------------------------------------
# integer online (binary startup) — same dtna_online path, v_online_integer
# ---------------------------------------------------------------------------

@pytest.mark.solver
def test_integer_v_online_tied_over_jump(integer_chain):
    """The jump tie fires for the INTEGER online family too
    (non_anticipativity_online_integer over dtna_online): ``high`` (wind now
    fully covers demand, so its own optimum is 0 units) is forced UP to low's
    committed units over the whole jump.  ``low`` has no wind, so the peaker
    covers the full 100 MW demand with 100 / 50 = 2 units (``TIED_COMMIT``; one
    unit would leave 50 MW unserved).  The value 1.0 recorded earlier came from
    polar-high 3.16.0, whose MPS path read the integer ``v_online`` as binary
    (see ``specs/two_stage_fix_rolling_dispatch_diagnosis.md``)."""
    fr = _online(integer_chain, PARENT, "v_online_integer")
    for t in STEPS:
        assert _at(fr, LOW, t) == pytest.approx(TIED_COMMIT, abs=1e-9)
        assert _at(fr, HIGH, t) == pytest.approx(_at(fr, LOW, t), abs=1e-9)
        assert _at(fr, HIGH, t) == pytest.approx(TIED_COMMIT, abs=1e-9)
