"""A rolling solve in memory: the last of the 72 rolls of ``fullYear_roll`` against a hand value, and two runs
of 6 rolls that must not differ.

The cascade has one data pathway: Source → Provider → LP / writers / post-processing.  A debug dump (``--csv-dump``)
writes a copy of the inputs that nothing reads back, and dropping the solutions of earlier rolls
(``keep_solutions=False``) only frees memory: neither changes an objective or an output cell.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import numpy as np
import pytest

from flextool.engine import run_chain_from_db
from tests._support.result_frames import read_lean_parquet
from tests.engine._unit_db import FULLYEAR_ROLL_CHAIN, fullyear_roll_first_hours, make_db


# The last roll of fullYear_roll holds t0069..t0072 of p2035: wind 1000 MW x 0.59, 0.57, 0.54, 0.49 at 1 CUR/MWh and no
# other unit, so the rest of the demand is loss of load at 900 CUR/MWh:
#   (812 - 590) + (723 - 570) + (647 - 540) + (635 - 490) = 627 MWh.
# The battery holds 20.947979 MWh at the end of t0068 and must end at 29.776676 MWh, the level p2035 started from (both
# from the rolls before).  Each stored MWh keeps q = 1 / 1.005 of itself per hour (self_discharge_loss 0.005), so it is
# charged as late as possible, all in t0072 (10 MW line, efficiency 0.95); energy that comes in evenly over the hour keeps
# (1 - q) / ln 1.005 of itself (docs/reference/storages.md):
#   (29.776676 - 20.947979 q^4) / ((1 - q) / ln 1.005) / 0.95 = 9.753 MWh more loss of load.
# Objective: (900 x 636.753 + 1 x 2190) x 8760 / 72 x 5 years = 3.499546e8 CUR.
_KEPT = 1 / 1.005
_CHARGE = (29.776676 - 20.947979 * _KEPT**4) / ((1 - _KEPT) / math.log(1.005))
_LAST_ROLL_OBJ = (900 * (627 + _CHARGE / 0.95) + 1 * 2190) * 8760 / 72 * 5


def test_fullYear_roll_matches_v3320_golden(test_db_url, tmp_path) -> None:
    """The objective of the last of the 72 rolls is the hand value: every roll before it has handed on the realised
    storage level."""
    sols = run_chain_from_db(test_db_url, scenario_name="fullYear_roll", work_folder=tmp_path, keep_solutions=True)
    last = next(reversed(sols.values()))
    obj = float(last.obj if last.obj is not None else last.solution.obj)
    assert obj == pytest.approx(_LAST_ROLL_OBJ, rel=1e-6), (
        f"roll_71 objective {obj:.6e}, by hand {_LAST_ROLL_OBJ:.6e}"
    )


def _step_obj(step) -> float:
    """Objective for a step, robust to keep_solutions slimming (the scalar
    ``obj`` survives the slim even when ``solution`` is dropped)."""
    o = step.obj if step.obj is not None else getattr(
        getattr(step, "solution", None), "obj", None
    )
    assert o is not None, "step has no objective"
    return float(o)


def _compare_output_raw(wf_ref: Path, wf_sub: Path) -> list[str]:
    """Cell-by-cell compare every ``output_raw/*.parquet`` between two
    work folders.  Returns a list of human-readable mismatch strings
    (empty == full output parity)."""
    raw_ref = wf_ref / "output_raw"
    raw_sub = wf_sub / "output_raw"
    ref_files = {p.name for p in raw_ref.glob("*.parquet")}
    sub_files = {p.name for p in raw_sub.glob("*.parquet")}
    problems: list[str] = []
    if ref_files != sub_files:
        only_ref = sorted(ref_files - sub_files)
        only_sub = sorted(sub_files - ref_files)
        problems.append(
            f"output_raw file set differs: only_ref={only_ref} "
            f"only_sub={only_sub}"
        )
    # We assert on at least one variable output beyond v_obj so that the
    # comparison covers decision-variable values, not just the scalar.
    assert any(
        n.startswith("v_flow") or n.startswith("v_trade")
        or n.startswith("v_state")
        for n in ref_files
    ), (
        "the rolling cascade produced no decision-variable output_raw parquets — "
        "output-parity assertion would be vacuous"
    )
    for name in sorted(ref_files & sub_files):
        df_ref = read_lean_parquet(raw_ref / name)
        df_sub = read_lean_parquet(raw_sub / name)
        if list(df_ref.columns) != list(df_sub.columns):
            problems.append(f"{name}: column layout differs")
            continue
        if df_ref.shape != df_sub.shape:
            problems.append(
                f"{name}: shape {df_ref.shape} vs {df_sub.shape}"
            )
            continue
        a = df_ref.to_numpy()
        b = df_sub.to_numpy()
        # Numeric cells: exact-ish compare (the slim is memory-only, so
        # the LP and its solution are bit-identical between the two
        # modes; allow only floating round-trip noise).
        try:
            af = a.astype(float)
            bf = b.astype(float)
        except (ValueError, TypeError):
            # Mixed / object cells (index labels embedded) — fall back to
            # cell-wise equality; ``DataFrame.equals`` counts a NaN (a null
            # read back from parquet) in the same cell on both sides as equal.
            if not df_ref.equals(df_sub):
                problems.append(f"{name}: object-cell mismatch")
            continue
        if not np.allclose(af, bf, rtol=1e-9, atol=1e-9, equal_nan=True):
            diff = np.nanmax(np.abs(af - bf))
            problems.append(f"{name}: max abs cell diff {diff:.3e}")
    return problems


def test_inloop_solution_null_preserves_results(tmp_path_factory) -> None:
    """In-loop whole-``solution`` nulling (the per-roll floor-ratchet
    release) must not change any cascade result.

    ``fullYear_roll`` cut to p2020's first 24 h is a 6-roll SAME-LEVEL
    warm cascade, so on the ``keep_solutions=False`` run every prior
    roll's parked ``OrchestrationStep.solution`` is nulled IN-LOOP by the
    warm slim (``_same_level_older`` predicate) the moment the next roll
    parks — long before the post-cascade final slim runs (rolls 0-4 are
    each nulled while later rolls still solve).  This is the path the
    end-state-only tests do NOT cover.  ``keep_solutions=True`` retains
    every solution (slim gated off) and is the ground truth.

    The ground truth also runs with ``csv_dump=True`` (all outputs equal: the dump
    changes nothing that a later roll reads, the battery's level included).

    Asserts both halves of the parity contract:
      (i)  per-roll objective parity, and
      (ii) full decision-variable output parity (every
           ``output_raw/*.parquet`` cell matches between the two modes).
    """
    db, scen = make_db(tmp_path_factory, alt="inloop_null_6_rolls", values=fullyear_roll_first_hours(24.0),
                       base_chain=FULLYEAR_ROLL_CHAIN)
    with tempfile.TemporaryDirectory() as t:
        wf_keep = Path(t) / "keep"
        wf_slim = Path(t) / "slim"

        # Reference: keep_solutions=True — slim gated off, every parked
        # step retains its full Solution.  With the debug dump.
        ref = run_chain_from_db(
            db, scenario_name=scen, work_folder=wf_keep,
            warm=True, keep_solutions=True, csv_dump=True,
        )
        # Subject: keep_solutions=False — in-loop whole-solution nulling
        # active (the fix under test).
        sub = run_chain_from_db(
            db, scenario_name=scen, work_folder=wf_slim,
            warm=True, keep_solutions=False,
        )

        # Only the dump writes the battery's level at the end of a roll to this file.
        assert [(wf / "solve_data" / "p_roll_continue_state.csv").is_file() for wf in (wf_keep, wf_slim)] == [True, False]

        # Compare the on-disk outputs WHILE the temp dirs still exist.
        out_problems = _compare_output_raw(wf_keep, wf_slim)

    # Sanity: this scenario really is a multi-roll cascade (>=3 rolls so
    # multiple prior steps are slimmed in-loop), and the modes produced
    # the same solve-name set.
    assert list(ref.keys()) == list(sub.keys())
    assert len(ref) >= 3, (
        f"the cut fullYear_roll yielded only {len(ref)} rolls; need >=3 same-level "
        "rolls to exercise in-loop slimming of multiple prior steps"
    )

    # (i) per-roll objective parity.
    obj_mismatches: list[str] = []
    for name in ref:
        o_ref = _step_obj(ref[name])
        o_sub = _step_obj(sub[name])
        if o_ref == 0.0:
            if abs(o_sub) > 1e-6:
                obj_mismatches.append(f"{name}: {o_ref} vs {o_sub}")
            continue
        if abs(o_sub - o_ref) / abs(o_ref) > 1e-9:
            obj_mismatches.append(
                f"{name}: {o_ref:.9e} vs {o_sub:.9e}"
            )
    assert not obj_mismatches, (
        "in-loop solution nulling, or the dump of the other run, changed per-roll objectives "
        "(release must be memory-only):\n  " + "\n  ".join(obj_mismatches)
    )

    # (ii) full decision-variable output parity (computed in-block above,
    # while the temp work folders still existed).
    assert not out_problems, (
        "in-loop solution nulling, or the dump of the other run, changed decision-variable output "
        "(release must be memory-only):\n  " + "\n  ".join(out_problems)
    )
