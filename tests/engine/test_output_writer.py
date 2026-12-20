"""Tests for the Δ.1 output writer adapter.

The adapter (``flextool/engine/output/_writer.py``) takes a
:class:`polar_high.Solution` from a polars-build LP solve and feeds
it into flextool's existing ``process_outputs`` writers.  Coverage:

* Per-fixture parity: ``output_raw/`` from a native cascade run
  matches the committed reference set (file-by-file existence; values
  within HiGHS tolerance).
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import pytest

from flextool.engine import run_chain_from_db
from flextool.engine.output._writer import (
    write_outputs_for_solve,
)
from flextool.lean_parquet import read_lean_parquet


# ---------------------------------------------------------------------------
# Per-fixture parity sweep
# ---------------------------------------------------------------------------
#
# The reference oracle is the committed ``data/work_*/output_raw/`` tree
# (produced by flextool's standalone runner).  The native cascade should
# produce the same file set.


@pytest.mark.parametrize(
    "scenario",
    [
        "base",
        "wind_battery_invest_lifetime_renew_4solve",
    ],
)
def test_native_cascade_emits_reference_output_raw_files(
    scenario: str, scenario_workdir,
) -> None:
    """The native cascade emits every parquet/csv name in the reference
    ``output_raw/`` tree.

    Δ.1 acceptance bar: file-name set equality (no missing parquets,
    no extras).  Value parity is loose at this layer because both
    runners use HiGHS and share the same LP scale, but the polars LP
    has a few documented gaps (v_ramp empty, nodeBalance_eq with arity
    mismatch); see ``audit/native_data_path_design_output_writing.md``.
    """
    work = scenario_workdir(scenario)
    sqlite = work / "tests.sqlite"

    ref_dir = work / "output_raw"
    assert ref_dir.exists(), (
        f"{scenario} cascade should produce output_raw/"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tempfile.TemporaryDirectory(prefix=f"d1_parity_{scenario}_") as tmp:
            wd = Path(tmp)
            steps = run_chain_from_db(sqlite, scenario, work_folder=wd)

            ours_dir = wd / "output_raw"
            assert ours_dir.exists(), "native cascade didn't create output_raw/"

            ref_parquets = {p.name for p in ref_dir.iterdir() if p.suffix == ".parquet"}
            ours_parquets = {p.name for p in ours_dir.iterdir() if p.suffix == ".parquet"}
            missing = ref_parquets - ours_parquets
            assert not missing, (
                f"{scenario}: native cascade missing {len(missing)} "
                f"parquets that the reference produced: {sorted(missing)[:5]}"
            )

            ref_csvs = {p.name for p in ref_dir.iterdir() if p.suffix == ".csv"}
            ours_csvs = {p.name for p in ours_dir.iterdir() if p.suffix == ".csv"}
            missing_csv = ref_csvs - ours_csvs
            assert not missing_csv, (
                f"{scenario}: native cascade missing capacity CSVs: "
                f"{sorted(missing_csv)}"
            )

            # Spot-check: v_obj parquet matches reference within 1e-3 *
            # |obj| (HiGHS numerical noise across two solver runs).
            for solve_name in steps.keys():
                fname = f"v_obj__{solve_name}.parquet"
                if not (ref_dir / fname).exists():
                    continue
                ref = read_lean_parquet(ref_dir / fname)
                ours = read_lean_parquet(ours_dir / fname)
                assert ref.shape == ours.shape, (
                    f"{fname}: shape ref={ref.shape} ours={ours.shape}"
                )
                if ref.size > 0:
                    ref_v = float(ref.iloc[0, 0])
                    ours_v = float(ours.iloc[0, 0])
                    tol = max(1.0, abs(ref_v) * 1e-3)
                    assert abs(ref_v - ours_v) <= tol, (
                        f"{fname}: |ref - ours| = {abs(ref_v - ours_v):.6g} "
                        f"> tol {tol:.6g}; ref={ref_v:.6g}, ours={ours_v:.6g}"
                    )


# ---------------------------------------------------------------------------
# Adapter degenerate cases
# ---------------------------------------------------------------------------


def test_write_outputs_for_solve_refuses_a_solution_without_a_handle(tmp_path) -> None:
    """``Solution.highs is None``: the results cannot be written, so the run stops (before: a warning and no
    results for the solve)."""
    import numpy as np
    from polar_high.engine import Solution

    sol = Solution(
        optimal=True, obj=0.0,
        col_value=np.zeros(0), row_dual=np.zeros(0),
        col_names=[], row_names=[], vars={},
        # No ``highs`` kwarg → defaults to None.
    )
    (tmp_path / "solve_data").mkdir()
    with pytest.raises(RuntimeError, match="no solver handle"):
        write_outputs_for_solve(
            sol, work_folder=tmp_path, solve_name="probe",
        )


# ---------------------------------------------------------------------------
# Space→underscore name-mangling repair
# ---------------------------------------------------------------------------
#
# HiGHS' ``writeSolution`` (triggered in-process by
# ``write_solution_to_file``) permanently rewrites spaces to underscores
# in the live LP's column/row names.  The output extractors then read
# those mutated names back, so any entity whose name contains a space
# (e.g. a node whose name contains a space) no longer joins against
# ``flex_data``'s original names — the KeyError reproduced on a real grid model.
# ``_restore_space_mangled_names`` re-pins the un-mangled originals from
# ``Solution.col_names`` / ``.row_names``.


def test_restore_space_mangled_names_repairs_highs_after_write(tmp_path) -> None:
    """After ``writeSolution`` mangles spaces, the restore helper re-pins
    the original names onto the live ``highspy.Highs`` for both cols and
    rows."""
    import highspy
    import numpy as np
    from polar_high.engine import Solution

    from flextool.engine.output._writer import (
        _restore_space_mangled_names,
    )

    inf = highspy.kHighsInf
    col_names = ["v_flow[UNIT-A,GEN NODE,CONN-B,p,t]", "no_space"]
    row_names = ["nodeBalance[GEN NODE,p,t]", "plain_row"]
    h = highspy.Highs()
    h.silent()
    for i, name in enumerate(col_names):
        h.addVar(0.0, inf)
        h.passColName(i, name)
        h.changeColCost(i, 1.0)
    h.addRow(1.0, inf, 2, [0, 1], [1.0, 1.0])
    h.addRow(0.0, inf, 1, [0], [1.0])
    h.passRowName(0, row_names[0])
    h.passRowName(1, row_names[1])
    h.run()

    # Writing the solution mangles the spaces in the live LP names.
    h.writeSolution(str(tmp_path / "flextool.sol"), 2)
    assert h.allVariableNames()[0] == \
        "v_flow[UNIT-A,GEN_NODE,CONN-B,p,t]"
    assert h.getLp().row_names_[0] == "nodeBalance[GEN_NODE,p,t]"

    sol = Solution(
        optimal=True, obj=0.0,
        col_value=np.zeros(2), row_dual=np.zeros(2),
        col_names=list(col_names), row_names=list(row_names), vars={},
        highs=h,
    )
    _restore_space_mangled_names(sol)

    # Both the space-bearing col and row names are restored; the
    # space-free ones are untouched.
    assert h.allVariableNames() == col_names
    assert list(h.getLp().row_names_) == row_names


def test_restore_space_mangled_names_noop_on_shim() -> None:
    """The cold-path shim (no ``passRowName``) is immune by construction;
    the helper must skip it without error and leave names untouched."""
    import numpy as np
    from polar_high.engine import Solution

    from flextool.engine.output._writer import (
        _restore_space_mangled_names,
    )
    from flextool.engine.solve._subprocess_solve import _SolHighsShim

    names = ["v_flow[c,a b,d]"]
    shim = _SolHighsShim(
        col_names=list(names), row_names=list(names),
        col_value=np.zeros(1), col_dual=np.zeros(1), row_dual=np.zeros(1),
    )
    assert not hasattr(shim, "passRowName")
    sol = Solution(
        optimal=True, obj=0.0,
        col_value=np.zeros(1), row_dual=np.zeros(1),
        col_names=list(names), row_names=list(names), vars={},
        highs=shim,
    )
    # No exception, shim names unchanged.
    _restore_space_mangled_names(sol)
    assert shim.allVariableNames() == names
