"""The output writer adapter (``flextool/engine/output/_writer.py``): a solution it cannot write."""
from __future__ import annotations

import pytest

from flextool.engine.output._writer import (
    write_outputs_for_solve,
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
