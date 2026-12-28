"""The output writer adapter (``flextool/engine/output/_writer.py``): a solution it cannot write."""
from __future__ import annotations

import pytest

from flextool.engine.output._writer import (
    write_outputs_for_solve,
)
from flextool.process_outputs.roll_store import RollStore
from tests._support.solutions import hand_solution


# ---------------------------------------------------------------------------
# Adapter degenerate cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("released", ["handle", "variables"])
def test_write_outputs_for_solve_refuses_a_released_solution(tmp_path, released) -> None:
    """The cascade drops the solver handle or the variables of a solve it has finished with: its results cannot be
    written, so the run stops.  Without the variables every table would be written, empty."""
    sol = hand_solution({"v_state": (("n", "d", "t"), [("nA", "d1", "t1", 1.0)])})
    sol.highs = object()
    if released == "handle":
        sol.highs = None
    else:
        sol.release_frames()
    (tmp_path / "solve_data").mkdir()
    with pytest.raises(RuntimeError, match="solve 'probe' has been released"):
        write_outputs_for_solve(sol, work_folder=tmp_path, store=RollStore(tmp_path / "output_raw"), solve_name="probe")
    assert not (tmp_path / "output_raw").exists()
