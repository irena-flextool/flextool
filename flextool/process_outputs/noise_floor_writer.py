"""The noise thresholds of a solve's variable families, written beside its variables for the derived results.

:func:`write_v_noise_floor` is a custom writer of :func:`.read_highs_solution.write_all_variables`; the thresholds
come from ``engine.output._solution_noise.snap_solution`` and are read back as ``v.noise_floor`` /
``v.noise_floor_d`` (:mod:`.read_variables`, :mod:`._solver_noise`).
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from flextool.process_outputs.read_highs_solution import (
    _load_canonical_d_order,
    _load_canonical_dt_order,
    _load_realized_invest_periods_list,
    _load_realized_list,
)

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs.roll_store import RollBlock


def write_v_noise_floor(
    noise_floors: "object",
    *,
    solve_name: str,
    block: "RollBlock",
    flex_data: "FlexData | None" = None,
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    provider: "object | None" = None,
) -> None:
    """Write ``v_noise_floor`` (rows ``(solve, period, time)``: the solve's realized steps) and
    ``v_noise_floor_d`` (rows ``(solve, period)``: its realized investment periods), columns
    ``variable``: the threshold below which a value of each variable family of the solve was set to 0
    (``NoiseFloors.family``, model units), the same on every row.  The derived results build their own floors
    from them (:mod:`flextool.process_outputs._solver_noise`); after the realizing-solve dedup each step and
    period has the floors of the solve that realized it."""
    family = dict(sorted(getattr(noise_floors, "family", {}).items()))
    columns = pd.Index(list(family), name="variable")
    values = np.array(list(family.values()), dtype=float)
    dt = _load_canonical_dt_order(solve_name, flex_data=flex_data)
    if dt is None and realized_dispatch_csv is not None:
        dt = _load_realized_list(realized_dispatch_csv, provider=provider)
    periods = _load_realized_invest_periods_list(realized_periods_csv, provider=provider)
    if periods is None:
        periods = _load_canonical_d_order(solve_name, flex_data=flex_data)
    for name, rows, names in (
        ("v_noise_floor", [(solve_name, d, t) for d, t in (dt or [])], ["solve", "period", "time"]),
        ("v_noise_floor_d", [(solve_name, d) for d in (periods or [])], ["solve", "period"]),
    ):
        index = pd.MultiIndex.from_tuples(rows, names=names) if rows else pd.MultiIndex.from_tuples([], names=names)
        frame = pd.DataFrame(np.broadcast_to(values, (len(rows), values.shape[0])).copy(), index=index,
                             columns=columns)
        block.variable(name, frame)
