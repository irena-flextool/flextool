"""The flows after each outage of N-1 security, from a solution."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from flextool.engine.output._coarse_flows import net_flow_values

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

_ARC = ("p", "source", "sink")


def _named(frame: pl.DataFrame, *columns: str) -> pl.DataFrame:
    """*columns* of *frame*, the labels as Utf8."""
    return frame.select(pl.col(c) if frame.schema[c].is_numeric() else pl.col(c).cast(pl.Utf8) for c in columns)


class _Steps:
    """The realized steps of a solve, with the case (the lines in service) of each."""

    def __init__(self, d: "FlexData", realized: "pl.DataFrame | None") -> None:
        steps = _named(d.dt, "d", "t").join(_named(d.n_1_case, "d", "t", "c"), on=["d", "t"], how="left", maintain_order="left")
        if realized is not None:
            steps = steps.join(realized.rename({"period": "d", "time": "t"}), on=["d", "t"], how="semi", maintain_order="left")
        self.frame = steps.with_row_index("step")
        self.of_case: dict[tuple[str, int], np.ndarray] = {
            key: group["step"].to_numpy() for key, group in self.frame.group_by("d", "c", maintain_order=True)}

    def grid(self, frame: "pl.DataFrame | None", labels: pl.DataFrame, value: str = "value", per: tuple[str, ...] = ("d", "t")) -> np.ndarray:
        """``[label, step]``: the *value* of *frame* (the columns of *labels*, and *per*: ``d``, ``t``, or ``d`` alone for a value per
        period), 0 where it has none."""
        out = np.zeros((labels.height, self.frame.height))
        if frame is None or frame.height == 0:
            return out
        cells = (_named(frame, *labels.columns, *per, value).join(labels.with_row_index("label"), on=labels.columns)
                 .join(self.frame.select("step", *per), on=per))
        out[cells["label"].to_numpy(), cells["step"].to_numpy()] = cells[value].to_numpy()
        return out


def _arc_flows(d: "FlexData", sol: "Solution", steps: _Steps, arcs: pl.DataFrame) -> np.ndarray:
    """``[arc, step]`` MW of the flow arcs *arcs* ``(p, source, sink)``, from source to sink."""
    flow = net_flow_values(sol, d)
    if flow is None:
        return np.zeros((arcs.height, steps.frame.height))
    size = _named(d.p_unitsize.frame, "p", "value").rename({"value": "size"})
    flow = (_named(flow, *_ARC, "d", "t", "value").join(arcs, on=_ARC, how="semi").join(size, on="p")
            .with_columns(value=pl.col("value") * pl.col("size")))
    return steps.grid(flow, arcs)
