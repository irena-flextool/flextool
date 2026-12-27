"""A hand-built solved LP for the tests of the result writers: a real :class:`polar_high.Solution` whose variables and
constraint duals are written down in the test."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import polars as pl
from polar_high.engine import Solution, Var

#: ``family name -> (index columns, rows (*index values, number))``, in LP order.
Families = Mapping[str, tuple[Sequence[str], Sequence[tuple]]]


def _names(family: str, rows: Sequence[tuple]) -> list[str]:
    """The LP names polar-high gives the rows of a family: ``family[i1,i2,...]``."""
    return [f"{family}[{','.join(str(x) for x in row[:-1])}]" for row in rows]


def hand_solution(variables: Families | None = None, *, reduced_costs: Mapping[str, Sequence[float]] | None = None,
                  duals: Families | None = None, obj: float = 0.0) -> Solution:
    """The Solution with the values of ``variables`` and the constraint duals ``duals``; ``reduced_costs``: per variable
    family one number per row (0 for a family left out).  ``obj``: the objective, constant included, in solver units."""
    frames: dict[str, Var] = {}
    values: list[float] = []
    costs: list[float] = []
    col_names: list[str] = []
    for name, (dims, rows) in (variables or {}).items():
        frame = pl.DataFrame([row[:-1] for row in rows], schema=dict.fromkeys(dims, pl.Utf8), orient="row")
        ids = pl.Series("col_id", range(len(values), len(values) + len(rows)), dtype=pl.Int64)
        frames[name] = Var(name, tuple(dims), frame.with_columns(ids))
        values += [float(row[-1]) for row in rows]
        costs += [float(c) for c in (reduced_costs or {}).get(name, [0.0] * len(rows))]
        col_names += _names(name, rows)
    row_names: list[str] = []
    row_dual: list[float] = []
    for name, (_dims, rows) in (duals or {}).items():
        row_names += _names(name, rows)
        row_dual += [float(row[-1]) for row in rows]
    return Solution(optimal=True, obj=obj, col_value=np.array(values, dtype=float), row_dual=np.array(row_dual, dtype=float),
                    col_dual=np.array(costs, dtype=float), col_names=col_names, row_names=row_names, vars=frames)
