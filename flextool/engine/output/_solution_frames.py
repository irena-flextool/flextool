"""The solved LP as long polars frames ``(*index columns, value)``: what the result writers and the engine reports read.

The index columns are those of the variable's or the constraint's own frame in the ``Solution``, never parsed from LP names."""
from __future__ import annotations

import polars as pl

#: A decision that the LP keeps as one variable of the processes and one of the storage nodes, under the one name the
#: result files have.  A node may have the name of a process; the two then have a row each here.
SPLIT_FAMILIES: dict[str, tuple[str, str]] = {"v_invest": ("v_invest_p", "v_invest_n"),
                                              "v_divest": ("v_divest_p", "v_divest_n")}


def _frame(sol, name: str, read) -> "pl.DataFrame | None":
    """``(*index columns, value)`` (index as Utf8, value Float64) of the variable ``name``, in LP order; None when the
    solve has no column of it.  ``read`` gives ``(*index columns, number)`` of one LP variable.  A name of
    :data:`SPLIT_FAMILIES` gives both parts, the processes first, with the index column names of the first part that is
    there."""
    parts: list[pl.DataFrame] = []
    for part in SPLIT_FAMILIES.get(name, (name,)):
        if part not in getattr(sol, "_vars", {}):
            continue
        frame = _named(read(part), parts[0].columns if parts else None)
        if frame is not None:
            parts.append(frame)
    if len(parts) < 2:
        return parts[0] if parts else None
    return pl.concat(parts, how="vertical")


def _named(frame: "pl.DataFrame | None", names: "list[str] | None" = None) -> "pl.DataFrame | None":
    """``frame`` ``(*index columns, number)`` with Utf8 index and Float64 ``value`` columns, named ``names``; None
    without rows."""
    if frame is None or frame.height == 0:
        return None
    *index, number = frame.columns
    return frame.select(*(pl.col(c).cast(pl.Utf8).alias(n) for c, n in zip(index, names or index)),
                        pl.col(number).cast(pl.Float64).alias("value"))


def _none(numbers) -> bool:
    return numbers is None or len(numbers) == 0


def family_values(sol, name: str) -> "pl.DataFrame | None":
    """The values of the variable ``name`` (:func:`_frame`)."""
    return _frame(sol, name, lambda part: sol.value(part))


def family_reduced_costs(sol, name: str) -> "pl.DataFrame | None":
    """The reduced costs of the variable ``name`` (:func:`_frame`); None too when the solver returned none."""
    return None if _none(sol.col_dual) else _frame(sol, name, sol.reduced_cost)


def family_duals(sol, name: str) -> "pl.DataFrame | None":
    """``(*index columns, value)`` (index as Utf8, value Float64) of the constraint family ``name``, in LP order; None
    when the solve has no row of it, or the solver returned no duals (the result files of Gurobi, COPT and Xpress)."""
    if _none(sol.row_dual):
        return None
    try:
        return _named(sol.dual(name))
    except KeyError:
        return None


def variable_frame(sol, name: str, dims: tuple[str, ...]) -> pl.DataFrame:
    """:func:`family_values` with the index columns named ``dims``; an empty frame when the solve has no column of it."""
    frame = family_values(sol, name)
    if frame is None:
        return pl.DataFrame(schema={**dict.fromkeys(dims, pl.Utf8), "value": pl.Float64})
    if frame.width != len(dims) + 1:
        raise ValueError(f"variable '{name}' has the index ({', '.join(frame.columns[:-1])}), not ({', '.join(dims)})")
    return frame.rename(dict(zip(frame.columns, dims)))
