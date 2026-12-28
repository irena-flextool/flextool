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


def _has_numbers(sol, numbers: str, names: str) -> bool:
    """False when the solver returned no ``numbers`` (``row_dual`` / ``col_dual``: None or empty).  An error when the
    Solution has LP names and they are more or fewer: polar-high reads by position and sees only a family past the end."""
    values, lp_names = getattr(sol, numbers), getattr(sol, names)
    if values is None or len(values) == 0:
        return False
    if lp_names and len(lp_names) != len(values):
        raise RuntimeError(f"The solution does not line up with the LP: {len(values)} {numbers} values for "
                           f"{len(lp_names)} LP names")
    return True


def family_values(sol, name: str) -> "pl.DataFrame | None":
    """The values of the variable ``name`` (:func:`_frame`)."""
    return _frame(sol, name, lambda part: sol.value(part))


def family_reduced_costs(sol, name: str) -> "pl.DataFrame | None":
    """The reduced costs of the variable ``name`` (:func:`_frame`); None too when the solver returned none."""
    return _frame(sol, name, sol.reduced_cost) if _has_numbers(sol, "col_dual", "col_names") else None


def family_duals(sol, name: str) -> "pl.DataFrame | None":
    """``(*index columns, value)`` (index as Utf8, value Float64) of the constraint family ``name``, in LP order; None
    when the solve has no row of it, or the solver returned no duals (the result files of Gurobi, COPT and Xpress)."""
    if not _has_numbers(sol, "row_dual", "row_names"):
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


def step_hours(flex_data) -> pl.DataFrame:
    """``(d, t, hours)`` (labels Utf8): the hours that each step of the solve counts for in the costs and the energies of its
    period, step_duration · timestep_weight."""
    def values(param, name: str) -> pl.DataFrame:
        return param.frame.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8), pl.col("value").cast(pl.Float64).alias(name))

    hours = values(flex_data.p_step_duration, "hours")
    weight = getattr(flex_data, "p_timestep_weight", None)
    if weight is None or weight.frame.height == 0:
        return hours
    return (hours.join(values(weight, "__weight"), on=["d", "t"], how="left", maintain_order="left")
            .select("d", "t", hours=pl.col("hours") * pl.col("__weight").fill_null(1.0)))
