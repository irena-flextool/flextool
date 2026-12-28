"""The solved LP as long polars frames ``(*index columns, value)``: what the result writers and the engine reports read.

The index columns come from the variable's own frame in the ``Solution``, never from rendered LP names, so any character
may stand in an entity name."""
from __future__ import annotations

import polars as pl

#: A decision that the LP keeps as one variable of the processes and one of the storage nodes, under the one name the
#: result files have.  A node may have the name of a process; the two then have a row each here.
SPLIT_FAMILIES: dict[str, tuple[str, str]] = {"v_invest": ("v_invest_p", "v_invest_n"),
                                              "v_divest": ("v_divest_p", "v_divest_n")}


def family_values(sol, name: str) -> "pl.DataFrame | None":
    """``(*dims, value)`` of the variable ``name`` (index columns as Utf8, value Float64), in LP order; None when the
    solve has no column of it.  A name of :data:`SPLIT_FAMILIES` gives both parts, the processes first, with the index
    column names of the first part that is there."""
    parts: list[pl.DataFrame] = []
    for part in SPLIT_FAMILIES.get(name, (name,)):
        if part not in getattr(sol, "_vars", {}):
            continue
        frame = sol.value(part)
        if frame is not None and frame.height > 0:
            names = parts[0].columns if parts else frame.columns
            parts.append(frame.select(pl.col(c).cast(pl.Float64 if c == "value" else pl.Utf8).alias(n)
                                      for c, n in zip(frame.columns, names)))
    if len(parts) < 2:
        return parts[0] if parts else None
    return pl.concat(parts, how="vertical")


def variable_frame(sol, name: str, dims: tuple[str, ...]) -> pl.DataFrame:
    """:func:`family_values` with the index columns named ``dims``; an empty frame when the solve has no column of it."""
    frame = family_values(sol, name)
    if frame is None:
        return pl.DataFrame(schema={**dict.fromkeys(dims, pl.Utf8), "value": pl.Float64})
    if frame.width != len(dims) + 1:
        raise ValueError(f"variable '{name}' has the index ({', '.join(frame.columns[:-1])}), not ({', '.join(dims)})")
    return frame.rename(dict(zip(frame.columns, dims)))
