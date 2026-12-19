"""The window lengths of the time-window features (``storage_balance_window``, ``storage_max_advance_time``,
``storage_max_delay_time``), read from the database.

``storage.<parameter>`` reaches the engine as ``node.<parameter>`` of the storage's state node
(``input/_storage_view.NODE_PARAMETERS``); ``group.<parameter>`` acts on the group's storages (``group__storage`` →
``group__storage_node``).  Each is constant or period ([h], ``_param_shapes``); a missing or ``inf`` value is no
window, a value that is not positive is a configuration error.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import alias_to_axis
from flextool.engine.input._param_shapes import broadcast_to_period, resolve_param_shape
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

BALANCE_WINDOW = "storage_balance_window"
#: The max holding time parameters and the FlexData fields of their node (n, d) and group (g, d) values.
HOLDING = {"storage_max_advance_time": ("p_storage_max_advance_time", "pg_storage_max_advance_time"),
           "storage_max_delay_time": ("p_storage_max_delay_time", "pg_storage_max_delay_time")}


def window_length(source: "InputSource", entity_class: str, name: str, dim: str,
                  dt: "pl.DataFrame | None") -> Param | None:
    """``Param((dim, "d"))``: the window length [h] of ``entity_class.name`` per entity and period of ``dt``; None
    when no entity has a finite value.  A value that is not positive raises :class:`FlexToolConfigError`."""
    if dt is None or dt.height == 0:
        return None
    param = broadcast_to_period(resolve_param_shape(source, entity_class, name, period_filter=dt), dim, dt)
    if param is None:
        return None
    frame = param.frame.collect() if isinstance(param.frame, pl.LazyFrame) else param.frame
    frame = frame.with_columns(pl.col("value").cast(pl.Float64))
    if "d" not in param.dims:   # a constant: every period of the solve
        frame = frame.join(dt.select("d").unique(maintain_order=True), how="cross")
    bad = frame.filter(pl.col("value") <= 0.0)
    if bad.height > 0:
        row = bad.row(0, named=True)
        raise FlexToolConfigError(
            f"{entity_class} '{row[dim]}': {name} {row['value']} is not positive (a window is a length in hours; "
            f"leave it empty for no window).")
    frame = frame.filter(pl.col("value").is_not_null() & pl.col("value").is_finite())
    if frame.height == 0:
        return None
    frame = frame.select(dim, "d", "value").sort(dim, "d")
    return Param((dim, "d"), frame)


def group_storage_members(source: "InputSource", groups: "list[Param | None]") -> pl.DataFrame | None:
    """``(g, n)``: the storage state nodes of each group of ``groups`` (``group__storage_node``); None without one."""
    groups = [g for g in groups if g is not None]
    if not groups:
        return None
    try:
        links = source.entities("group__storage_node")
    except KeyError:
        return None
    if links is None or links.height == 0:
        return None
    out = (links.select(alias_to_axis("group", "g"), alias_to_axis("node", "n"))
           .filter(pl.col("g").cast(pl.Utf8).is_in(sorted({str(g) for p in groups for g in p.frame["g"].to_list()})))
           .unique().sort("g", "n"))
    return out if out.height > 0 else None


def apply_window_lengths(source: "InputSource", flex_data, dt: "pl.DataFrame | None") -> None:
    """Set the window-length fields of ``flex_data``: ``p_storage_balance_window`` (n, d),
    ``pg_storage_balance_window`` (g, d), the max holding times of :data:`HOLDING` (n, d) / (g, d) and the storages of
    those groups, ``group_storage_member`` (g, n)."""
    flex_data.p_storage_balance_window = window_length(source, "node", BALANCE_WINDOW, "n", dt)
    groups = [window_length(source, "group", BALANCE_WINDOW, "g", dt)]
    flex_data.pg_storage_balance_window = groups[0]
    for name, (node_field, group_field) in HOLDING.items():
        setattr(flex_data, node_field, window_length(source, "node", name, "n", dt))
        groups.append(window_length(source, "group", name, "g", dt))
        setattr(flex_data, group_field, groups[-1])
    flex_data.group_storage_member = group_storage_members(source, groups)


__all__ = ["BALANCE_WINDOW", "HOLDING", "apply_window_lengths", "group_storage_members", "window_length"]
