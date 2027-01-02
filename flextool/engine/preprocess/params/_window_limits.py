"""The window limits read from the database: the window flow limits of a flow group and the user constraints per
window (``model/_window_rows.py``).

* ``flowGroup.flow_window`` [h] (constant or period) with ``max_window_flow`` / ``min_window_flow`` [MW] (constant,
  period, time or period + time): a limit without its window, or a window without a limit, is a configuration error
  naming the group.  ``inf`` (max) / ``-inf`` (min) is no limit for a window whose first step has it; the rows are
  kept (the consumer and the carry read the value at each window's first step, also where every other value of the
  solve is ``inf``).
* ``constraint.constraint_period_method`` *window_total* with ``constraint.constraint_window`` [h]: the constant of
  such a constraint may also be a time series (the value at each window's first step); ``inf`` (less_than) /
  ``-inf`` (greater_than) is no row for that window, another infinity an error.  The other constraints read their
  constant as before (``_direct._constraints.p_constraint_constant_from_source``, which leaves the window_total constraints out).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._param_shapes import _view_without, resolve_param_shape
from flextool.engine.input._limit_coverage import PeriodNeed, require_period_coverage_time
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.params._windows import window_length

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

FLOW_WINDOW = "flow_window"
CONSTRAINT_WINDOW = "constraint_window"
WINDOW_TOTAL = "window_total"
#: The window flow limits: ``parameter -> the side it limits``.
WINDOW_FLOW_LIMITS: dict[str, str] = {"max_window_flow": "upper", "min_window_flow": "lower"}


def names_with_value(source: "InputSource", entity_class: str, name: str) -> set[str]:
    """The entities of ``entity_class`` with an explicit value of ``name`` (the parameter has no default)."""
    try:
        frame = source.parameter(entity_class, name)
    except KeyError:
        return set()
    if frame is None or frame.height == 0 or "name" not in frame.columns:
        return set()
    return set(frame.filter(pl.col("value").is_not_null()).get_column("name").cast(pl.Utf8).to_list())


def window_total_constraints(source: "InputSource") -> list[str]:
    """The constraints whose ``constraint_period_method`` is *window_total*, sorted."""
    try:
        frame = source.parameter("constraint", "constraint_period_method")
    except KeyError:
        return []
    if frame.height == 0:
        return []
    return sorted(set(frame.filter(pl.col("value").cast(pl.Utf8) == WINDOW_TOTAL)
                      .get_column("name").cast(pl.Utf8).to_list()))


def _check_pairs(source: "InputSource", window_cns: list[str]) -> None:
    """A window limit without its window length, or a window length without a limit: error naming the entities."""
    windows = names_with_value(source, "flowGroup", FLOW_WINDOW)
    limits = set().union(*(names_with_value(source, "flowGroup", name) for name in WINDOW_FLOW_LIMITS))
    problems = [f"flowGroup '{g}': max_window_flow / min_window_flow without flow_window"
                for g in sorted(limits - windows)]
    problems += [f"flowGroup '{g}': flow_window without max_window_flow or min_window_flow"
                 for g in sorted(windows - limits)]
    lengths = names_with_value(source, "constraint", CONSTRAINT_WINDOW)
    problems += [f"constraint '{cn}': constraint_period_method window_total without constraint_window"
                 for cn in window_cns if cn not in lengths]
    problems += [f"constraint '{cn}': constraint_window without constraint_period_method window_total"
                 for cn in sorted(lengths - set(window_cns))]
    if problems:
        raise FlexToolConfigError("; ".join(problems) + ". A window limit needs both its window length (hours) and "
                                  "its limit.")


def _window_constant(source: "InputSource", window_cns: list[str], dt: pl.DataFrame,
                     need: PeriodNeed) -> "Param | None":
    """``constraint.constant`` of the window_total constraints (``(cn, [d], [t])``, the authored dims), read on a
    view without the other constraints' values; an infinity on the side that is not "no row" (``inf`` of a
    greater_than or equal constraint, ``-inf`` of a less_than or equal one) is an error."""
    from flextool.engine.preprocess.params._direct import constraint_sense_from_source

    others = frozenset((cn,) for cn in names_with_value(source, "constraint", "constant") if cn not in set(window_cns))
    view = _view_without(source, "constraint", "constant", others, "window_total_constant") if others else source
    param = require_period_coverage_time(resolve_param_shape(view, "constraint", "constant", period_filter=dt), "cn",
                                         dt, entity_class="constraint", parameter_name="constant", need_periods=need)
    if param is None:
        return None
    frame = param.frame
    frame = frame.filter(pl.col("cn").cast(pl.Utf8).is_in(window_cns))
    senses = dict(constraint_sense_from_source(source).select(pl.col("cn").cast(pl.Utf8),
                                                              pl.col("sense").cast(pl.Utf8)).iter_rows())
    value = pl.col("value").cast(pl.Float64)
    mixed = sorted(set(frame.filter(value.is_nan()).get_column("cn").cast(pl.Utf8).to_list()))
    if mixed:
        raise FlexToolConfigError(
            "; ".join(f"constraint '{cn}', parameter 'constant'" for cn in mixed)
            + ": the constant has no value (NaN) in a time step, e.g. a solve step of new_stepduration that "
              "combines inf and -inf, which have no mean.")
    bad = sorted({str(cn) for cn, v in frame.filter(value.is_infinite()).select(pl.col("cn").cast(pl.Utf8), value)
                  .iter_rows()
                  if not ((v > 0 and senses.get(str(cn)) == "less_than")
                          or (v < 0 and senses.get(str(cn)) == "greater_than"))})
    if bad:
        raise FlexToolConfigError(
            "; ".join(f"constraint '{cn}', parameter 'constant'" for cn in bad)
            + ": an infinite constant means no row for that window only with inf on a less_than or -inf on a "
              "greater_than constraint.")
    return Param(param.dims, frame) if frame.height > 0 else None


def apply_window_limits(source: "InputSource", flex_data, dt: "pl.DataFrame | None", need: PeriodNeed) -> None:
    """Set the window-limit fields of ``flex_data``: ``pg_flow_window`` (g, d), ``pdt_max_window_flow`` /
    ``pdt_min_window_flow`` (g, [d], [t]), ``constraint_window_total`` (cn,), ``pc_constraint_window`` (cn, d) and
    ``pdt_constraint_window_constant`` (cn, [d], [t])."""
    window_cns = window_total_constraints(source)
    _check_pairs(source, window_cns)
    if dt is None or dt.height == 0:
        return
    flex_data.pg_flow_window = window_length(source, "flowGroup", FLOW_WINDOW, "g", dt)
    for name, side in WINDOW_FLOW_LIMITS.items():
        setattr(flex_data, f"pdt_{name}", require_period_coverage_time(
            resolve_param_shape(source, "flowGroup", name, period_filter=dt), "g", dt, entity_class="flowGroup",
            parameter_name=name, need_periods=need, limit_side=side))
    if window_cns:
        flex_data.constraint_window_total = pl.DataFrame({"cn": window_cns}, schema={"cn": pl.Utf8})
        flex_data.pc_constraint_window = window_length(source, "constraint", CONSTRAINT_WINDOW, "cn", dt)
        flex_data.pdt_constraint_window_constant = _window_constant(source, window_cns, dt, need)


__all__ = ["CONSTRAINT_WINDOW", "FLOW_WINDOW", "WINDOW_FLOW_LIMITS", "WINDOW_TOTAL", "apply_window_limits",
           "names_with_value", "window_total_constraints"]
