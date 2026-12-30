"""``unit.piecewise_linear_efficiency`` read from the run's input (input derivation).

:func:`parse_piecewise_curves` turns each unit's value into curve points and collects what is wrong with them,
with the messages of the design (``specs/piecewise_efficiency_final.md`` §5): the value shape (E2, E10), the load
keys (E3-E5), the efficiencies (E6), a falling fuel use (E7) and a falling incremental heat rate (E8, with the
nearest accepted curve).  The valid curves go into the long frame ``(p, d, load, eff)`` that the classifier
(``_process_method``) and the validator (``_validators.validate_piecewise_linear_inputs``) read, through the same
functions the engine uses (:mod:`flextool.engine.input._piecewise_curve`).  Whether the period of a curve is one of the
input is no matter of the reading: the validator asks for the errors with the period names (E10), while the classifier,
which comes before that error, counts the curves of every period.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import polars as pl

from flextool.engine.input._piecewise_curve import (
    CONVEX_RTOL,
    CURVE_SCHEMA,
    LOAD_ONE_TOLERANCE,
    Point,
    hull_efficiency,
    lower_hull,
    normalise_load,
    segments,
)
from flextool.input_data import MapValue
from flextool.input_derivation._validators._common import by_name

if TYPE_CHECKING:
    from collections.abc import Collection

    from flextool.input_data import InputData

CLASS = "unit"
PARAMETER = "piecewise_linear_efficiency"


class ParsedCurve(NamedTuple):
    """One curve of a value.  ``period``: None for one curve for every period.  ``points``: sorted, None for a curve with
    problems.  ``not_a_curve``: the message of a value, or of a period in it, that is not shaped as a curve;
    ``problems``: those of the points (:func:`curve_problems`)."""

    period: str | None
    points: list[Point] | None = None
    problems: tuple[str, ...] = ()
    not_a_curve: str | None = None


@dataclass(frozen=True)
class ParsedCurves:
    """The scenario's curves: ``{unit: its curves}`` of every unit with a value, the units by name and the curves in the
    order of the value."""

    by_unit: dict[str, list[ParsedCurve]]

    @property
    def frame(self) -> pl.DataFrame:
        """The valid curves ``(p, d, load, eff)``, ``d`` None for one curve for every period; also those of a period that
        the input does not have."""
        return pl.DataFrame([(unit, curve.period, load, eff) for unit, curves in self.by_unit.items() for curve in curves
                             for load, eff in curve.points or ()], schema=CURVE_SCHEMA, orient="row")

    def errors(self, unit: str, periods: Collection[str]) -> list[str]:
        """The messages of ``unit``'s value: its shape, with the period names that are not in *periods* (E2, E10), then the
        problems of each curve but those of the unknown periods."""
        shape: list[str] = []
        problems: list[str] = []
        for curve in self.by_unit.get(unit, ()):
            if curve.not_a_curve is not None:
                shape.append(curve.not_a_curve)
            elif curve.period is not None and curve.period not in periods:
                shape.append(f"unit '{unit}', parameter '{PARAMETER}': level 1 of the value is a period, but "
                             f"'{curve.period}' is not a period of the database")
            else:
                where = f"unit '{unit}'" + (f" (period {curve.period})" if curve.period is not None else "")
                problems.extend(f"{where}: {problem}" for problem in curve.problems)
        return shape + problems


def _label_path(value) -> tuple[str | None, ...]:
    """The ``index_name`` per level of a value (``()`` for a constant), the first entry of each level giving the depth
    (as the engine reader's ``_index_name_path``)."""
    out: list[str | None] = []
    while isinstance(value, MapValue):
        out.append(value.index_name or None)
        if not value.size:
            break
        value = value.at(0)
    return tuple(out)


def _g(x: float) -> str:
    return f"{x:g}"


def _eff(x: float) -> str:
    """An efficiency for a message: 3 significant digits, at least 2 decimals (0.30, 0.377)."""
    text = f"{x:.3g}"
    if "e" in text:
        return text
    decimals = len(text.split(".")[1]) if "." in text else 0
    return f"{x:.{max(decimals, 2)}f}"


def _curve_text(points: list[Point]) -> str:
    """A curve for a message, every point at full precision (``repr``), so a suggested curve pasted back into
    the database is exactly the one checked here."""
    return "{" + ", ".join(f"{float(load)!r}: {float(eff)!r}" for load, eff in points) + "}"


def curve_problems(points: list[tuple[object, object]]) -> tuple[list[str], list[Point] | None]:
    """The problems of one curve (raw ``(key, efficiency)`` pairs in authored order) and its sorted points when it
    has none.  Check order: E3-E6 (keys and efficiencies), then E7 (fuel falling), then E8 (convexity; the hull
    only for a curve that passes E7).  The texts follow the ``unit 'U' (period P): `` prefix."""
    if not points:
        return ["the curve has no points (it must end at full load, load share 1)"], None
    problems: list[str] = []
    parsed: list[Point] = []
    seen: set[float] = set()
    above_one = False
    for key, eff in points:
        try:
            load = float(key)
        except (TypeError, ValueError):
            load = math.nan
        if not (load > 0.0 and load <= 1.0 + LOAD_ONE_TOLERANCE):
            above_one = above_one or load > 1.0 + LOAD_ONE_TOLERANCE
            problems.append(f"load share '{key}' must be a number above 0 and at most 1 (the efficiency at zero "
                            "output is not defined; the fuel at zero output follows from the first point)")
            continue
        load = normalise_load(load)
        if load in seen:
            problems.append(f"load share {_g(load)} is given twice")
        seen.add(load)
        is_number = isinstance(eff, (int, float)) and not isinstance(eff, bool)
        if not is_number or not math.isfinite(eff) or eff <= 0.0:
            shown = _g(eff) if is_number else repr(eff)
            problems.append(f"efficiency at load {_g(load)} is {shown}; it must be above 0")
            continue
        parsed.append((load, float(eff)))
    # A key above 1 was already refused (E3): the curve's end is that key, so E5 would name a wrong end.
    if seen and max(seen) != 1.0 and not above_one:
        problems.append(f"the curve must end at full load (load share 1); it ends at {_g(max(seen))}")
    if problems:
        return problems, None
    pts = sorted(parsed)
    lines = segments(pts)
    for k, (alpha, _beta) in enumerate(lines):
        if alpha <= 0.0:
            (l0, e0), (l1, e1) = pts[k], pts[k + 1]
            return [f"the fuel use falls from load {_g(l0)} to {_g(l1)} (efficiency {e0!r} → {e1!r}): "
                    "more output for less fuel"], None
    for k in range(1, len(lines)):
        if lines[k][0] < lines[k - 1][0] * (1.0 - CONVEX_RTOL):
            hull = lower_hull(pts)
            kept = set(hull)
            raised = ", ".join(f"at load {_g(load)} from {_eff(eff)} to {_eff(hull_efficiency(hull, load))}"
                               for load, eff in pts if (load, eff) not in kept)
            return [f"the extra fuel per extra output falls from {lines[k - 1][0]:.3g} (load {_g(pts[k - 1][0])}–"
                    f"{_g(pts[k][0])}) to {lines[k][0]:.3g} (load {_g(pts[k][0])}–{_g(pts[k + 1][0])}) for the curve "
                    f"{_curve_text(pts)}; a linear model cannot use such a curve. Nearest accepted curve: "
                    f"{_curve_text(hull)} (it raises the efficiency {raised})"], None
    return [], pts


def curves_of_value(value, unit: str) -> list[ParsedCurve]:
    """The curves of the ``piecewise_linear_efficiency`` *value* of ``unit``, in its order; a value whose shape is not
    that of a curve or a curve per period gives one entry with the message."""
    from flextool.engine.input._param_shapes import entity_label_path_error

    path = _label_path(value)
    shape_error = entity_label_path_error(CLASS, PARAMETER, {(unit,): path})
    if shape_error is not None:
        return [ParsedCurve(None, not_a_curve=shape_error.rstrip("."))]

    def curve(period: str | None, points: MapValue) -> ParsedCurve:
        problems, valid = curve_problems(list(zip(points.indexes, points.values)))
        return ParsedCurve(period, valid, tuple(problems))

    if len(path) == 1:
        return [curve(None, value)]
    out = []
    for period, sub in zip(map(str, value.indexes), value.values):
        if not isinstance(sub, MapValue) or any(isinstance(v, MapValue) for v in sub.values):
            out.append(ParsedCurve(period, not_a_curve=f"unit '{unit}', parameter '{PARAMETER}': the value for period "
                                                       f"{period} is not a curve (a map over load shares)"))
        else:
            out.append(curve(period, sub))
    return out


def parse_piecewise_curves(data: InputData) -> ParsedCurves:
    """The ``unit.piecewise_linear_efficiency`` curves of *data*."""
    return ParsedCurves({unit: curves_of_value(value, unit)
                         for unit, value in sorted(by_name(data, CLASS, PARAMETER).items())})
