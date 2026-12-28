"""§3.15 — the delay of units: the delay distributions, ``p_process_delay_weight``, ``process_delayed__duration``
(:func:`apply_delay_params`), and the time shift ``dtt__delay_duration`` with the realized inflow from before the
solve ``p_delay_history_input`` (:func:`apply_delay_shifts`)."""
from __future__ import annotations

import bisect
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import schema_dtype
from flextool.engine.input._constants import HOURS_PER_YEAR

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

from flextool.engine.preprocess.params._derived._scope import _enums, _try_param


# ---------------------------------------------------------------------------
# §3.15 — Delay
# ---------------------------------------------------------------------------


def _delay_distributions_from_source(
    source: "InputSource",
) -> tuple[dict[tuple[str, str], float],
            set[tuple[str, str]],
            set[str]] | None:
    """Read ``unit.delay`` from the source and classify into:

    * ``weighted`` — (p, td) → weight when value is a 1d_map.  These are
      multi-duration distributions.
    * ``single`` — (p, td) when value is a scalar.  Single delay duration.
    * ``processes`` — set of all delayed processes (union of both).

    Returns ``None`` if no delays are defined.

    ``connection.delay`` is not read: connection delay is not implemented
    and is ignored (``input_derivation`` warns about it), so a connection
    is modelled exactly as without a delay.

    flextool's input writer (input_writer.py:638-648) emits the same
    distinction via ``filter_in_type``: 1d_map → ``p_process_delay_weighted``,
    scalar → ``process_delay_single``.
    """
    weighted: dict[tuple[str, str], float] = {}
    single: set[tuple[str, str]] = set()
    processes: set[str] = set()
    found_any = False
    for ec in ("unit",):
        df = _try_param(source, ec, "delay")
        if df is None or df.height == 0:
            continue
        found_any = True
        cols = df.columns
        # Distinguish 1d_map shape (entity, key, value — three cols) from
        # scalar shape (entity, value — two cols).  The SpineDbReader
        # uses generic key names for 1d_map (typically `constraint` or
        # similar from the shape registry); we detect by column count.
        if len(cols) >= 3:
            # 1d_map: name, <key>, value.
            key_col = next((c for c in cols
                              if c not in ("name", "value")),
                            None)
            if key_col is None:
                continue
            for row in df.iter_rows(named=True):
                p = row["name"]
                kv = row[key_col]
                v = row["value"]
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                # The CSV writer formats the delay duration via
                # repr(float(x)), so the string key matches when we
                # round-trip via float.
                try:
                    td = repr(float(kv))
                except (TypeError, ValueError):
                    td = str(kv)
                weighted[(p, td)] = fv
                processes.add(p)
        else:
            # Scalar entry — value IS the delay duration.
            for row in df.iter_rows(named=True):
                p = row["name"]
                v = row["value"]
                if v is None:
                    continue
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    continue
                # 0 and negative durations don't activate delay.
                if fv <= 0.0:
                    continue
                td = repr(fv)
                single.add((p, td))
                processes.add(p)
    if not found_any:
        return None
    return weighted, single, processes


def p_process_delay_weight_from_source(
    source: "InputSource",
) -> "Param | None":
    """Per-(p, td) delay weight.

    Algorithm — mirror of
    ``preprocessing/process_arc_unions.py:write_p_process_delay_weight:2105-2141``::

        p_process_delay_weight[p, td] = 1.0 if (p, td) ∈ process_delay_single
                                         else p_process_delay_weighted[p, td]

    The set ``process_delayed__duration`` is the union of the two sources;
    every row in that set produces an output value.

    Returns ``None`` when no delays are defined (no fixture rows on
    either source).
    """
    info = _delay_distributions_from_source(source)
    if info is None:
        return None
    weighted, single, _ = info
    rows: list[tuple[str, float, float]] = []
    # Order: weighted entries first, then single-only (mirrors flextool's
    # union which preserves first-occurrence order across the two sources).
    seen: set[tuple[str, str]] = set()
    for (p, td), v in weighted.items():
        rows.append((p, float(td), 1.0 if (p, td) in single else v))
        seen.add((p, td))
    for (p, td) in single:
        if (p, td) not in seen:
            rows.append((p, float(td), 1.0))
    if not rows:
        return None
    out = pl.DataFrame(rows, schema={"p": schema_dtype(_enums, "p"),
                                       "td": pl.Float64,
                                       "value": pl.Float64},
                       orient="row")
    return Param(("p", "td"), out)


def process_delayed__duration_from_weight(
    p_process_delay_weight: "Param | None",
) -> pl.DataFrame | None:
    """``process_delayed__duration`` ``(p, td)`` — the delay durations of
    each delayed process (flextool.mod ``process_delay_weighted ∪
    process_delay_single``).

    Built from the keys of ``p_process_delay_weight`` (non-zero weights),
    i.e. from the same ``_delay_distributions_from_source`` read as the
    weights and ``dtt__delay_duration``: a scalar ``delay`` gives
    ``(p, delay)`` and a map gives one row per duration.  ``td`` therefore
    has exactly the dtype and values of ``p_process_delay_weight.td`` and
    ``dtt__delay_duration.td`` (Float64), which ``_delay.delayed_input_expr``
    joins on.  (A separate map-only reader used to produce this set: a
    scalar ``delay`` got no rows, the delayed unit lost all its input
    terms and was forced to zero output.)

    Returns ``None`` when no process is delayed.
    """
    if p_process_delay_weight is None or p_process_delay_weight.frame.height == 0:
        return None
    out = (p_process_delay_weight.frame
           .filter(pl.col("value") != 0.0)
           .select("p", "td")
           .sort("p", "td"))
    return out if out.height > 0 else None




def apply_delay_params(flex_data: object, source: "InputSource") -> None:
    """Set ``p_process_delay_weight`` and ``process_delayed__duration`` from one read of ``unit.delay`` (a connection
    ``delay`` is ignored), so their ``td`` labels are identical.

    Solve-agnostic: :func:`apply_derived_g` calls it, and so does the synthetic (rolling) sub-solve path in
    ``flex_data._db_overrides._apply_db_overrides``, which skips the derived passes.  The time shift over the
    sub-solve's steps (:func:`apply_delay_shifts`) comes at the end of the load, when its window fractions are known.
    """
    flex_data.p_process_delay_weight = p_process_delay_weight_from_source(source)
    flex_data.process_delayed__duration = (
        process_delayed__duration_from_weight(flex_data.p_process_delay_weight))


# ---------------------------------------------------------------------------
# The time shift of the sub-solve
# ---------------------------------------------------------------------------

_EPS = 1e-9
#: The columns of the realized inflow history a sub-solve reads (``handoff/delay_history``,
#: ``solve._realized_delay.delay_history``): per delayed input arc and base period, each realized cell before the
#: solve's first step there, ``lag`` hours from the cell's end to that step (the cells laid back to back).
HISTORY_COLUMNS = ("process", "source", "period", "lag", "duration", "value")


def _steps_by_period(dt: pl.DataFrame, step_duration: Param) -> dict[str, list[tuple[str, float]]]:
    """``{period: [(step, duration h), ...]}`` in the solve order of ``dt``."""
    duration = {(d, t): float(v) for d, t, v in step_duration.frame.select(
        pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows()}
    out: dict[str, list[tuple[str, float]]] = {}
    for d, t in dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).iter_rows():
        out.setdefault(d, []).append((t, duration[(d, t)]))
    return out


def _whole_periods(flex_data, steps: dict, split: set[str]) -> set[str]:
    """The periods the sub-solve holds whole (``p_window_fraction`` 1; every period without the parameter) and
    realizes whole or not at all, not a split realization roll's label or branch period.  A roll whose horizon holds
    the period but whose jump realizes a part of it holds it in part: the next roll continues the period."""
    wf = getattr(flex_data, "p_window_fraction", None)
    frac = ({} if wf is None else
            dict(wf.frame.select(pl.col("d").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows()))
    realized = getattr(flex_data, "realized_dispatch", None)
    count: dict[str, int] = {}
    if realized is not None and realized.height > 0:
        for d, n in (realized.select(pl.col(realized.columns[0]).cast(pl.Utf8).alias("d"),
                                     pl.col(realized.columns[1]).cast(pl.Utf8).alias("t")).unique()
                     .group_by("d").len().iter_rows()):
            count[d] = n
    # By its own hours too: a window can hold all that counts of a period (p_window_fraction 1) without its steps of
    # weight 0.
    share = getattr(flex_data, "p_period_share", None)
    if wf is not None and share is not None:
        hours = {d: sum(h for _t, h in cells) / HOURS_PER_YEAR for d, cells in steps.items()}
        for d, s in share.frame.select(pl.col("d").cast(pl.Utf8), pl.col("value").cast(pl.Float64)).iter_rows():
            if d in hours and s > 0.0:
                frac[d] = min(frac.get(d, 1.0), hours[d] / s)
    return {d for d in steps if d not in split and frac.get(d, 1.0) >= 1.0 - _EPS
            and count.get(d, 0) in (0, len(steps[d]))}


def _paths(flex_data, steps: dict) -> dict[str, list[tuple[str, str, float, float]]]:
    """``{sink period: [(period, step, start h, end h), ...]}``: the source steps of each period on one clock that
    starts at the first of them (cumulative durations in solve order; a gap between time blocks is not counted).  A
    split realization roll's branch period continues its label's jump: its path is the label's steps, then its own."""
    from flextool.engine.preprocess._step_relations import labels_with_steps

    label_of = {f: p for p, fs in labels_with_steps(flex_data).items() for f in fs}
    out = {}
    for d in steps:
        cells, hour = [], 0.0
        for period in ([label_of[d]] if d in label_of and label_of[d] in steps else []) + [d]:
            for t, dur in steps[period]:
                cells.append((period, t, hour, hour + dur))
                hour += dur
        out[d] = cells
    return out


def _overlaps(sinks: list[tuple[str, float, float]], starts: list[float], lo: float, hi: float):
    """``(step, share)`` of each sink step ``(step, start, end)`` that ``[lo, hi)`` overlaps: the overlap over the
    sink step's duration."""
    i = max(bisect.bisect_right(starts, lo + _EPS) - 1, 0)
    while i < len(sinks) and sinks[i][1] < hi - _EPS:
        t, a, b = sinks[i]
        overlap = min(b, hi) - max(a, lo)
        if overlap > _EPS:
            yield t, overlap / (b - a)
        i += 1


def _share(x: float) -> float:
    return 1.0 if abs(x - 1.0) <= 1e-12 else x


def delay_shift_table(flex_data, durations: list[float]) -> "pl.DataFrame | None":
    """``dtt__delay_duration`` ``(d_source, t_source, d, t_sink, td, share)``: the source step ``(d_source, t_source)``
    delivers ``share`` of its flow delayed by ``td`` hours to the sink step ``(d, t_sink)``.

    A source step ``[a, a+Δs)`` delivers over ``[a+td, a+Δs+td)``; a sink step ``k`` gets ``overlap / Δk`` of it
    (power in, power out: the energy is kept).  A period the sub-solve holds and realizes whole (or holds whole only in
    its look-ahead) wraps (the period as a steady cycle); a period held or realized in part does not: what would arrive after its last step is dropped, its first steps take the
    realized history (:func:`delay_history_input`); no row where every delayed flow falls after the sub-solve.  None
    without a delay or a step."""
    dt = getattr(flex_data, "dt", None)
    step_duration = getattr(flex_data, "p_step_duration", None)
    if dt is None or dt.height == 0 or step_duration is None or not durations:
        return None
    steps = _steps_by_period(dt, step_duration)
    paths = _paths(flex_data, steps)
    split = {c[0] for d, cells in paths.items() for c in cells if c[0] != d} | {
        d for d, cells in paths.items() if any(c[0] != d for c in cells)}
    whole = _whole_periods(flex_data, steps, split)
    rows: list[tuple] = []
    for d, cells in paths.items():
        sinks = [(t, a, b) for period, t, a, b in cells if period == d]
        starts = [a for _t, a, _b in sinks]
        length = cells[-1][3] if cells else 0.0
        for td in durations:
            acc: dict[tuple, float] = {}
            for period, t, a, b in cells:
                lo, hi = a + td, b + td
                pieces = [(lo, hi)]
                if d in whole and length > _EPS:
                    lo -= length * ((lo + _EPS) // length)
                    hi = lo + (b - a)
                    pieces = [(lo, min(hi, length))] + ([(0.0, hi - length)] if hi > length + _EPS else [])
                for p_lo, p_hi in pieces:
                    for sink, share in _overlaps(sinks, starts, p_lo, p_hi):
                        key = (period, t, sink)
                        acc[key] = acc.get(key, 0.0) + share
            rows.extend((period, t, d, sink, td, _share(share)) for (period, t, sink), share in acc.items())
    return pl.DataFrame(rows, schema={"d_source": schema_dtype(_enums, "d"),
                                      "t_source": schema_dtype(_enums, "t_source"),
                                      "d": schema_dtype(_enums, "d"),
                                      "t_sink": schema_dtype(_enums, "t_sink"),
                                      "td": pl.Float64, "share": pl.Float64}, orient="row")


def _base_period(flex_data) -> dict[str, str]:
    """``{period: base period}``: a stochastic forecast branch period's root period (the period it branches from)."""
    pbf = getattr(flex_data, "period_branch_full", None)
    if pbf is None or pbf.height == 0:
        return {}
    parent = {b: d for d, b in pbf.select(pl.col("d").cast(pl.Utf8), pl.col("b").cast(pl.Utf8)).iter_rows()
              if b != d}
    out = {}
    for b in parent:
        root, seen = b, set()
        while root in parent and root not in seen:
            seen.add(root)
            root = parent[root]
        out[b] = root
    return out


def delay_history_input(flex_data, history: "pl.DataFrame | None") -> "Param | None":
    """``p_delay_history_input`` ``(p, d, t)`` MW: the input that delayed flows realized before the sub-solve deliver
    to its steps (the input side of ``conversion_indirect`` / ``conversion_piecewise``)::

        Σ_s Σ_td w[p,td] · conv_in[p,s] · Σ_cells value · overlap([−lag−dur+td, −lag+td), sink k) / Δk

    over the cells of ``history`` (:data:`HISTORY_COLUMNS`) of the sink period's base period, on the clock of
    :func:`delay_shift_table` (0 at the first step of the period's path), for the periods the sub-solve holds in
    part.  None without a history or a delay."""
    weight = getattr(flex_data, "p_process_delay_weight", None)
    dt = getattr(flex_data, "dt", None)
    step_duration = getattr(flex_data, "p_step_duration", None)
    if (history is None or history.height == 0 or weight is None or dt is None or dt.height == 0
            or step_duration is None):
        return None
    weights: dict[str, list[tuple[float, float]]] = {}
    for p, td, w in weight.frame.select(pl.col("p").cast(pl.Utf8), "td", "value").iter_rows():
        if w:
            weights.setdefault(p, []).append((float(td), float(w)))
    coef_param = getattr(flex_data, "p_process_source_conversion_flow_coeff", None)
    coef = ({} if coef_param is None else
            {(p, s): float(v) for p, s, v in coef_param.frame.select(
                pl.col("p").cast(pl.Utf8), pl.col("source").cast(pl.Utf8), pl.col("value")).iter_rows()})
    steps = _steps_by_period(dt, step_duration)
    paths = _paths(flex_data, steps)
    split = {c[0] for d, cells in paths.items() for c in cells if c[0] != d} | {
        d for d, cells in paths.items() if any(c[0] != d for c in cells)}
    whole = _whole_periods(flex_data, steps, split)
    base = _base_period(flex_data)
    by_base: dict[str, list[tuple]] = {}
    for p, s, period, lag, dur, value in history.select(
            pl.col("process").cast(pl.Utf8), pl.col("source").cast(pl.Utf8), pl.col("period").cast(pl.Utf8),
            *(pl.col(c).cast(pl.Float64) for c in ("lag", "duration", "value"))).iter_rows():
        if p in weights and value:
            by_base.setdefault(period, []).append((p, s, lag, dur, value))
    acc: dict[tuple[str, str, str], float] = {}
    for d, cells in paths.items():
        held = by_base.get(base.get(d, d))
        if d in whole or not held:
            continue
        sinks = [(t, a, b) for period, t, a, b in cells if period == d]
        starts = [a for _t, a, _b in sinks]
        for p, s, lag, dur, value in held:
            k = coef.get((p, s), 1.0)
            for td, w in weights[p]:
                for sink, share in _overlaps(sinks, starts, td - lag - dur, td - lag):
                    acc[(p, d, sink)] = acc.get((p, d, sink), 0.0) + w * k * value * share
    if not acc:
        return None
    frame = pl.DataFrame([(p, d, t, v) for (p, d, t), v in sorted(acc.items())],
                         schema={"p": schema_dtype(_enums, "p"), "d": schema_dtype(_enums, "d"),
                                 "t": schema_dtype(_enums, "t"), "value": pl.Float64}, orient="row")
    return Param(("p", "d", "t"), frame)


def apply_delay_shifts(flex_data: object, history: "pl.DataFrame | None") -> None:
    """Set ``dtt__delay_duration`` (:func:`delay_shift_table`) over the delay durations of ``p_process_delay_weight``
    and ``p_delay_history_input`` (:func:`delay_history_input`) from the realized ``history`` the sub-solve reads.
    Called at the end of the load on every path, once the sub-solve's steps and window fractions are known."""
    weight = getattr(flex_data, "p_process_delay_weight", None)
    durations = (sorted(set(weight.frame.get_column("td").cast(pl.Float64).to_list()))
                 if weight is not None and weight.frame.height > 0 else [])
    flex_data.dtt__delay_duration = delay_shift_table(flex_data, durations)
    flex_data.p_delay_history_input = delay_history_input(flex_data, history) if durations else None
