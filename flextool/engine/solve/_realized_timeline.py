"""What the run has realized so far, keyed by clock time on the base timeline: the run-scoped realized timeline.

One store answers "what was realized before time T" for every kind of history a sub-solve reads from the solves before
it, instead of a rule per carrier (the sequential predecessor, the routed entry, the ledger).

**Clock.**  A step of any sub-solve is placed as a :class:`Cell`: its base period (a stochastic branch period's: the
period it branches from), the rank of that period (first appearance in the run order, ``_carry_routing._TimeIndex``),
and its start and duration in hours from the first step of the period's base timeline — the hours of the step clock
(``_run_model._step_clock``), so every roll and solve of the run, at any step length, places a step at the same
hours.  A point in time is a :class:`TimePoint` ``(rank, hour)``; points order by rank, then hour.

**Totals** (:data:`TOTALS`): running sums per period that limits count against (the realized CO2, the commodity
bought per ladder tier, the simulated hours, the net flow of a flow group, the energy drawn from a storage an upper
solve caps by fix_usage).  A sub-solve writes one increment per (quantity, keys, base period): the sum over its
realized cells in that period, placed at the span of those cells (one roll's realized cells of a period never
straddle a later roll's first step, and summing per cell would re-associate the float sums).  :meth:`total` folds
the increments written before the reader started (a realization sibling: before its parent started), in write order.
Run order, not the reader's first step, bounds what a running total holds: a solve may hold periods that earlier
solves realized (a co2_max_total solve sees every period), and the realized cells the solves of a run write are
disjoint (``_realized_overlap``: the last solve that realizes a period wins).  ``before`` narrows a total to the
increments that end by a point in time.

**Series** (``write_series`` / :meth:`history`): values per cell (a power, an energy, an event count, a level) read
back over any span at the reader's own steps through :func:`resample`, the one resolution mapper.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import polars as pl

_EPS = 1e-6


@dataclass(frozen=True, order=True)
class TimePoint:
    """A point on the run's clock: the period rank, then hours from the start of the period's base timeline."""
    rank: int
    hour: float


@dataclass(frozen=True)
class Cell:
    """A step placed on the clock (:mod:`module docstring <._realized_timeline>`)."""
    base: str
    rank: int
    start: float
    duration: float

    @property
    def end(self) -> TimePoint:
        return TimePoint(self.rank, self.start + self.duration)


@dataclass(frozen=True)
class TotalSpec:
    """A running total: its key columns (besides ``period``), the columns that add up across writes, the columns
    whose latest write wins, and whether it is counted per solve instance (``scope``)."""
    keys: tuple[str, ...]
    sums: tuple[str, ...]
    lasts: tuple[str, ...] = ()
    scoped: bool = False


#: The running totals.  The column names are those of the ``handoff/*`` frames the readers take
#: (``_provider_translators._HANDOFF_EMPTY_SCHEMAS``), so :meth:`RealizedTimeline.total` is the frame they read.
TOTALS: dict[str, TotalSpec] = {
    # tonnes net of removal, and the same tonnes × years_represented / period_share of the realizing solve
    "co2": TotalSpec(keys=("group",), sums=("value", "represented")),
    # MWh bought per finite ladder tier
    "commodity": TotalSpec(keys=("commodity", "tier"), sums=("p_ladder_cum_realized_mwh",)),
    # simulated hours
    "sim_hours": TotalSpec(keys=(), sums=("p_ladder_cum_sim_hours",)),
    # net flow into a flow group with a cumulative limit (MWh, weighted), its weighted hours, and the
    # years_represented / period_share of the solve that realized the period last
    "flowgroup": TotalSpec(keys=("group",), sums=("flow", "hours"), lasts=("weight",)),
    # MWh drawn from a storage an upper solve caps by fix_usage, per solve instance
    "storage_usage": TotalSpec(keys=("node",), sums=("value",), scoped=True),
}

#: How a series value maps onto other steps (:func:`resample`).
SERIES_KINDS = ("power", "energy", "event", "level")


@dataclass(frozen=True)
class _Increment:
    seq: int                # write order
    writer: str             # the sub-solve that wrote it
    scope: object           # its solve instance (scoped totals)
    span_end: "TimePoint | None"
    rows: dict              # (keys..., period) -> {column: value}


class RealizedTimeline:
    """The run's realized history (module docstring).  One per cascade run, entries in run order.

    ``place``: ``(period, step, duration) → Cell | None`` (:func:`clock_from_time_index`); ``siblings``: realization
    sibling sub-solve → its parent sub-solve (it reads what its parent could read); ``scope_of``: sub-solve → its
    solve instance (scoped totals).
    """

    def __init__(self, place: Callable[[str, str, float], "Cell | None"], *, siblings: "dict | None" = None,
                 scope_of: "dict | None" = None) -> None:
        self._place = place
        self._siblings = dict(siblings or {})
        self._scope_of = dict(scope_of or {})
        self._totals: dict[str, list[_Increment]] = {q: [] for q in TOTALS}
        self._series: dict[str, list[tuple[int, tuple, Cell, float]]] = {}
        self._seq = 0
        self._cutoff: dict[str, int] = {}
        #: the sub-solve started last (the writer of the next writes)
        self.current: "str | None" = None

    # -- clock ---------------------------------------------------------------------------------------------------

    def cell(self, period: str, step: str, duration: float) -> "Cell | None":
        """The step placed on the clock; None when it cannot be placed."""
        return self._place(str(period), str(step), float(duration))

    def point(self, period: str, step: str) -> "TimePoint | None":
        """Where the step starts on the clock; None when it cannot be placed."""
        cell = self.cell(period, step, 0.0)
        return None if cell is None else TimePoint(cell.rank, cell.start)

    def scope(self, solve: str) -> object:
        """The solve instance whose scoped totals ``solve`` writes and reads: a realization sibling's is its
        parent's (the parent's rolls and the sibling's rolls realize one instance's hours, each once)."""
        parent = self._siblings.get(solve)
        return self._scope_of.get(parent if parent is not None and parent in self._scope_of else solve)

    # -- run order -----------------------------------------------------------------------------------------------

    def start(self, solve: str) -> None:
        """Mark the start of ``solve``: it reads what was written before (a sibling: before its parent started)."""
        parent = self._siblings.get(solve)
        self._cutoff[solve] = (self._cutoff[parent] if parent is not None and parent in self._cutoff
                               else self._seq)
        self.current = solve

    def _visible(self, inc_seq: int, inc_end: "TimePoint | None", solve: "str | None",
                 before: "TimePoint | None") -> bool:
        if solve is not None and inc_seq >= self._cutoff.get(solve, self._seq):
            return False
        if before is None or inc_end is None:
            return True
        return inc_end.rank < before.rank or (inc_end.rank == before.rank and inc_end.hour <= before.hour + _EPS)

    # -- totals --------------------------------------------------------------------------------------------------

    def write_total(self, quantity: str, frame: "pl.DataFrame | None", cells: "dict[str, list[Cell | None]]",
                    *, solve: "str | None" = None) -> None:
        """Add the increment ``frame`` (the key columns of ``TOTALS[quantity]``, ``period`` and its value columns) that
        ``solve`` (default: the sub-solve started last) realized; ``cells``: period → the cells it realized there (the
        span of the increment)."""
        spec = TOTALS[quantity]
        solve = self.current if solve is None else solve
        if frame is None or frame.height == 0:
            return
        by_period: dict[str, dict] = {}
        for key, values in _rows(spec, frame).items():
            by_period.setdefault(key[-1], {})[key] = values
        scope = self.scope(solve) if spec.scoped else None
        for period, rows in by_period.items():
            placed = cells.get(period) or []
            ends = [c.end for c in placed if c is not None]
            span_end = max(ends) if ends and len(ends) == len(placed) else None
            self._totals[quantity].append(_Increment(self._seq, solve, scope, span_end, rows))
        self._seq += 1

    def total(self, quantity: str, *, solve: "str | None" = None, before: "TimePoint | None" = None,
              scope: object = None) -> "pl.DataFrame | None":
        """The running total of ``quantity`` that ``solve`` reads (module docstring): the increments written before it
        started whose span ends by ``before`` (None: no time filter; ``solve`` None: no run-order filter), of its
        solve instance ``scope`` for a scoped total.  Columns ``(*keys, period, *sums, *lasts)``, sorted by key;
        None when nothing is realized."""
        spec = TOTALS[quantity]
        return _fold(spec, (inc.rows for inc in self._totals[quantity]
                            if (not spec.scoped or inc.scope == scope)
                            and self._visible(inc.seq, inc.span_end, solve, before)))

    # -- series --------------------------------------------------------------------------------------------------

    def write_series(self, quantity: str, rows: list[tuple[tuple, Cell, float]]) -> None:
        """Add the realized values ``(keys, cell, value)`` of ``quantity`` (the sub-solve started last).  A later write of
        the same keys and cell overrides the earlier one for the readers that start after it (the last realization of
        a time wins)."""
        self._series.setdefault(quantity, []).extend(
            (self._seq, tuple(keys), cell, float(value)) for keys, cell, value in rows)
        self._seq += 1

    def history(self, quantity: str, keys: tuple, base: str, steps: list[tuple[float, float]], kind: str,
                *, solve: "str | None" = None) -> list["float | None"]:
        """The realized ``quantity`` of ``keys`` in base period ``base`` mapped onto ``steps`` (``(start, duration)``
        hours, :func:`resample` of ``kind``), of what ``solve`` may read (written before it started).  A later write
        replaces the hours it covers of the earlier ones, whatever their step lengths (:func:`_supersede`)."""
        cutoff = self._cutoff.get(solve, self._seq) if solve is not None else self._seq
        held: list[tuple[float, float, float]] = []
        for seq, k, c, v in self._series.get(quantity, []):
            if k == tuple(keys) and c.base == base and seq < cutoff:
                held = _supersede(held, c.start, c.duration, kind) + [(c.start, c.duration, v)]
        return resample(sorted(held), steps, kind)


def _supersede(held: list, start: float, duration: float, kind: str) -> list:
    """``held`` cells ``(start, duration, value)`` without the hours ``[start, start + duration)``: a cell that
    overlaps them keeps the parts outside, an energy part pro rata, a power its value, an event only the part that
    holds the cell's start, a level only the part that ends where the cell ends."""
    end = start + duration
    out = []
    for a, d, v in held:
        b = a + d
        if b <= start + _EPS or a >= end - _EPS:
            out.append((a, d, v))
            continue
        for lo, hi in ((a, min(b, start)), (max(a, end), b)):
            if hi - lo <= _EPS:
                continue
            if kind == "energy":
                out.append((lo, hi - lo, v * (hi - lo) / d))
            elif kind == "power" or (kind == "event" and abs(lo - a) < _EPS) or (kind == "level" and abs(hi - b) < _EPS):
                out.append((lo, hi - lo, v))
    return out


def _rows(spec: TotalSpec, frame: pl.DataFrame) -> dict:
    """``{(*keys, period): {column: value}}`` of a totals frame (a key that repeats adds up, as in the fold)."""
    cols = (*spec.keys, "period", *spec.sums, *spec.lasts)
    n = len(spec.keys) + 1
    out: dict[tuple, dict] = {}
    for row in frame.select(*cols).iter_rows():
        key = tuple(None if v is None else str(v) for v in row[:n])
        values = dict(zip(cols[n:], row[n:]))
        out[key] = values if key not in out else _fold_row(spec, out[key], values)
    return out


def _fold_row(spec: TotalSpec, held: dict, values: dict) -> dict:
    """``held`` plus one more write ``values``: sums add (a null on either side stays null), lasts take ``values``."""
    out = dict(held)
    for c in spec.sums:
        out[c] = None if held[c] is None or values[c] is None else held[c] + float(values[c])
    for c in spec.lasts:
        out[c] = None if values[c] is None else float(values[c])
    return out


def _fold(spec: TotalSpec, writes) -> "pl.DataFrame | None":
    """The total of ``writes`` (an iterable of :func:`_rows` dicts, in write order), sorted by key; None without a
    row.  A key's first value is 0.0 + v, the sum the chained carriers formed (no -0.0)."""
    acc: dict[tuple, dict] = {}
    for rows in writes:
        for key, values in rows.items():
            held = acc.get(key)
            acc[key] = (_fold_row(spec, held, values) if held is not None else
                        {c: (None if values[c] is None else 0.0 + float(values[c])) for c in (*spec.sums, *spec.lasts)})
    if not acc:
        return None
    rows = [(*key, *(vals[c] for c in (*spec.sums, *spec.lasts))) for key, vals in sorted(acc.items())]
    return pl.DataFrame(rows, schema=_schema(spec), orient="row")


def _schema(spec: TotalSpec) -> dict:
    return {c: pl.Utf8 for c in (*spec.keys, "period")} | {c: pl.Float64 for c in (*spec.sums, *spec.lasts)}


def empty_total(quantity: str) -> pl.DataFrame:
    """The frame of running total ``quantity`` without rows (its columns and dtypes)."""
    return pl.DataFrame(schema=_schema(TOTALS[quantity]))


def add_totals(quantity: str, frames: list) -> "pl.DataFrame | None":
    """The frames of running total ``quantity`` added up in order, as :meth:`RealizedTimeline.total` does (the
    outputs' "realized so far, this solve included": the consumed total plus the solve's own increment).  None
    frames are skipped; None without a row."""
    spec = TOTALS[quantity]
    return _fold(spec, (_rows(spec, f) for f in frames if f is not None and f.height > 0))


def resample(cells: list[tuple[float, float, float]], steps: list[tuple[float, float]],
             kind: str) -> list["float | None"]:
    """The values of ``cells`` (``(start, duration, value)`` hours on one base timeline) on ``steps`` (``(start,
    duration)``): the one resolution mapper of the run.

    * ``power`` (MW): the duration-weighted mean of the cells over the part of the step they cover;
    * ``energy`` (MWh): the sum of each cell's value pro rata to the share of the cell inside the step;
    * ``event`` (a start-up count): the sum of the cells that start inside the step;
    * ``level`` (MWh at the end of a cell): the value of the cell that ends where the step ends.

    None for a step that no cell covers (``level``: no cell ends at its end)."""
    if kind not in SERIES_KINDS:
        raise ValueError(f"resample: unknown kind {kind!r}, expected one of {SERIES_KINDS}")
    out: list[float | None] = []
    for s0, dur in steps:
        s1 = s0 + dur
        if kind == "level":
            hit = [v for a, d, v in cells if abs(a + d - s1) < _EPS]
            out.append(hit[-1] if hit else None)
            continue
        if kind == "event":
            hit = [v for a, _d, v in cells if s0 - _EPS <= a < s1 - _EPS]
            out.append(sum(hit) if hit else None)
            continue
        weighted, covered = 0.0, 0.0
        for a, d, v in cells:
            overlap = min(a + d, s1) - max(a, s0)
            if overlap <= _EPS or d <= 0:
                continue
            covered += overlap
            weighted += v * overlap if kind == "power" else v * overlap / d
        if covered <= _EPS:
            out.append(None)
        else:
            out.append(weighted / covered if kind == "power" else weighted)
    return out


def clock_from_time_index(time_index) -> Callable[[str, str, float], "Cell | None"]:
    """The clock adapter of the run's ``_carry_routing._TimeIndex``: ``(period, step, duration) → Cell`` on the step
    clock's hours (``start_hours``), ranked by the period's rank (``position``); None for a step it cannot place."""
    def place(period: str, step: str, duration: float) -> "Cell | None":
        pos = time_index.position(period, step)
        hours = time_index.start_hours(period, step)
        if pos is None or hours is None:
            return None
        return Cell(time_index.base_of(period), pos[0], hours[1], float(duration))
    return place


__all__ = ["Cell", "RealizedTimeline", "SERIES_KINDS", "TOTALS", "TimePoint", "TotalSpec", "add_totals", "empty_total",
           "clock_from_time_index", "resample"]
