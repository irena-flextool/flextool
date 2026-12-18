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
solve caps by fix_usage, the terms of a period_total user constraint).  A sub-solve writes one increment per (quantity, keys, base period): the sum over its
realized cells in that period, placed at the span of those cells (one roll's realized cells of a period never
straddle a later roll's first step, and summing per cell would re-associate the float sums).  :meth:`total` folds
the increments written before the reader started (a realization sibling: before its parent started), in write order.
Run order, not the reader's first step, bounds what a running total holds: a solve may hold periods that earlier
solves realized (a co2_max_total solve sees every period), and the realized cells the solves of a run write are
disjoint (``_realized_overlap``: the last solve that realizes a period wins).  ``before`` narrows a total to the
increments that end by a point in time.

**Series** (``write_series`` / :meth:`history`): values per cell (a power, an energy, an event count, a level) read
back over any span at the reader's own steps through :func:`resample`, the one resolution mapper.  A later write
replaces the hours it covers of the earlier ones (:func:`_supersede`).  An end state may carry series of its own
(``RealizedEnd.series``: the realized parts of the open windows, the holding history, ``solve._realized_windows``):
``write_end`` places them on the clock under the end's write, so they are read through the same visible ends as the
end state itself (``seqs``: the writes of :meth:`ends_read`).

**End states** (:class:`RealizedEnd`, ``write_end`` / :meth:`state_at`): what a sub-solve hands on at the end of its
realized part — the storage level, the units online, the ramp-limited flows and their step, the start-ups / shut-downs
a minimum up / down time still covers, the window and holding series — placed on the clock at the start of its last
realized step.  A sub-solve continues from the latest end realized before it at its own nesting level or deeper
(owner decision Q-c15e-B, with the nested clarification of 2026-10-25):

* a later roll of a rolling solve continues from the previous roll, a later solve of a sequence from the previous
  solve (``storage_start_end_method`` affects only the start of the whole model, reference/storages.md);
* an upper-level solve continues from the dispatch solved below it (the upward feedback of how_to/solve_sequences.md);
* a lower nested level starts from ``fix_start`` at its first appearance (nothing realized at its level or below yet),
  later instances of the level continue from the latest end at that level or below; the upper solve supplies the end
  of the lower horizon (the nested fix methods) and the start of the nodes it fixes that have no realized state yet
  (``_run_model._nested_storage._borrow_upper_start``).

``nesting_level`` counts the ``contains_solve`` hops above a sub-solve.  A realization sibling is at its parent's level
and reads what its parent could, plus the end its parent realized when that ends before the sibling's first step (the
realization of an investment solve starts at the reveal, ``SolveConfig.realization_window``).  An end that does not lie
before the reader's first step is not used (W-0502); the first sub-solve of a level that a shallower level realized a
state before is named (W-0503).  The storage level goes per node from the latest end holding it (the holding history
with it, ``solve._realized_windows``); the step group (units online, ramp flows, the step, the online history,
the producer's unit detail) whole from the latest end with a realized step: the next roll's unit commitment and ramps
continue the dispatch realized last, also across a storage or investment solve in between.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    # the flow and online terms of a period_total user constraint (Σ step_duration · timestep_weight · terms) and
    # their hours (Σ step_duration · timestep_weight)
    "user_constraint": TotalSpec(keys=("constraint",), sums=("value", "hours")),
}

@dataclass
class RealizedEnd:
    """The end of a sub-solve's realized part (module docstring, *End states*).  Frames (Utf8 keys):

    * ``roll_end_state`` ``[node, value]``: the storage level (MWh) at the end of the last realized step (a
      representative-period node: its base-period chain at the end of the last realized period);
    * ``roll_end_online`` ``[process, value]``: the units online at the last committed step (unit count);
    * ``roll_end_flow`` ``[process, source, sink, period, step, duration, value]``: ``v_flow`` of the ramp-limited
      arcs at the last realized step (units of unitsize);
    * ``roll_end_step`` ``[period, step, duration]``: the last realized step, the one the next solve's first step
      continues (``_carry_routing.with_end_position`` adds where it ends on the base timeline when read);
    * ``online_history`` ``[process, period, step, startup, shutdown, duration, hours_to_end]``: the realized
      start-ups / shut-downs a minimum up / down time still covers, ``hours_to_end`` from the step's start to the end
      of the last realized step, the history the solve read continued;
    * ``holding_end`` ``[node, period, from_hour, baseline, continues, first_hour]``: per storage node a max holding
      time acts on, where its longest holding window back from the end of the last realized step starts (hours on the
      base period's clock), its baseline energy (MWh) in that period, and whether its history goes on in the end it
      read, before ``first_hour`` (``model/core/_storage_holding_handoff``).

    ``series``: quantity → rows ``(keys, period, step, duration, value)`` of the realized cells (named by the solve's
    steps; a zero ``duration`` is a point at the step's start) that ``write_end`` places on the clock under this end
    (``solve._realized_windows``: the window starts, the realized window parts, the holding history).

    ``unit_detail`` / ``online_left_out``: the producer's ``reduce_unit_detail_method`` and the processes it left
    without online variables (``preprocess._reduce_detail.online_gone``): a solve that keeps online variables starts
    the ramp and the commitment of those processes cold."""
    roll_end_state: "pl.DataFrame | None" = None
    roll_end_online: "pl.DataFrame | None" = None
    roll_end_flow: "pl.DataFrame | None" = None
    roll_end_step: "pl.DataFrame | None" = None
    online_history: "pl.DataFrame | None" = None
    holding_end: "pl.DataFrame | None" = None
    series: dict = field(default_factory=dict)
    unit_detail: str = "none"
    online_left_out: frozenset = frozenset()

    def end_step(self) -> "tuple[str, str] | None":
        """``(period, step)`` of the last realized step; None when the solve realized none."""
        step = self.roll_end_step
        if step is None or step.height == 0:
            return None
        return str(step["period"][0]), str(step["step"][0])


#: The step group of an end state: read whole from the latest end with a realized step.
STEP_GROUP: tuple[str, ...] = ("roll_end_online", "roll_end_flow", "roll_end_step", "online_history")


@dataclass(frozen=True)
class _EndWrite:
    seq: int                            # write order
    writer: str
    level: int
    end_step: "tuple[str, str] | None"  # (period, step) of the last realized step
    end: "TimePoint | None"             # where that step starts on the clock
    state: "pl.DataFrame | None"        # roll_end_state with rows, else None
    realized: RealizedEnd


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
    solve instance (scoped totals); ``parent_roll``: sub-solve → the sub-solve it is nested in (None at the top
    level; :meth:`nesting_level`).
    """

    def __init__(self, place: Callable[[str, str, float], "Cell | None"], *, siblings: "dict | None" = None,
                 scope_of: "dict | None" = None, parent_roll: "dict | None" = None) -> None:
        self._place = place
        self._siblings = dict(siblings or {})
        self._scope_of = dict(scope_of or {})
        self._parent_roll = dict(parent_roll or {})
        self._ends: list[_EndWrite] = []
        self._read: dict[str, RealizedEnd] = {}
        self._written: dict[str, RealizedEnd] = {}
        self._warned: set = set()
        self._totals: dict[str, list[_Increment]] = {q: [] for q in TOTALS}
        #: quantity → keys → ``(seq, cell, value)`` in write order
        self._series: dict[str, dict[tuple, list[tuple[int, Cell, float]]]] = {}
        self._sources: dict[str, list[_EndWrite]] = {}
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

    def nesting_level(self, solve: str) -> int:
        """0 for a top-level sub-solve, +1 per contains_solve above it; a sibling takes its parent's level."""
        parent = self._siblings.get(solve)
        if parent is not None and parent != solve:
            return self.nesting_level(parent)
        level, seen = 0, {solve}
        node = self._parent_roll.get(solve)
        while node is not None and node not in seen:
            seen.add(node)
            level += 1
            node = self._parent_roll.get(node)
        return level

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
        self._add_series(quantity, rows, self._seq)
        self._seq += 1

    def _add_series(self, quantity: str, rows, seq: int) -> None:
        by_keys = self._series.setdefault(quantity, {})
        for keys, cell, value in rows:
            by_keys.setdefault(tuple(keys), []).append((seq, cell, float(value)))

    def _series_visible(self, seq: int, solve: "str | None", seqs: "frozenset | None") -> bool:
        if seqs is not None:
            return seq in seqs
        return seq < (self._cutoff.get(solve, self._seq) if solve is not None else self._seq)

    def series_keys(self, quantity: str, *, solve: "str | None" = None,
                    seqs: "frozenset | None" = None) -> list[tuple]:
        """The keys of ``quantity`` with a value ``solve`` may read (written before it started; ``seqs``: only those
        writes), sorted."""
        return sorted(k for k, rows in self._series.get(quantity, {}).items()
                      if any(self._series_visible(seq, solve, seqs) for seq, _c, _v in rows))

    def cells(self, quantity: str, keys: tuple, kind: str, *, base: "str | None" = None, solve: "str | None" = None,
              seqs: "frozenset | None" = None, since: "float | None" = None) -> list[tuple[float, float, float]]:
        """The realized cells ``(start, duration, value)`` of ``quantity`` of ``keys`` (in base period ``base``; None:
        every base the keys are written in) that ``solve`` may read (written before it started; ``seqs``: only those
        writes), sorted by start: a later write replaces the hours it covers of the earlier ones, whatever their step
        lengths (:func:`_supersede` of ``kind``).  ``since``: only the cells that end after that hour (a later write
        replaces only the hours it covers, so the earlier cells do not change the result after it)."""
        held: list[tuple[float, float, float]] = []
        for seq, c, v in self._series.get(quantity, {}).get(tuple(keys), []):
            if since is not None and c.start + c.duration <= since + _EPS:
                continue
            if (base is None or c.base == base) and self._series_visible(seq, solve, seqs):
                held = _supersede(held, c.start, c.duration, kind) + [(c.start, c.duration, v)]
        return sorted(held)

    def latest(self, quantity: str, keys: tuple, *, solve: "str | None" = None,
               seqs: "frozenset | None" = None) -> "tuple[int, Cell, float] | None":
        """The ``(seq, cell, value)`` of ``quantity`` of ``keys`` written last of what ``solve`` may read (a value that
        belongs to its keys, not to hours: a window's start state or limit; ``seq`` its write); None without one."""
        rows = [(seq, c, v) for seq, c, v in self._series.get(quantity, {}).get(tuple(keys), [])
                if self._series_visible(seq, solve, seqs)]
        return rows[-1] if rows else None

    def history(self, quantity: str, keys: tuple, base: "str | None", steps: list[tuple[float, float]], kind: str,
                *, solve: "str | None" = None, seqs: "frozenset | None" = None) -> list["float | None"]:
        """The realized ``quantity`` of ``keys`` in base period ``base`` (None: keys that hold their period) mapped onto
        ``steps`` (``(start, duration)``
        hours, :func:`resample` of ``kind``), of what ``solve`` may read (written before it started; ``seqs``: only
        those writes, e.g. the ends it continues from, :meth:`ends_read`).  A later write replaces the hours it covers of
        the earlier ones, whatever their step lengths (:func:`_supersede`)."""
        return resample(self.cells(quantity, keys, kind, base=base, solve=solve, seqs=seqs), steps, kind)


    # -- end states ----------------------------------------------------------------------------------------------

    def write_end(self, end: "RealizedEnd | None", *, solve: "str | None" = None) -> None:
        """Add the realized end ``end`` of ``solve`` (default: the sub-solve started last), when it realized a step or
        a storage state, with its series (``RealizedEnd.series``) under the same write.  A sub-solve has one end: a
        later write of it (the final solve after a Benders investment solve) replaces its earlier one and its series."""
        solve = self.current if solve is None else solve
        if end is None:
            return
        self._written[solve] = end
        cutoff = self._cutoff.get(solve)
        if cutoff is not None:
            replaced = {w.seq for w in self._ends if w.writer == solve and w.seq >= cutoff}
            if replaced:
                self._ends = [w for w in self._ends if w.seq not in replaced]
                for by_keys in self._series.values():
                    for keys, rows in by_keys.items():
                        by_keys[keys] = [r for r in rows if r[0] not in replaced]
        state = end.roll_end_state
        if state is not None and state.height == 0:
            state = None
        end_step = end.end_step()
        if state is None and end_step is None:
            return
        self._ends.append(_EndWrite(self._seq, solve, self.nesting_level(solve), end_step,
                                    self.point(*end_step) if end_step is not None else None, state, end))
        for quantity, rows in (end.series or {}).items():
            placed = []
            for keys, period, step, duration, value in rows:
                cell = self.cell(period, step, duration)
                if cell is not None:
                    placed.append((keys, cell, value))
            self._add_series(quantity, placed, self._seq)
        self._seq += 1

    def state_at(self, solve: str, first_step: "tuple[str, str] | None",
                 quiet: "set | frozenset" = frozenset()) -> RealizedEnd:
        """The end state ``solve`` continues from (module docstring, *End states*), its first step ``first_step``
        ``(period, step)`` (None: no time filter).  A frame is None where no end holds one.  ``quiet``: nodes the
        shallower-state warning does not name (they start from the upper solve's plan).  Kept as what ``solve`` read
        (:meth:`read`)."""
        sources = self._end_sources(solve, first_step, quiet)
        self._sources[solve] = sources
        stepped = [w for w in sources if w.end_step is not None]
        last = stepped[-1].realized if stepped else None
        out = RealizedEnd(
            roll_end_state=_latest_state(sources),
            **{f: (getattr(last, f) if last is not None else None) for f in STEP_GROUP},
            unit_detail=last.unit_detail if last is not None else "none",
            online_left_out=frozenset(last.online_left_out or ()) if last is not None else frozenset())
        self._read[solve] = out
        return out

    def end_write(self, solve: str) -> "_EndWrite | None":
        """The write of the realized end ``solve`` wrote last; None when it wrote none (or one without a state)."""
        writes = [w for w in self._ends if w.writer == solve]
        return writes[-1] if writes else None

    def ends_read(self, solve: str) -> list[_EndWrite]:
        """The ends ``solve`` continues from (:meth:`state_at`), oldest first; empty before it read its end state."""
        return list(self._sources.get(solve, []))

    def read(self, solve: str) -> "RealizedEnd | None":
        """The end state ``solve`` read at its start (:meth:`state_at`); None before it read one."""
        return self._read.get(solve)

    def written(self, solve: str) -> "RealizedEnd | None":
        """The realized end ``solve`` wrote last; None when it wrote none."""
        return self._written.get(solve)

    def _end_sources(self, solve: str, first_step: "tuple[str, str] | None",
                     quiet: "set | frozenset") -> list[_EndWrite]:
        """The ends ``solve`` may continue from, oldest first: written before it started, at its nesting level or
        deeper, and realized before its first step in time (when both points are known)."""
        level = self.nesting_level(solve)
        cutoff = self._cutoff.get(solve, self._seq)
        first = self.point(*first_step) if first_step is not None else None
        # A sibling's parent realised its dispatch in the same window, so its end (written after the cutoff) is taken
        # only when it ends before the sibling's first step: the sibling starts after it.
        parent = self._siblings.get(solve)
        later = ([w for w in self._ends if w.seq >= cutoff and w.writer == parent and w.end is not None
                  and w.end < first]
                 if parent is not None and parent != solve and first is not None else [])
        out = []
        for write in [w for w in self._ends if w.seq < cutoff] + later:
            if write.level < level:
                continue
            if first is not None and write.end is not None and not write.end < first:
                key = (solve, write.writer)
                if key not in self._warned:
                    self._warned.add(key)
                    from flextool import run_warnings
                    run_warnings.warn_grouped(
                        "W-0502", [write.writer], solve=solve,
                        details={write.writer: f"its state ends at {write.end_step}; solve '{solve}' starts at "
                                               f"{first_step}"})
                continue
            out.append(write)
        if not out:
            self._warn_shallower(solve, level, cutoff, first, quiet)
        return out

    def _warn_shallower(self, solve: str, level: int, cutoff: int, first: "TimePoint | None",
                        quiet: "set | frozenset") -> None:
        """The first sub-solve of a level starts from fix_start although a shallower level realised a state before
        it (a level that first appears later in the model): visible, not changed (owner rule)."""
        stateful = [w for w in self._ends if w.seq < cutoff and w.level < level
                    and (first is None or w.end is None or w.end < first) and w.state is not None]
        key = ("shallower", solve)
        if not stateful or key in self._warned:
            return
        self._warned.add(key)
        write = stateful[-1]
        names = sorted(str(n) for n in write.state["node"].to_list() if str(n) not in quiet)
        if not names:
            return
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0503", names, solve=solve,
                                  details=f"solve '{solve}': not from the state solve '{write.writer}' realised at a "
                                          f"higher level before it")


def _latest_state(sources: list[_EndWrite]) -> "pl.DataFrame | None":
    """``[node, value]`` (MWh, sorted by node): per node the level of the latest end holding it."""
    latest: dict[str, float] = {}
    for write in sources:
        if write.state is None:
            continue
        for node, value in zip(write.state["node"].cast(pl.Utf8).to_list(),
                               write.state["value"].cast(pl.Float64, strict=False).to_list()):
            latest[node] = 0.0 if value is None else float(value)
    if not latest:
        return None
    nodes = sorted(latest)
    return pl.DataFrame({"node": nodes, "value": [latest[n] for n in nodes]},
                        schema={"node": pl.Utf8, "value": pl.Float64})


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
    * ``energy`` (MWh): the sum of each cell's value pro rata to the share of the cell inside the step (a cell
      wholly inside: its value);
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
            # an energy cell wholly inside the step counts whole (no v·d/d rounding)
            weighted += (v * overlap if kind == "power" else v if overlap >= d - _EPS else v * overlap / d)
        if covered <= _EPS:
            out.append(None)
        else:
            out.append(weighted / covered if kind == "power" else weighted)
    return out


def clock_from_time_index(time_index) -> Callable[[str, str, float], "Cell | None"]:
    """The clock adapter of the run's ``_carry_routing._TimeIndex``: ``(period, step, duration) → Cell`` on the step
    clock's hours (``start_hours``), ranked by the period's rank (``position``); None for a step it cannot place.  A
    step that two solves place on different base timelines starts at its hours on the period's first base timeline
    (where ``position`` places it), so the order of the clock is the order of ``position``."""
    def place(period: str, step: str, duration: float) -> "Cell | None":
        pos = time_index.position(period, step)
        if pos is None:
            return None
        hours = time_index.start_hours(period, step)
        if hours is None:
            placed = time_index.timeline_position(period, step)
            if placed is None:
                return None
            hours = (placed[1], time_index.hours(placed[1], 0, placed[2]))
        return Cell(time_index.base_of(period), pos[0], hours[1], float(duration))
    return place


__all__ = ["Cell", "RealizedEnd", "RealizedTimeline", "SERIES_KINDS", "STEP_GROUP", "TOTALS", "TimePoint", "TotalSpec", "add_totals", "empty_total",
           "clock_from_time_index", "resample"]
