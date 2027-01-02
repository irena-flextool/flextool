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
solve caps by fix_usage, the terms of a period_total user constraint).  A sub-solve writes one increment per quantity: per (keys, base period) the sum
over its realized cells in that period (summing per cell would re-associate the float sums).  :meth:`total` folds
the increments written before the reader started (a realization sibling: before its parent started), in write order.
Run order, not the reader's first step, bounds what a running total holds: a solve may hold periods that earlier
solves realized, and the realized cells the solves of a run write are
disjoint (``_realized_overlap``: the last solve that realizes a period wins).

**Series** (``write_series`` / :meth:`history`): values per cell (a power, an energy, an event count, a level) read
back over any span at the reader's own steps through :func:`resample`, the one resolution mapper.  A later write
replaces the hours it covers of the earlier ones (:func:`_supersede`).  An end state may carry series of its own
(``RealizedEnd.series``: the realized parts of the open windows, the holding history, ``solve._realized_windows``):
``write_end`` places them on the clock under the end's write, so they are read through the same visible ends as the
end state itself (``seqs``: the writes of :meth:`ends_read`).

**Fixes** (:data:`FIXES`, ``write_fixes`` / :meth:`fixes` / :meth:`lower` / :meth:`release` / :meth:`expire`): what
the planning rolls of a market design fixed for the later rolls (``solve._fix_ledger``, ``specs/market_simulation/
design.md`` §4), per design, decision type, entity key and cell — the cells of the design solve's steps on the step
clock (``_run_model._market_clock.DesignClock``, the one adapter between the stage parameters' hours and this clock).
A planning roll writes its step values onto the cells of its delivery window (:func:`resample` ``power``: a power or a
count holds over its step); a later write of a key and cell replaces the earlier one.  A roll reads at each of its
steps that every cell inside it holds a fix of the duration-weighted mean (``whole``); a forecast copy's step reads the
cells of its base period, so a fix holds in every forecast.  A roll that lowers a fix to its data scales the cells
(never raised again), one that releases a storage's fixes drops them to the end of their window; a forecast copy's own
lowering or release is not written back.  The values as written stay beside them (``decided``, the market report's
last fixed schedule).  Fixes of the cells that end at or before a roll's decision expire.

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

from bisect import bisect_left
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


@dataclass(frozen=True)
class TotalSpec:
    """A running total: its key columns (besides ``period``), the columns that add up across writes, the columns
    whose latest write wins, whether it is counted per solve instance (``scope``), and whether an instance counts what the
    solves contained in its sub-solves realized too (``nested``)."""
    keys: tuple[str, ...]
    sums: tuple[str, ...]
    lasts: tuple[str, ...] = ()
    scoped: bool = False
    nested: bool = False


#: The running totals.  The column names are those of the ``handoff/*`` frames the readers take
#: (``_provider_translators._HANDOFF_EMPTY_SCHEMAS``), so :meth:`RealizedTimeline.total` is the frame they read.
TOTALS: dict[str, TotalSpec] = {
    # tonnes net of removal, and the same tonnes × years_represented / period_share of the realizing solve
    "co2": TotalSpec(keys=("group",), sums=("value", "represented")),
    # the represented tonnes again, per solve instance: what its own earlier rolls emitted
    "own_co2": TotalSpec(keys=("group",), sums=("represented",), scoped=True),
    # what the solvers' tolerance leaves open in them (_co2_accumulators.co2_realized), in the same two units
    "co2_rounding": TotalSpec(keys=("group",), sums=("value", "represented")),
    # MWh bought per finite ladder tier, and the same MWh × years_represented / period_share of the realizing solve
    "commodity": TotalSpec(keys=("commodity", "tier"), sums=("p_ladder_cum_realized_mwh", "represented")),
    # simulated hours
    "sim_hours": TotalSpec(keys=(), sums=("p_ladder_cum_sim_hours",)),
    # net flow into a flow group with a cumulative limit (MWh, weighted), its weighted hours, and the
    # years_represented / period_share of the solve that realized the period last
    "flowgroup": TotalSpec(keys=("group",), sums=("flow", "hours"), lasts=("weight",)),
    # MWh drawn from a storage an upper solve caps by fix_usage, per solve instance: its earlier sub-solves drew it, or the
    # dispatch below them (a rolling storage solve between a plan and its dispatch realizes nothing itself)
    "storage_usage": TotalSpec(keys=("node",), sums=("value",), scoped=True, nested=True),
    # the flow and online terms of a period_total user constraint (Σ step_duration · timestep_weight · terms) and
    # their hours (Σ step_duration · timestep_weight)
    "user_constraint": TotalSpec(keys=("constraint",), sums=("value", "hours")),
}

#: The decision types a market design fixes and their entity keys (``solve._fix_ledger``): units online per process,
#: the flow (MW) of a process arc, the reserve award (MW) of a process per reserve, direction and node.
FIXES: dict[str, tuple[str, ...]] = {
    "online": ("process",),
    "flow": ("process", "source", "sink"),
    "reserve": ("process", "reserve", "upDown", "node"),
}


@dataclass
class _Fix:
    value: "float | None"   # the fix later rolls hold: lowered, never raised; None once released
    decided: float          # as the planning roll wrote it (the market report's last fixed schedule)
    until: "TimePoint"      # where the delivery window of the writer ends (release)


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
    levels: "dict[str, float] | None"   # node → level (MWh) of ``state`` (a null level is 0.0), else None


def _seq_of(write) -> int:
    return write.seq


@dataclass
class _Chain:
    """The ends the readers of one nesting level continue from (:meth:`RealizedTimeline._end_sources`), shared while
    each reader starts no earlier, in run order and in time, than the one before it: append-only, so a reader keeps
    its length of it.  ``left_out``: the ends at the level or deeper written before ``cutoff`` that did not lie
    before ``first`` (re-tested by the next reader)."""
    writes: list                        # oldest first
    pos: dict                           # seq → index in ``writes``
    holders: dict                       # node → the latest of ``writes`` holding its level
    stepped: "_EndWrite | None"         # the latest of ``writes`` with a realized step
    left_out: list
    cutoff: int
    head: int                           # the ends ``_ends[:head]`` (those written before ``cutoff``) are taken in
    first: "TimePoint | None"
    version: int                        # ``RealizedTimeline._version`` it was built at

    def add(self, write: "_EndWrite") -> None:
        self.pos[write.seq] = len(self.writes)
        self.writes.append(write)
        for node in write.levels or ():
            self.holders[node] = write
        if write.end_step is not None:
            self.stepped = write


@dataclass(frozen=True)
class _Read:
    """What a reader continues from: the first ``n`` ends of ``chain``, the end holding each node's level and the
    latest end with a step among them."""
    chain: _Chain
    n: int
    holders: dict
    stepped: "_EndWrite | None"


class SeqsRead:
    """The write numbers of the ends a reader continues from (:meth:`RealizedTimeline.seqs_read`), plus ``also``,
    from ``at_least`` on: a set view on the reader's chain (membership by position, no set built per read)."""
    __slots__ = ("_writes", "_pos", "_n", "_also", "_lo")

    def __init__(self, read: "_Read | None", also: "int | None" = None, lo: "int | None" = None) -> None:
        self._writes = read.chain.writes if read is not None else []
        self._pos = read.chain.pos if read is not None else {}
        self._n = read.n if read is not None else 0
        self._also, self._lo = also, lo

    def _base(self, seq: int) -> bool:
        i = self._pos.get(seq)
        return i is not None and i < self._n

    def __contains__(self, seq: object) -> bool:
        if self._lo is not None and not seq >= self._lo:
            return False
        return self._base(seq) or (self._also is not None and seq == self._also)

    def __iter__(self):
        for i in range(self._n):
            seq = self._writes[i].seq
            if self._lo is None or seq >= self._lo:
                yield seq
        if self._also is not None and not self._base(self._also) and (self._lo is None or self._also >= self._lo):
            yield self._also

    def __bool__(self) -> bool:
        return next(iter(self), None) is not None

    def at_least(self, seq: int) -> "SeqsRead":
        """The writes of these from ``seq`` on."""
        out = SeqsRead(None, self._also, seq if self._lo is None else max(seq, self._lo))
        out._writes, out._pos, out._n = self._writes, self._pos, self._n
        return out


#: How a series value maps onto other steps (:func:`resample`).
SERIES_KINDS = ("power", "energy", "event", "level")


@dataclass(frozen=True)
class _Increment:
    seq: int                # write order
    writer: str             # the sub-solve that wrote it
    scope: object           # its solve instance (scoped totals)
    rows: dict              # (keys..., period) -> {column: value}


class RealizedTimeline:
    """The run's realized history (module docstring).  One per cascade run, entries in run order.

    ``place``: ``(period, step, duration) → Cell | None`` (:func:`clock_from_time_index`); ``siblings``: realization
    sibling sub-solve → its parent sub-solve (it reads what its parent could read); ``scope_of``: sub-solve → its
    solve instance (scoped totals); ``parent_roll``: sub-solve → the sub-solve it is nested in (None at the top
    level; :meth:`nesting_level`).
    """

    def __init__(self, place: Callable[[str, str, float], "Cell | None"], *, siblings: "dict | None" = None,
                 scope_of: "dict | None" = None, parent_roll: "dict | None" = None,
                 said_before: "Callable[[str, str], bool]" = lambda _solve, _writer: False) -> None:
        self._place = place
        self._siblings = dict(siblings or {})
        self._scope_of = dict(scope_of or {})
        self._parent_roll = dict(parent_roll or {})
        #: ``(sub-solve, the writer of an end that it cannot continue from) → whether W-0502 has nothing to add``
        self._said_before = said_before
        self._ends: list[_EndWrite] = []
        self._read: dict[str, RealizedEnd] = {}
        self._written: dict[str, RealizedEnd] = {}
        self._warned: set = set()
        #: quantity → scope (None: an unscoped total) → increments in write order
        self._totals: dict[str, dict[object, list[_Increment]]] = {q: {} for q in TOTALS}
        #: (quantity, scope, whether the read is a sub-solve's) → (the number of its increments folded, the fold): a
        #: read folds only what came after.  A sub-solve's reads and the reads of every increment (after a write) keep
        #: separate folds: a realization sibling reads at its parent's start after the parent's write was read.
        self._folds: dict[tuple, tuple[int, dict]] = {}
        #: quantity → keys → ``(seq, cell, value)`` in write order
        self._series: dict[str, dict[tuple, list[tuple[int, Cell, float]]]] = {}
        #: sub-solve → the ends it continues from (:meth:`state_at`)
        self._reads: dict[str, _Read] = {}
        #: nesting level → the chain its last reader read; ``_version`` counts the ends replaced (it invalidates them)
        self._chains: dict[int, _Chain] = {}
        self._version = 0
        self._seq = 0
        self._cutoff: dict[str, int] = {}
        #: design → decision type → key → cell → fix (*Fixes*)
        self._fixes: dict[str, dict[str, dict[tuple, dict[Cell, _Fix]]]] = {}
        #: sub-solve → the steps it read its fixes at (an active time list) and its steps placed on the clock
        self._fix_steps: dict["str | None", tuple[dict, dict]] = {}
        self._fixes_read: dict["str | None", dict[str, pl.DataFrame]] = {}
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

    def _scopes_of_write(self, spec: TotalSpec, solve: str) -> list[object]:
        """The scopes that an increment of ``solve`` counts in: None for an unscoped total, else its solve instance and, for
        a ``nested`` one, the instances of the sub-solves that contain it."""
        if not spec.scoped:
            return [None]
        scopes = [self.scope(solve)]
        node = self._siblings.get(solve, solve)
        while spec.nested and (node := self._parent_roll.get(node)) is not None and (scope := self.scope(node)) not in scopes:
            scopes.append(scope)
        return scopes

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

    # -- totals --------------------------------------------------------------------------------------------------

    def write_total(self, quantity: str, frame: "pl.DataFrame | None", *, solve: "str | None" = None) -> None:
        """Add the increment ``frame`` (the key columns of ``TOTALS[quantity]``, ``period`` and its value columns) that
        ``solve`` (default: the sub-solve started last) realized."""
        spec = TOTALS[quantity]
        solve = self.current if solve is None else solve
        if frame is None or frame.height == 0:
            return
        rows = _rows(spec, frame)
        for scope in self._scopes_of_write(spec, solve):
            self._totals[quantity].setdefault(scope, []).append(_Increment(self._seq, solve, scope, rows))
        self._seq += 1

    def total(self, quantity: str, *, solve: "str | None" = None, scope: object = None) -> "pl.DataFrame | None":
        """The running total of ``quantity`` that ``solve`` reads (module docstring): the increments written before it
        started (``solve`` None: every increment), of its solve instance ``scope`` for a scoped total.  Columns
        ``(*keys, period, *sums, *lasts)``, sorted by key; None when nothing is realized."""
        spec = TOTALS[quantity]
        scope = scope if spec.scoped else None
        increments = self._totals[quantity].get(scope, [])
        upto = (len(increments) if solve is None else
                bisect_left(increments, self._cutoff.get(solve, self._seq), key=_seq_of))
        key = (quantity, scope, solve is not None)
        done, acc = self._folds.get(key, (0, {}))
        if done <= upto:
            _fold_into(spec, acc, (inc.rows for inc in increments[done:upto]))
            self._folds[key] = (upto, acc)
        else:   # a reader that started before the last one read: fold its increments anew
            acc = _fold_into(spec, {}, (inc.rows for inc in increments[:upto]))
        return _frame(spec, acc)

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

    def _series_visible(self, seq: int, solve: "str | None", seqs: "frozenset | SeqsRead | None") -> bool:
        if seqs is not None:
            return seq in seqs
        return seq < (self._cutoff.get(solve, self._seq) if solve is not None else self._seq)

    def series_keys(self, quantity: str, *, solve: "str | None" = None,
                    seqs: "frozenset | SeqsRead | None" = None) -> list[tuple]:
        """The keys of ``quantity`` with a value ``solve`` may read (written before it started; ``seqs``: only those
        writes), sorted."""
        return sorted(k for k, rows in self._series.get(quantity, {}).items()
                      if any(self._series_visible(seq, solve, seqs) for seq, _c, _v in rows))

    def cells(self, quantity: str, keys: tuple, kind: str, *, base: "str | None" = None, solve: "str | None" = None,
              seqs: "frozenset | SeqsRead | None" = None, since: "float | None" = None) -> list[tuple[float, float, float]]:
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
               seqs: "frozenset | SeqsRead | None" = None) -> "tuple[int, Cell, float] | None":
        """The ``(seq, cell, value)`` of ``quantity`` of ``keys`` written last of what ``solve`` may read (a value that
        belongs to its keys, not to hours: a window's start state or limit; ``seq`` its write); None without one."""
        rows = [(seq, c, v) for seq, c, v in self._series.get(quantity, {}).get(tuple(keys), [])
                if self._series_visible(seq, solve, seqs)]
        return rows[-1] if rows else None

    def history(self, quantity: str, keys: tuple, base: "str | None", steps: list[tuple[float, float]], kind: str,
                *, solve: "str | None" = None, seqs: "frozenset | SeqsRead | None" = None) -> list["float | None"]:
        """The realized ``quantity`` of ``keys`` in base period ``base`` (None: keys that hold their period) mapped onto
        ``steps`` (``(start, duration)``
        hours, :func:`resample` of ``kind``), of what ``solve`` may read (written before it started; ``seqs``: only
        those writes, e.g. the ends it continues from, :meth:`ends_read`).  A later write replaces the hours it covers of
        the earlier ones, whatever their step lengths (:func:`_supersede`)."""
        return resample(self.cells(quantity, keys, kind, base=base, solve=solve, seqs=seqs), steps, kind)


    # -- fixes of a market design ---------------------------------------------------------------------------------

    def place_steps(self, steps: dict) -> dict[tuple[str, str], Cell]:
        """``{(period, step): cell}`` of the active time list ``steps`` (``{period: [entry, ...]}``), and each step
        under its base period too (a forecast copy's step under its fan's period, where that period does not hold the
        step itself).  Raises ValueError for a step the clock cannot place."""
        own: dict[tuple[str, str], Cell] = {}
        for period, entries in steps.items():
            for entry in entries:
                cell = self.cell(period, entry.timestep, float(entry.duration))
                if cell is None:
                    raise ValueError(f"realized timeline: step ({period}, {entry.timestep}) is not on the run's clock")
                own[(str(period), str(entry.timestep))] = cell
        out = dict(own)
        for (_period, step), cell in own.items():
            out.setdefault((cell.base, step), cell)
        return out

    def _placed(self, steps: "dict | None") -> dict[tuple[str, str], Cell]:
        if steps is not None:
            return self.place_steps(steps)
        if self.current not in self._fix_steps:
            raise ValueError(f"realized timeline: sub-solve {self.current!r} read no fixes (fixes) to place its steps")
        return self._fix_steps[self.current][1]

    def fix_steps(self, solve: "str | None" = None) -> dict:
        """The active time list ``solve`` (default: the sub-solve started last) read its fixes at (:meth:`fixes`)."""
        return self._fix_steps[self.current if solve is None else solve][0]

    def fixes_read(self, solve: "str | None" = None) -> dict[str, pl.DataFrame]:
        """The fixes ``solve`` (default: the sub-solve started last) read at its start (:meth:`fixes`)."""
        return self._fixes_read.get(self.current if solve is None else solve, {})

    def on_cells(self, frames: "dict[str, pl.DataFrame]", cells: list[Cell], *, steps: "dict | None" = None
                 ) -> dict[str, pl.DataFrame]:
        """``frames`` ``{name: [keys…, period, step, value]}`` (powers at the steps of ``steps``, an active time list;
        None: those the sub-solve started last read its fixes at) on ``cells``: ``{name: [keys…, cell, value]}``,
        ``cell`` the index in ``cells``, per key :func:`resample` ``power`` of its values onto each cell inside one of
        its steps (a step's value on each cell inside it), in the order of the frame's rows, then of ``cells``.  Where
        a key has a row at a step of its base period and one at a forecast copy of the step, the base period's holds
        (``engine.output._market_report.prices_on_timeline`` takes the same row)."""
        placed = self._placed(steps)
        targets: dict[str, list[tuple[int, Cell]]] = {}
        for i, cell in enumerate(cells):
            targets.setdefault(cell.base, []).append((i, cell))
        out: dict[str, pl.DataFrame] = {}
        for name, frame in frames.items():
            keys = [c for c in frame.columns if c not in ("period", "step", "value")]
            order: list[tuple[tuple, Cell]] = []
            held: dict[tuple, dict[Cell, float]] = {}
            for row in frame.select(*keys, "period", "step", "value").iter_rows():
                cell = placed.get((str(row[-3]), str(row[-2])))
                if cell is None or row[-1] is None:
                    continue
                key = tuple(str(k) for k in row[:-3])
                order.append((key, cell))
                if cell.base == str(row[-3]) or cell not in held.get(key, {}):
                    held.setdefault(key, {})[cell] = float(row[-1])
            values: dict[tuple, dict[int, float]] = {}
            for key, by_cell in held.items():
                by_base: dict[str, list[tuple[float, float, float]]] = {}
                for cell, value in by_cell.items():
                    by_base.setdefault(cell.base, []).append((cell.start, cell.duration, value))
                for base, cells_of_key in by_base.items():
                    on = targets.get(base, [])
                    mapped = resample(cells_of_key, [(c.start, c.duration) for _i, c in on], "power")
                    values.setdefault(key, {}).update((i, v) for (i, _c), v in zip(on, mapped) if v is not None)
            rows, seen = [], set()
            for key, step in order:
                for i, cell in targets.get(step.base, []):
                    if (key, i) not in seen and _inside(cell, step) and i in values.get(key, {}):
                        seen.add((key, i))
                        rows.append((*key, i, values[key][i]))
            out[name] = pl.DataFrame(rows, schema={**dict.fromkeys(keys, pl.Utf8), "cell": pl.Int64,
                                                   "value": pl.Float64}, orient="row")
        return out

    def write_fixes(self, design: str, schedule: "dict[str, pl.DataFrame]", cells: list[Cell], until: TimePoint,
                    *, steps: "dict | None" = None) -> dict[str, pl.DataFrame]:
        """Take the ``schedule`` ``{decision type: [keys…, period, step, value]}`` of a planning roll of ``design`` (at
        ``steps``; None: the steps the sub-solve started last read its fixes at) on ``cells``, the cells of the design
        steps of its delivery window, which ends at ``until`` (:meth:`on_cells`); a key and cell written before is
        replaced (the latest decision wins).  Returns what it wrote (:meth:`on_cells`)."""
        written = self.on_cells(schedule, cells, steps=steps)
        tables = self._fixes.setdefault(design, {})
        for kind, frame in written.items():
            table = tables.setdefault(kind, {})
            for row in frame.select(*FIXES[kind], "cell", "value").iter_rows():
                value = float(row[-1])
                table.setdefault(tuple(row[:-2]), {})[cells[row[-2]]] = _Fix(value, value, until)
        return written

    def fixes(self, design: str, steps: dict, *, decided: bool = False) -> dict[str, pl.DataFrame]:
        """``{decision type: [keys…, period, step, value]}``: the fixes of ``design`` at the steps of ``steps`` (an
        active time list; a forecast copy's step at its base period's cells), each step that every cell inside it
        holds a fix of, the :func:`resample` ``power`` mean (``whole``).  ``decided``: the values as written (never
        lowered or released; the market report).  The fixes (not ``decided``) are kept as what the sub-solve started
        last read (:meth:`fixes_read`), its steps for :meth:`lower`, :meth:`release` and :meth:`write_fixes`."""
        placed = self.place_steps(steps)
        own = [(str(p), str(e.timestep), placed[(str(p), str(e.timestep))]) for p, entries in steps.items()
               for e in entries]
        tables = self._fixes.get(design, {})
        out: dict[str, pl.DataFrame] = {}
        for kind, keys in FIXES.items():
            rows = []
            for key, held in tables.get(kind, {}).items():
                by_base: dict[str, list[tuple[float, float, float]]] = {}
                for cell, fix in held.items():
                    value = fix.decided if decided else fix.value
                    if value is not None:
                        by_base.setdefault(cell.base, []).append((cell.start, cell.duration, value))
                for base, values in by_base.items():
                    on = [(p, s, c) for p, s, c in own if c.base == base]
                    for (p, s, _c), value in zip(on, resample(values, [(c.start, c.duration) for _p, _s, c in on],
                                                              "power", whole=True)):
                        if value is not None:
                            rows.append((*key, p, s, value))
            out[kind] = (pl.DataFrame(rows, schema={**dict.fromkeys(keys, pl.Utf8), "period": pl.Utf8,
                                                    "step": pl.Utf8, "value": pl.Float64}, orient="row")
                         .sort([*keys, "period", "step"]))
        if not decided:
            # Only the sub-solve that reads last is closed later (lower, release, write_fixes).
            self._fix_steps = {self.current: (steps, placed)}
            self._fixes_read = {self.current: out}
        return out

    def _own_cells(self, frame: pl.DataFrame, keys: tuple[str, ...], placed: dict) -> dict[tuple, list[Cell]]:
        """key → the cells of its rows' steps (``[keys…, period, step]``), without the rows of forecast copies: what
        a roll lowered or released at a forecast's step is that forecast's data, not the realized timeline's."""
        out: dict[tuple, list[Cell]] = {}
        for row in frame.select(*keys, "period", "step").iter_rows():
            cell = placed.get((str(row[-2]), str(row[-1])))
            if cell is not None and cell.base == str(row[-2]):
                out.setdefault(tuple(str(k) for k in row[:-2]), []).append(cell)
        return out

    def lower(self, design: str, lowered: "dict[str, pl.DataFrame] | None", *, steps: "dict | None" = None) -> None:
        """Keep the fixes a roll (at ``steps``; None: the sub-solve started last) lowered to its data
        (``flex_data._fix_caps``: ``{decision type: [keys…, period, step, before, after]}``): each cell inside a
        lowered step is scaled by after / before, so the step's mean becomes the lowered value and no later roll reads
        the earlier value (a fix is lowered, never raised again; signs kept).  A forecast copy's lowering is not
        written back."""
        if not lowered:
            return
        placed = self._placed(steps)
        tables = self._fixes.get(design, {})
        for kind, frame in lowered.items():
            if frame is None or frame.height == 0:
                continue
            keys = FIXES[kind]
            table = tables.get(kind, {})
            for row in frame.select(*keys, "period", "step", "before", "after").iter_rows():
                at = placed.get((str(row[-4]), str(row[-3])))
                held = table.get(tuple(str(k) for k in row[:-4]))
                if at is None or at.base != str(row[-4]) or not held:
                    continue
                factor = row[-1] / row[-2] if row[-2] != 0.0 else 0.0
                for cell, fix in held.items():
                    if fix.value is not None and _inside(cell, at):
                        fix.value = fix.value * factor

    def release(self, design: str, released: "dict[str, pl.DataFrame] | None", *,
                steps: "dict | None" = None) -> None:
        """Drop the fixes a roll (at ``steps``; None: the sub-solve started last) released for the rest of their
        window (a storage whose level cannot follow its fixes, ``flex_data._fix_storage``: ``{decision type: [keys…,
        period, step]}``, the first released step of each key): per key, its fixes from the start of that step up to
        the latest window end of its fixes inside it.  A later write (a later window) holds again.  The values as
        written stay for the market report (``decided``)."""
        if not released:
            return
        placed = self._placed(steps)
        tables = self._fixes.get(design, {})
        for kind, frame in released.items():
            if frame is None or frame.height == 0:
                continue
            table = tables.get(kind, {})
            for key, at in self._own_cells(frame, FIXES[kind], placed).items():
                held = table.get(key)
                if not held:
                    continue
                ends = [fix.until for cell, fix in held.items()
                        if fix.value is not None and any(_inside(cell, a) for a in at)]
                if not ends:
                    continue
                start, until = min(TimePoint(a.rank, a.start) for a in at), max(ends)
                for cell, fix in held.items():
                    point = TimePoint(cell.rank, cell.start)
                    if fix.value is not None and not _earlier(point, start) and _earlier(point, until):
                        fix.value = None

    def expire(self, design: str, point: TimePoint) -> None:
        """Drop the fixes of ``design`` on the cells that end at or before ``point`` (no later roll starts before it;
        a decision time is the start of a design step, ``DesignClock.point``)."""
        for table in self._fixes.get(design, {}).values():
            for key in list(table):
                table[key] = {cell: fix for cell, fix in table[key].items()
                              if _earlier(point, TimePoint(cell.rank, cell.start + cell.duration))}
                if not table[key]:
                    del table[key]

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
            replaced = {w.seq for w in self._ends[bisect_left(self._ends, cutoff, key=_seq_of):] if w.writer == solve}
            if replaced:
                self._ends = [w for w in self._ends if w.seq not in replaced]
                self._version += 1
                for by_keys in self._series.values():
                    for keys, rows in by_keys.items():
                        by_keys[keys] = [r for r in rows if r[0] not in replaced]
        state = end.roll_end_state
        if state is not None and state.height == 0:
            state = None
        end_step = end.end_step()
        if state is None and end_step is None:
            return
        levels = (None if state is None else
                  {node: 0.0 if value is None else float(value)
                   for node, value in zip(state["node"].cast(pl.Utf8).to_list(),
                                          state["value"].cast(pl.Float64, strict=False).to_list())})
        self._ends.append(_EndWrite(self._seq, solve, self.nesting_level(solve), end_step,
                                    self.point(*end_step) if end_step is not None else None, state, end, levels))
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
        read = self._end_sources(solve, first_step, quiet)
        self._reads[solve] = read
        last = read.stepped.realized if read.stepped is not None else None
        out = RealizedEnd(
            roll_end_state=_state_frame(read.holders),
            **{f: (getattr(last, f) if last is not None else None) for f in STEP_GROUP},
            unit_detail=last.unit_detail if last is not None else "none",
            online_left_out=frozenset(last.online_left_out or ()) if last is not None else frozenset())
        self._read[solve] = out
        return out

    def end_write(self, solve: str) -> "_EndWrite | None":
        """The write of the realized end ``solve`` wrote last; None when it wrote none (or one without a state)."""
        return next((w for w in reversed(self._ends) if w.writer == solve), None)

    def ends_read(self, solve: str) -> list[_EndWrite]:
        """The ends ``solve`` continues from (:meth:`state_at`), oldest first; empty before it read its end state."""
        read = self._reads.get(solve)
        return [] if read is None else read.chain.writes[:read.n]

    def seqs_read(self, solve: str, also: "int | None" = None) -> SeqsRead:
        """The write numbers of :meth:`ends_read` (the ``seqs`` of the series reads), and ``also`` (a write of its own),
        as a set view."""
        return SeqsRead(self._reads.get(solve), also)

    def levels_read(self, solve: str) -> "dict[str, _EndWrite]":
        """Per node the latest end of :meth:`ends_read` holding its level (the one ``solve`` continues it from)."""
        read = self._reads.get(solve)
        return {} if read is None else dict(read.holders)

    def level_end(self, solve: str, node: str) -> "_EndWrite | None":
        """The end ``solve`` continues the level of ``node`` from (:meth:`levels_read`); None without one."""
        read = self._reads.get(solve)
        return None if read is None else read.holders.get(node)

    def read(self, solve: str) -> "RealizedEnd | None":
        """The end state ``solve`` read at its start (:meth:`state_at`); None before it read one."""
        return self._read.get(solve)

    def written(self, solve: str) -> "RealizedEnd | None":
        """The realized end ``solve`` wrote last; None when it wrote none."""
        return self._written.get(solve)

    def _end_sources(self, solve: str, first_step: "tuple[str, str] | None",
                     quiet: "set | frozenset") -> _Read:
        """The ends ``solve`` may continue from, oldest first: written before it started, at its nesting level or
        deeper, and realized before its first step in time (when both points are known).  A reader that starts no
        earlier than the last reader of its level (in run order and in time) extends that reader's chain with the ends
        written since; any other is read from every end."""
        level = self.nesting_level(solve)
        cutoff = self._cutoff.get(solve, self._seq)
        first = self.point(*first_step) if first_step is not None else None
        head = bisect_left(self._ends, cutoff, key=_seq_of)
        # A sibling's parent realised its dispatch in the same window, so its end (written after the cutoff) is taken
        # only when it ends before the sibling's first step: the sibling starts after it.
        parent = self._siblings.get(solve)
        later = ([w for w in self._ends[head:] if w.writer == parent and w.end is not None and w.end < first]
                 if parent is not None and parent != solve and first is not None else None)
        chain = self._chains.get(level) if later is None else None
        if (chain is None or chain.version != self._version or cutoff < chain.cutoff
                or (first is not None and (chain.first is None or first < chain.first))
                or any(_lies_before(w, first) for w in chain.left_out)):
            chain = _Chain([], {}, {}, None, [], cutoff, head, first, self._version)
            taken = self._ends[:head] + (later or [])
            if later is None:
                self._chains[level] = chain
        else:   # every end the chain holds lies before ``first`` too; the ones it left out still do not
            taken = chain.left_out + self._ends[chain.head:head]
            chain.left_out = []
            chain.cutoff, chain.head, chain.first = cutoff, head, first
        for write in taken:
            if write.level < level:
                continue
            if _lies_before(write, first):
                chain.add(write)
                continue
            chain.left_out.append(write)
            key = (solve, write.writer)
            if key not in self._warned and not self._said_before(*key):
                self._warned.add(key)
                from flextool import run_warnings
                run_warnings.warn_grouped(
                    "W-0502", [write.writer], solve=solve,
                    details={write.writer: f"its state ends at {write.end_step}; solve '{solve}' starts at "
                                           f"{first_step}"})
        read = _Read(chain, len(chain.writes), dict(chain.holders), chain.stepped)
        if read.n == 0:
            self._warn_shallower(solve, level, cutoff, first, quiet)
        return read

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


def _inside(cell: Cell, step: Cell) -> bool:
    """Whether ``cell`` starts inside ``step`` (same base period)."""
    return cell.base == step.base and step.start - _EPS <= cell.start < step.start + step.duration - _EPS


def _earlier(a: TimePoint, b: TimePoint) -> bool:
    """``a`` before ``b`` on the clock (hours within ``_EPS`` are one point)."""
    return a.rank < b.rank or (a.rank == b.rank and a.hour < b.hour - _EPS)


def _lies_before(write: _EndWrite, first: "TimePoint | None") -> bool:
    """Whether the end ``write`` lies before the first step ``first`` (either unknown: it does)."""
    return first is None or write.end is None or write.end < first


def _state_frame(holders: dict) -> "pl.DataFrame | None":
    """``[node, value]`` (MWh, sorted by node): per node the level of the latest end holding it (``holders``)."""
    if not holders:
        return None
    nodes = sorted(holders)
    return pl.DataFrame({"node": nodes, "value": [holders[n].levels[n] for n in nodes]},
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


def _fold_into(spec: TotalSpec, acc: dict, writes) -> dict:
    """``acc`` (``{key: values}``) plus ``writes`` (an iterable of :func:`_rows` dicts, in write order), in place.  A
    key's first value is 0.0 + v, the sum the chained carriers formed (no -0.0)."""
    for rows in writes:
        for key, values in rows.items():
            held = acc.get(key)
            acc[key] = (_fold_row(spec, held, values) if held is not None else
                        {c: (None if values[c] is None else 0.0 + float(values[c])) for c in (*spec.sums, *spec.lasts)})
    return acc


def _frame(spec: TotalSpec, acc: dict) -> "pl.DataFrame | None":
    """The total ``acc`` of :func:`_fold_into` as a frame sorted by key; None without a row."""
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
    return _frame(spec, _fold_into(spec, {}, (_rows(spec, f) for f in frames if f is not None and f.height > 0)))


def resample(cells: list[tuple[float, float, float]], steps: list[tuple[float, float]],
             kind: str, *, whole: bool = False) -> list["float | None"]:
    """The values of ``cells`` (``(start, duration, value)`` hours on one base timeline) on ``steps`` (``(start,
    duration)``): the one resolution mapper of the run.

    * ``power`` (MW, also units online): the duration-weighted mean of the cells over the part of the step they
      cover; a cell wholly inside the step weighs by its duration, a wholly covered step divides by its own
      duration, and a step one cell covers alone takes that cell's value (a power holds over its step);
    * ``energy`` (MWh): the sum of each cell's value pro rata to the share of the cell inside the step (a cell
      wholly inside: its value);
    * ``event`` (a start-up count): the sum of the cells that start inside the step;
    * ``level`` (MWh at the end of a cell): the value of the cell that ends where the step ends.

    None for a step that no cell covers (``level``: no cell ends at its end); with ``whole`` (``power`` only) also
    for a step the cells do not cover wholly (the fixes of a market design: a step only partly inside a fixing window
    is not fixed)."""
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
        weighted, covered, count, only = 0.0, 0.0, 0, 0.0
        for a, d, v in cells:
            overlap = min(a + d, s1) - max(a, s0)
            if overlap <= _EPS or d <= 0:
                continue
            inside = overlap >= d - _EPS
            if kind == "power":
                # a cell wholly inside the step weighs by its duration (no (a + d) − a rounding)
                share = d if inside else overlap
                weighted += v * share
                covered += share
                count, only = count + 1, v
                continue
            covered += overlap
            # an energy cell wholly inside the step counts whole (no v·d/d rounding)
            weighted += v if inside else v * overlap / d
        if covered <= _EPS:
            out.append(None)
        elif kind != "power":
            out.append(weighted)
        elif covered >= dur - _EPS:
            out.append(only if count == 1 else weighted / dur)
        else:
            out.append(None if whole else weighted / covered)
    return out


def clock_from_time_index(time_index) -> Callable[[str, str, float], "Cell | None"]:
    """The clock adapter of the run's ``_carry_routing._TimeIndex``: ``(period, step, duration) → Cell`` on the step
    clock's hours (``start_hours``), ranked by the period's rank (``position``); None for a step it cannot place.  A
    step that two solves place on different base timelines starts at its hours on the period's first base timeline
    (where ``position`` places it), so the order of the clock is the order of ``position``.  A step of a ranked
    period's base timeline that no sub-solve holds (a step of a market design's clock that every stage covers with a
    longer step) is placed on that timeline (``timeline_position``)."""
    def place(period: str, step: str, duration: float) -> "Cell | None":
        pos = time_index.position(period, step)
        hours = time_index.start_hours(period, step) if pos is not None else None
        if hours is None:
            placed = time_index.timeline_position(period, step)
            if placed is None:
                return None
            pos, hours = (placed[0], placed[2]), (placed[1], time_index.hours(placed[1], 0, placed[2]))
        return Cell(time_index.base_of(period), pos[0], hours[1], float(duration))
    return place


__all__ = ["Cell", "FIXES", "RealizedEnd", "RealizedTimeline", "SERIES_KINDS", "STEP_GROUP", "SeqsRead", "TOTALS",
           "TimePoint", "TotalSpec", "add_totals", "empty_total",
           "clock_from_time_index", "resample"]
