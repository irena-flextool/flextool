"""Recursive solve structure builder — rolling/nested solve expansion.

Architecture notes
------------------

* This is the algorithmically most-complex orchestration module.  It
  walks the solve tree, expanding rolling-window solves into per-roll
  sub-solves and threading parent scope through nested ``contains_solves``
  chains.  Every orchestration phase downstream reads the flat
  ``all_solves`` list and per-solve time lists this module produces;
  any divergence manifests as wrong solve ordering, missing rolls, or
  mis-scoped active times.

* :class:`RecursiveSolveBuilder` mutates several fields of
  ``state.solve``:

  - ``roll_counter[solve] += 1`` per roll.  Reset at the start
    of every top-level ``define_solve_recursive`` call so repeated
    invocations on the same SolveConfig don't desync.
  - ``real_solves`` accumulates every solve name encountered (including
    renamed solves).
  - ``first_of_complete_solve`` / ``last_of_solve`` track per-complete-solve
    boundary names for state initial / terminal constraints downstream.
  - ``derive_solve(...)`` is invoked for the single-matching-period
    rename path which fans an input solve into ``solve + "_" + period``.

* :func:`get_active_time` is imported from :mod:`_timeline` and called
  at every node of the tree walk.

Behavioural quirks
------------------

* **Rolling expansion** produces names ``solve + "_roll_" + str(counter)``.
  The counter is sourced from ``state.solve.roll_counter[solve]`` and
  incremented per roll.

* **Single-matching-period rename**: when a child solve's period set
  intersects its parent's by exactly one period, the child is renamed
  to ``solve + "_" + period`` and ``derive_solve`` carbon-copies the
  parent's per-solve dicts under the new name (its period lists included;
  its active time is its one period).  A renamed solve with none of the
  scope period lists for its period gets the empty-scope fallback at the
  parent_scope computation site.

* **Multi-period child** (``len(matching_periods) > 1``) is the
  single-solve-with-multi-period parent case: keep the original solve
  name and let the active-time filter constrain it later.

* **A solve below a rolling solve** gets the time steps that the roll
  realizes (:meth:`RecursiveSolveBuilder._steps_in_roll`): the rolls of a
  contained rolling solve go over these and no further.  A roll in which it
  has no step runs without it.

* **A name runs once.**  A single solve has one name for all its runs, so
  a contained single solve that would run a second time stops the run.

* **"More than one solve in a rolling solve, not managed"** raise:
  the fix-storage handoff between sibling rolling children of a
  rolling parent isn't implemented downstream.
"""
from __future__ import annotations

import bisect
import itertools
import logging
from collections import namedtuple
from typing import TYPE_CHECKING, NamedTuple

from flextool import run_warnings
from flextool.engine.input._market_config import MARKET_DESIGN
from flextool.engine.input._solve_state import (
    FlexToolConfigError,
    SolveResult,
)
from flextool.engine.input._timeline import get_active_time
from flextool.engine.solve._stochastic import connect_two_timelines

if TYPE_CHECKING:
    from flextool.engine.input._solve_state import RunnerState


# Module-level logger for advisories that must survive the cascade's
# deliberate ERROR-silencing of the per-run ``state.logger`` (see
# :meth:`RecursiveSolveBuilder._warn_if_rolling_carries_invest`).
_MODULE_LOGGER = logging.getLogger(__name__)


#: Hours by which the sums of step lengths of two timelines may differ at the same moment.
_HOURS_TOL = 1e-6


# ---------------------------------------------------------------------------
# ParentSolveInfo — walked through the tree
# ---------------------------------------------------------------------------


ParentSolveInfo = namedtuple("ParentSolveInfo", ["solve", "roll"])
"""Parent context threaded into recursive ``define_solve_recursive`` calls.

* ``solve``: parent solve name, or ``None`` for top-level solves.
* ``roll``: parent's per-roll name, or ``None`` if the parent is single-
  solve mode (or the call is top-level).
"""


class _HandedDown(NamedTuple):
    """The time of one period that a solve hands down to a rolling solve that it contains."""

    steps: set[int]             # the steps of the contained solve in it (their index), over all rolls of the solve above
    names: tuple[str, str]      # the solve above and the contained one, as they run
    whole: list                 # all steps of the contained solve in the period
    rolls: bool                 # the solve above rolls: it hands down the time that it has, a single solve whole periods


# ---------------------------------------------------------------------------
# RecursiveSolveBuilder
# ---------------------------------------------------------------------------


class RecursiveSolveBuilder:
    """Walks the solve tree and produces the flat ``all_solves`` ordering.

    The entry point :meth:`define_solve_recursive` is called once per
    top-level solve in ``state.solve.model_solve``.  It dispatches to
    :meth:`_process_rolling_solve` or :meth:`_process_single_solve`
    based on the current solve's ``solve_mode`` and threads parent
    scope through any ``contains_solves`` chains.
    """

    def __init__(self, state: "RunnerState") -> None:
        self.state = state
        self.logger: logging.Logger = state.logger
        # Solve names already warned about carrying investment intent into a
        # flat rolling_window solve (see :meth:`_warn_if_rolling_carries_invest`).
        # Keyed by base solve name so the warning fires once per PARENT rolling
        # solve, never once per roll.
        self._rolling_invest_warned: set[str] = set()
        # A contained single solve: ``{its name: the solve that contains it}`` of its run (:meth:`_check_runs_once`).
        self._single_runs: dict[str, str] = {}
        # A solve renamed for one period of its containing solve: ``{renamed name: base solve}``.
        self._renamed_from: dict[str, str] = {}
        # ``{(contained solve, rolling solve): whether a roll had a time step for it}``, in the tree being walked.
        self._found_in_rolls: dict[tuple[str, str], bool] = {}
        # The hours from the start of the timeline to each step, of two solves in a period (:meth:`_steps_in_roll`);
        # kept while a tree is walked.
        self._hours_of_steps: dict[tuple[str, str, str], tuple[dict[str, float], dict[str, float]]] = {}
        #: ``{complete solve: {period: its steps}}`` of the solves of the run, all their periods: what its rolls are to
        #: realize together, of the periods that it realizes (``_realized_overlap.unrealized_steps``).
        self.steps_to_run: dict[str, dict[str, list]] = {}
        #: ``{period: the steps that a rolling_duration cuts off}``, of whichever solve has it.
        self.cut_off: dict[str, list] = {}
        # ``{contained rolling solve: {the solve that contains it: {period: what it hands down}}}``, in run order.
        self._handed_down: dict[str, dict[str, dict[str, _HandedDown]]] = {}

    # ------------------------------------------------------------------
    # Rolling expansion
    # ------------------------------------------------------------------

    def create_rolling_solves(
        self,
        solve: str,
        full_active_time_list: dict,
        jump: float,
        horizon: float,
        duration: float = -1,
    ) -> tuple[list[str], dict, dict]:
        """Expand *solve* into an overlapping sequence of "rolls".

        Each roll is a sub-solve with name ``solve + "_roll_" + str(roll_counter)``
        whose active-time list is a slice of *full_active_time_list*
        bounded by the roll's start and horizon, and whose realized-time
        list is a slice from the start to the next jump boundary.  The
        ``state.solve.roll_counter[solve]`` counter is incremented per
        roll produced.

        Args:
            solve: Parent solve name (without roll suffix).
            full_active_time_list: ``{period: [ActiveTimeEntry, ...]}``
                covering the entire solve's domain.
            jump: Per-roll commitment horizon (hours).
            horizon: Per-roll optimisation horizon (hours).
            duration: Total duration (hours) the rolling sequence
                should cover.  ``-1`` means "until the active time
                list is exhausted".

        Returns:
            ``(roll_solve_names, active_time_lists, realized_time_lists)``.

        Raises:
            FlexToolConfigError: *full_active_time_list* has no time step.
        """
        active_time_lists: dict = dict()
        realized_time_lists: dict = dict()
        solves: list[str] = []
        starts: list[list] = []
        jumps: list[list] = []
        horizons: list[list] = []
        duration_counter: float = 0
        horizon_counter: float = 0
        jump_counter: float = 0
        started: bool = False
        ended: bool = False
        last_index: list = [None, None]

        # Single-pass walk: record ``[period, index]`` pairs at each
        # jump / horizon / duration boundary.
        for period, active_time in list(full_active_time_list.items()):
            for i, step in enumerate(active_time):
                if not ended:
                    if started:
                        if duration_counter >= float(duration) and duration != -1:
                            jumps.append(last_index)
                            horizons.append(last_index)
                            ended = True
                            break
                        if jump_counter >= float(jump):
                            jumps.append(last_index)
                            starts.append([period, i])
                            jump_counter -= float(jump)
                        if horizon_counter >= float(horizon):
                            horizons.append(last_index)
                            horizon_counter -= float(jump)
                        horizon_counter += float(step.duration)
                        jump_counter += float(step.duration)
                        duration_counter += float(step.duration)
                        last_index = [period, i]
                    else:
                        starts.append([period, i])
                        started = True
                        horizon_counter += float(step.duration)
                        jump_counter += float(step.duration)
                        duration_counter += float(step.duration)
                        last_index = [period, i]
        if not started:
            message = f"Rolling solve '{solve}' has no time steps: check its period_timeset and its timesets"
            self.logger.error(message)
            raise FlexToolConfigError(message)

        # If a roll opened but didn't end (no jump/horizon boundary
        # crossed before the active time exhausted), close it at the
        # last index.
        diff = len(starts) - len(horizons)
        for _ in range(0, diff):
            horizons.append(last_index)
        diff = len(starts) - len(jumps)
        for _ in range(0, diff):
            jumps.append(last_index)

        # Pre-compute ordered period list for index-based range extraction.
        period_order = list(full_active_time_list.keys())
        period_pos = {p: i for i, p in enumerate(period_order)}

        # Slice the full active-time list per-roll using the recorded
        # boundary indexes.
        for index, roll_start in enumerate(starts):
            solve_name = solve + "_roll_" + str(self.state.solve.roll_counter[solve])
            self.state.solve.roll_counter[solve] += 1
            solves.append(solve_name)
            active = self._extract_time_range(
                full_active_time_list,
                period_order,
                period_pos,
                roll_start,
                horizons[index],
            )
            realized = self._extract_time_range(
                full_active_time_list,
                period_order,
                period_pos,
                roll_start,
                jumps[index],
            )
            active_time_lists[solve_name] = active
            realized_time_lists[solve_name] = realized
        return solves, active_time_lists, realized_time_lists

    @staticmethod
    def _extract_time_range(
        full_active_time_list: dict,
        period_order: list[str],
        period_pos: dict[str, int],
        range_start: list,
        range_end: list,
    ) -> dict:
        """Slice *full_active_time_list* between *range_start* and *range_end*.

        Both endpoints are inclusive ``[period, index_within_period]``
        pairs.  The four boundary cases are handled explicitly:

        1. **Single-period range** (``range_start[0] == range_end[0]``):
           one slice ``[start[1] : end[1] + 1]``.
        2. **Start period** of a multi-period range: from ``start[1]``
           to end-of-period.
        3. **End period** of a multi-period range: from beginning to
           ``end[1] + 1``.
        4. **Middle period(s)**: full period included.

        Args:
            full_active_time_list: ``{period: [ActiveTimeEntry, ...]}``.
            period_order: ordered list of period names from
                *full_active_time_list*.
            period_pos: ``period_name -> position_in_period_order``.
            range_start: ``[period, index]`` start (inclusive).
            range_end: ``[period, index]`` end (inclusive).

        Returns:
            New dict with the sliced sub-time-list.
        """
        result: dict = {}
        start_pos = period_pos[range_start[0]]
        end_pos = period_pos[range_end[0]]
        for pos in range(start_pos, end_pos + 1):
            period = period_order[pos]
            if pos == start_pos and pos == end_pos:
                result[period] = full_active_time_list[period][
                    range_start[1] : range_end[1] + 1
                ]
            elif pos == start_pos:
                result[period] = full_active_time_list[period][range_start[1] :]
            elif pos == end_pos:
                result[period] = full_active_time_list[period][0 : range_end[1] + 1]
            else:
                result[period] = full_active_time_list[period]
        return result

    @staticmethod
    def _filter_time_list_by_periods(
        full_time_list: dict,
        period_dict: dict,
        solve_name: str,
    ) -> dict:
        """Filter *full_time_list* to periods listed in *period_dict[solve_name]*.

        Args:
            full_time_list: ``{period: [ActiveTimeEntry, ...]}``.
            period_dict: ``{solve: [(p_from, p_in), ...]}``.
            solve_name: Lookup key in *period_dict*.

        Returns:
            Sub-dict of *full_time_list* containing only periods present
            in ``period_dict[solve_name]``.
        """
        filtered: dict = dict()
        for period_tuple in period_dict.get(solve_name, []):
            period = period_tuple[1]  # period_included
            if period in full_time_list:
                filtered[period] = full_time_list[period]
        return filtered

    @staticmethod
    def _get_periods_from_parent_time_list(parent_time_list: dict) -> set[str]:
        """Return the set of periods in *parent_time_list*."""
        return set(parent_time_list.keys())

    @staticmethod
    def _filter_time_list_by_parent_scope(
        child_time_list: dict,
        parent_periods: set[str],
    ) -> dict:
        """Restrict *child_time_list* to *parent_periods*."""
        filtered: dict = dict()
        for period, timesteps in child_time_list.items():
            if period in parent_periods:
                filtered[period] = timesteps
        return filtered

    def _steps_in_roll(self, solve: str, time_list: dict, parent: str, roll_steps: dict) -> dict:
        """The steps of *time_list* (``{period: [ActiveTimeEntry, ...]}`` of *solve*) that start in the time of
        *roll_steps*, the steps that a roll of *parent* realizes, by the hours of the two timelines: the step lengths may
        differ, and a timeset may have several blocks, in any order.

        The rolls of *parent* follow each other without a gap or an overlap, so no step of *solve* is in two of them."""
        held: dict = {}
        for period, steps in roll_steps.items():
            if not steps or not time_list.get(period):
                continue
            key = (parent, solve, period)
            if key not in self._hours_of_steps:
                self._hours_of_steps[key] = connect_two_timelines(self.state, period, parent, solve, [(period, period)])
            of_parent, of_solve = self._hours_of_steps[key]
            blocks: list[list[float]] = []      # [start, end] in hours, of steps that follow each other
            for step in steps:
                start = of_parent[step.timestep]
                if not blocks or abs(start - blocks[-1][1]) > _HOURS_TOL:
                    blocks.append([start, start])
                blocks[-1][1] = start + float(step.duration)
            blocks.sort()
            starts = [start - _HOURS_TOL for start, _end in blocks]
            inside = [step for step in time_list[period] if (k := bisect.bisect_right(starts, of_solve[step.timestep]))
                      and of_solve[step.timestep] < blocks[k - 1][1] - _HOURS_TOL]
            if inside:
                held[period] = inside
        return held

    # ------------------------------------------------------------------
    # Investment-intent-in-rolling warning
    # ------------------------------------------------------------------

    def _warn_if_rolling_carries_invest(self, solve: str) -> None:
        """Warn once when a flat rolling solve is authored with invest intent.

        Investment in FlexTool is period-granular (``v_invest`` is indexed by
        ``(p, d)`` / ``(n, d)`` with no timestep axis) and a rolling-window
        solve advances PAST the beginning of each period as it jumps, so the
        synthetic per-roll sub-solves (``<base>_roll_<N>``) never anchor an
        invest period — every invest-set resolves to ``None`` and NO
        ``v_invest`` variable is built.  This is silent: the rolling solve runs
        to optimum but simply omits investment.

        The intended pattern is to run a SEPARATE investment solve BEFORE the
        rolling (operational) solve and hand its realized capacity forward;
        rolling is for operational modelling only.

        This fires at most once per PARENT rolling solve (keyed on *solve*),
        never per roll, and ONLY when the solve ITSELF authors investment
        intent — ``invest_periods`` or ``realized_invest_periods`` non-empty
        (``invest_solve_branching_method`` on a rolling solve stops the run:
        ``SolveConfig.check_invest_branching``).  A rolling solve
        that merely sits downstream of an invest solve (invest-eligible
        entities exist in the model, but the rolling solve authors none of
        these knobs) does NOT trigger it.  WARNING only — it changes no LP,
        frame, or output.
        """
        if solve in self._rolling_invest_warned:
            return
        has_invest_periods = bool(self.state.solve.invest_periods.get(solve))
        has_realized_invest = bool(
            self.state.solve.realized_invest_periods.get(solve)
        )
        if not (has_invest_periods or has_realized_invest):
            return
        self._rolling_invest_warned.add(solve)
        # Emit via a MODULE-level logger, NOT ``self.logger``: the orchestrator
        # deliberately raises ``state.logger`` to ERROR during the cascade
        # (``_orchestration._cascade._drive_cascade``) to silence per-solve chatter, so
        # a WARNING through ``self.logger`` would be filtered and never seen.
        # This advisory must survive that silencing, so it routes through
        # ``_MODULE_LOGGER`` (effective level inherited from root).
        _MODULE_LOGGER.warning(
            "Solve '%s' is a rolling_window solve authored with investment "
            "intent (invest_periods / realized_invest_periods), but investment is NOT built in a flat "
            "rolling_window solve: investment is period-granular (v_invest has "
            "no timestep axis) and a rolling solve advances past period "
            "beginnings, so no v_invest variable is created, no capacity margin "
            "is built and the investment intent is silently ignored. Run a separate investment "
            "solve BEFORE this rolling solve and hand its realized capacity "
            "forward; rolling solves are for operational modelling only.",
            solve,
        )

    # ------------------------------------------------------------------
    # Rolling-solve dispatcher
    # ------------------------------------------------------------------

    def _process_rolling_solve(
        self,
        solve: str,
        complete_solve_name: str,
        full_active_time_list: dict,
        parent_info: ParentSolveInfo,
        duration: float,
    ) -> SolveResult:
        """Expand a rolling-window solve into per-roll sub-solves.

        Recurses into ``contains_solves`` once per roll, with the time
        steps that the roll realizes.  *duration*: the hours that the
        rolls cover, -1 for all of *full_active_time_list*.
        """
        # Log-only guard: a flat rolling solve silently drops any investment
        # intent authored on the solve itself (fires once per parent solve).
        self._warn_if_rolling_carries_invest(solve)

        solves: list[str] = []
        complete_solves: dict = dict()
        active_time_lists: dict = dict()
        plan_time_lists: dict = dict()
        realized_time_lists: dict = dict()
        parent_roll_lists: dict = dict()

        jump, horizon = (float(hours) for hours in self.state.solve.rolling_times[solve][:2])

        # Create rolling solves.
        roll_solves, roll_active_time_lists, roll_realized_time_lists = (
            self.create_rolling_solves(solve, full_active_time_list, jump, horizon, duration)
        )

        # Track metadata for each roll.
        for roll_name in roll_solves:
            complete_solves[roll_name] = complete_solve_name
            parent_roll_lists[roll_name] = parent_info.roll

        active_time_lists.update(roll_active_time_lists)
        if duration != -1:
            # The rolls realize the list from its start up to where the duration ends.
            left = sum(len(steps) for rolled in roll_realized_time_lists.values() for steps in rolled.values())
            for period, steps in full_active_time_list.items():
                self.cut_off.setdefault(period, []).extend(steps[left:])
                left = max(left - len(steps), 0)

        # For rolling solves, fix_storage and realized are the same
        # (the "jump" portion).
        plan_time_lists.update(roll_realized_time_lists)
        realized_time_lists.update(roll_realized_time_lists)

        # Mark first solve of this complete solve (for state start
        # constraints).  When this rolling solve is itself nested under
        # another (parent_info.roll != None), only mark it as a
        # first-of-complete if the parent roll was already in the list.
        if parent_info.roll is not None:
            if parent_info.roll in self.state.solve.first_of_complete_solve:
                self.state.solve.first_of_complete_solve.append(roll_solves[0])
        else:
            self.state.solve.first_of_complete_solve.append(roll_solves[0])

        self.state.solve.last_of_solve.append(roll_solves[-1])

        # Process contained solves.
        if solve in self.state.solve.contains_solves:
            contain_solves = self.state.solve.contains_solves[solve]
            if len(contain_solves) > 1:
                message = "More than one solve in a rolling solve, not managed"
                logging.error(message)
                raise FlexToolConfigError(message)

            contains_solve = contain_solves[0]

            for roll_name in roll_solves:
                solves.append(roll_name)
                child = self.define_solve_recursive(
                    contains_solve,
                    ParentSolveInfo(solve=solve, roll=roll_name),
                    set(roll_realized_time_lists[roll_name]),
                    roll_realized_time_lists[roll_name],
                )

                solves += child.solves
                complete_solves.update(child.complete_solves)
                parent_roll_lists.update(child.parent_roll_lists)
                active_time_lists.update(child.active_time_lists)
                plan_time_lists.update(child.plan_time_lists)
                realized_time_lists.update(child.realized_time_lists)
        else:
            solves += roll_solves

        return SolveResult(
            solves=solves,
            complete_solves=complete_solves,
            active_time_lists=active_time_lists,
            plan_time_lists=plan_time_lists,
            realized_time_lists=realized_time_lists,
            parent_roll_lists=parent_roll_lists,
        )

    # ------------------------------------------------------------------
    # Single-solve dispatcher
    # ------------------------------------------------------------------

    def _process_single_solve(
        self,
        solve: str,
        full_active_time_list: dict,
        parent_info: ParentSolveInfo,
        complete_solve_name: str | None = None,
    ) -> SolveResult:
        """Process a single-solve (non-rolling) solve.

        When *solve* has children (``contains_solves[solve]``) recurse
        into each child with parent scope = union of fix_storage,
        realized, and realized_invest periods of *solve* (a child with
        none of them: :meth:`_scope_of`).  When the
        scope is empty (*solve* has none of those period lists for its
        active periods, e.g. a renamed single-period solve), fall back to
        *solve*'s own active periods.

        Args:
            solve: Active solve name (may be a renamed copy).
            full_active_time_list: ``{period: [ActiveTimeEntry, ...]}``.
            parent_info: ParentSolveInfo from the caller.
            complete_solve_name: Original (un-renamed) solve name.  When
                ``None`` defaults to *solve*.  See module docstring for
                why renamed solves keep their original complete-solve
                pointer.
        """
        if complete_solve_name is None:
            complete_solve_name = solve

        solves: list[str] = [solve]
        complete_solves: dict = dict()
        active_time_lists: dict = dict()
        plan_time_lists: dict = dict()
        realized_time_lists: dict = dict()
        parent_roll_lists: dict = dict()

        complete_solves[solve] = complete_solve_name
        parent_roll_lists[solve] = parent_info.roll
        active_time_lists[solve] = full_active_time_list

        # Period-shaped subsets of the full active time list.
        plan_time_lists[solve] = self._filter_time_list_by_periods(
            full_active_time_list, self.state.solve.plans_to_lower_solve_periods, solve
        )
        realized_time_lists[solve] = self._filter_time_list_by_periods(
            full_active_time_list, self.state.solve.realized_periods, solve
        )

        self.state.solve.first_of_complete_solve.append(solve)
        self.state.solve.last_of_solve.append(solve)

        # Process contained solves.
        if solve in self.state.solve.contains_solves:
            contain_solves = self.state.solve.contains_solves[solve]

            # Parent scope: union of fix_storage, realized, and
            # realized_invest periods.  Invest solves only have
            # invest/realized_invest periods (not fix_storage/realized),
            # so realized_invest is needed to provide scope for their
            # children.
            realized_invest_time_list = self._filter_time_list_by_periods(
                full_active_time_list, self.state.solve.realized_invest_periods, solve
            )
            parent_scope_periods = (
                set(plan_time_lists[solve].keys())
                | set(realized_time_lists[solve].keys())
                | set(realized_invest_time_list.keys())
            )

            # Fallback: a solve with none of the scope period lists for its
            # active periods (e.g. a renamed ``storage_fullYear_6h_p2020``)
            # has an empty scope; use its own active periods instead.
            if not parent_scope_periods:
                parent_scope_periods = set(full_active_time_list.keys())

            for contain_solve in contain_solves:
                child_parent_info = ParentSolveInfo(solve=solve, roll=solve)
                child = self.define_solve_recursive(
                    contain_solve, child_parent_info,
                    self._scope_of(contain_solve, complete_solve_name, parent_scope_periods, set(full_active_time_list)),
                )

                solves += child.solves
                complete_solves.update(child.complete_solves)
                parent_roll_lists.update(child.parent_roll_lists)
                active_time_lists.update(child.active_time_lists)
                plan_time_lists.update(child.plan_time_lists)
                realized_time_lists.update(child.realized_time_lists)

        return SolveResult(
            solves=solves,
            complete_solves=complete_solves,
            active_time_lists=active_time_lists,
            plan_time_lists=plan_time_lists,
            realized_time_lists=realized_time_lists,
            parent_roll_lists=parent_roll_lists,
        )

    def _scope_of(self, solve: str, above: str, scope: set[str], held: set[str]) -> set[str]:
        """The periods in which the single solve *above* runs the contained *solve*: *scope*, the periods that *above* realizes
        or hands down.  When *solve* has none of them, the other periods that *above* holds (*held*): it runs there without a plan,
        and note W-0565 says so.  Raises when *above* holds none of its periods."""
        own = list(self._active_time(solve))
        if not own or not scope.isdisjoint(own):
            return scope
        without_plan = [period for period in own if period in held]
        if not without_plan:
            message = (f"Solve '{above}' contains solve '{solve}', but has none of its periods ({', '.join(own)}): it has no plan "
                       f"to hand down to it. Add them to period_timeset and plans_to_lower_solve_periods of '{above}', or take "
                       f"'{solve}' out of contains_solves of '{above}' and list it in the solves of the model.")
            self.logger.error(message)
            raise FlexToolConfigError(message)
        run_warnings.note("W-0565", solve=solve, above=above, periods=", ".join(without_plan))
        return set(without_plan)

    def _rename_periods(self, solve: str, *, as_parent: bool) -> set[str]:
        """The periods of *solve* that the nested rename matches between a contained solve and its parent.

        The period lists hold ``(key, period)`` tuples: ``(period, period)`` for a 1-D list, ``(row, period)`` for
        a solve split by a 2-D period map (``row`` = the map's first column, any name).  A solve's periods are the
        periods of its ``invest_periods``, ``plans_to_lower_solve_periods`` and ``realized_periods``.  A containing solve
        (*as_parent*) stands for the periods it realizes (``realized_periods``, ``realized_invest_periods``,
        ``plans_to_lower_solve_periods``), not for its look-ahead ``invest_periods``; with none of them, all of its
        periods.  A hand-written solve and a split copy are matched alike, so a solve contained in either runs as
        ``<solve>_<period>`` when they realize one period.  A contained solve is matched by all of its periods
        (it can run any of them).
        """
        sc = self.state.solve
        # Indexed (not ``.get``) as before: the period dicts are defaultdicts, and later steps see the entries.
        all_periods = {str(t[1]) for f in ("invest_periods", "plans_to_lower_solve_periods", "realized_periods")
                       for t in getattr(sc, f)[solve]}
        if as_parent:
            realized = {str(t[1]) for f in ("realized_periods", "realized_invest_periods", "plans_to_lower_solve_periods")
                        for t in getattr(sc, f).get(solve, [])}
            if realized:
                return realized
        return all_periods

    def _check_runs_once(self, name: str, solve: str, parent: str) -> None:
        """Stop the run when the single solve *solve*, contained in *parent*, would run a second time as *name*.

        Every run of one name writes the same time lists and results, so the last run would replace the others: a solve
        in several rolls of one rolling solve, in two solves that have the same period or that each realize several of
        its periods, or below a solve renamed for one period, which keeps the periods of its base solve.
        """
        if name not in self._single_runs:
            self._single_runs[name] = parent
            return
        first = self._single_runs[name]
        if first == parent:
            rolling = self._renamed_from.get(parent, parent)
            message = (
                f"Solve '{solve}' is contained in the rolling solve '{rolling}' and is no rolling solve itself: it would "
                f"run in more than one roll of '{rolling}', each time over whole periods, and each run would replace "
                f"the results of the one before. Give '{solve}' solve_mode rolling_window (its rolls then follow the "
                f"rolls of '{rolling}'), or give '{rolling}' solve_mode single_solve."
            )
        elif name != solve:
            message = (
                f"Solve '{solve}' is contained in '{first}' and in '{parent}', and both have period "
                f"{name.removeprefix(f'{solve}_')}. '{solve}' is no rolling solve, so it would run in each of them as "
                f"'{name}', and the second run would replace the results of the first. Let each containing solve realize a "
                f"period of its own, or contain a different solve in each."
            )
        else:
            message = self._kept_name_message(name, first, parent)
        self.logger.error(message)
        raise FlexToolConfigError(message)

    def check_shared_time(self, *, carries: bool = True, fixed_ends: bool = False) -> None:
        """After the last tree: stop the run when several solves hand down the same time to a rolling solve, and its results
        would not continue from each other.  *carries*: whether the model has anything that goes over from one period to the next
        (``_run_model._sequence_checks.carried_over_periods``); without it the solves may run in any order.  *fixed_ends*:
        whether a storage has a fixed level at the start or the end of the model; it is right when the first solve whose results stay
        has the first period.

        The rolls of a later run take the place of those of an earlier one (W-0500 or W-0506 says so).  That is right where
        each solve has the whole of the shared period, so that it is planned and dispatched again from its start, and where
        the runs follow the time: what comes after the shared period is dispatched again too, and what comes before it was
        there at its first run.  So storage solves may overlap by some periods.
        """
        for solve, above in self._handed_down.items():
            runs: dict[str, list[str]] = {}         # {period: the containing solves that have it, in run order}
            for name, periods in above.items():
                for period in periods:
                    runs.setdefault(period, []).append(name)
            order = [period for period in self.steps_to_run[solve] if period in runs]
            at = {name: k for k, name in enumerate(above)}
            stays = [at[runs[period][-1]] for period in order]      # the containing solve whose run of the period counts
            for k, period in enumerate(order):
                pairs = [(one, other) for one, other in itertools.combinations(runs[period], 2)
                         if not above[one][period].steps.isdisjoint(above[other][period].steps)]
                for pair in pairs:
                    if part := [name for name in pair if not self._has_whole(name, period, above[name][period])]:
                        self._stop_shared_time(solve, pair, period, (
                            f"{' and '.join(map(repr, part))} {'has' if len(part) == 1 else 'have'} only a part of the period: "
                            f"the second run would replace the results of the first without continuing from them. Give both "
                            f"the whole period, leave the period out of one of them, or contain a different solve in each. "
                            f"Two containing solves can each have a part of a period when both have solve_mode "
                            f"rolling_window and their timesets do not overlap."))
                if not pairs:
                    continue
                first, last = at[runs[period][0]], at[runs[period][-1]]
                breaks = [(before, period) for before in order[:k] if first < at[runs[before][0]] <= last]
                breaks += [(period, after) for after in order[k + 1:] if first <= at[runs[after][-1]] < last]
                if breaks and not carries and fixed_ends and stays[0] > min(stays):
                    self._stop_shared_time(solve, (runs[period][0], runs[period][-1]), period, (
                        f"they do not follow the time: period {order[0]} does not run first, so the level that a storage has at the "
                        f"start or the end of the model (storage_start_end_method) would be that of another period. Put the containing "
                        f"solves in the order of their periods."))
                if breaks and carries:
                    earlier, later = breaks[0]
                    self._stop_shared_time(solve, (runs[period][0], runs[period][-1]), period, (
                        f"they do not follow the time: period {later} would not continue from the last results of period "
                        f"{earlier}. Put the containing solves in the order of their periods, and let a solve that "
                        f"has a period again also have the later periods of the solves before it; or leave the period out of "
                        f"one of them."))
        self._hours_of_steps.clear()

    def _stop_shared_time(self, solve: str, above: tuple[str, str], period: str, why: str) -> None:
        message = (f"Solve '{solve}' is contained in '{above[0]}' and in '{above[1]}', and both hand down the same time of "
                   f"period {period} to it, but {why}")
        self.logger.error(message)
        raise FlexToolConfigError(message)

    def _has_whole(self, above: str, period: str, handed: _HandedDown) -> bool:
        """Whether the solve *above* has all the time that the solve below it has in *period*."""
        if handed.rolls:
            return len(handed.steps) == len(handed.whole)
        parent, solve = handed.names
        held = self._steps_in_roll(solve, {period: handed.whole}, parent, {period: self.steps_to_run[above][period]})
        return len(held.get(period, ())) == len(handed.whole)

    def _kept_name_message(self, name: str, first_parent: str, parent: str) -> str:
        """The error of a contained single solve that shares several periods with each of two solves."""
        def of(solve: str) -> str:
            # A copy renamed for one period keeps all periods of its base solve: it stands for them.
            role = "standing for" if solve in self._renamed_from else "realizing"
            return f"'{solve}' ({role} {', '.join(sorted(self._rename_periods(solve, as_parent=True)))})"

        message = (
            f"Solve '{name}' is contained in {of(first_parent)} and in {of(parent)}. '{name}' shares more than one of these "
            f"periods with each of them, so it keeps its name in both and the runs would replace each other's results."
        )
        copies = [(p, self._renamed_from[p]) for p in (first_parent, parent) if p in self._renamed_from]
        if not copies:
            return message + (
                f" Let each containing solve realize one period that '{name}' has (it then runs as '{name}_<period>'), or "
                f"contain a different solve in each."
            )
        return " ".join([
            message,
            *(f"'{copy}' is the copy of '{base}' for one period, but it keeps all periods of '{base}'."
              for copy, base in copies),
            f"A single solve contained in such a copy is not renamed per period: make '{name}' a rolling_window solve (its "
            f"rolls get their own names), or contain it directly in the solves that realize one period each."])

    # ------------------------------------------------------------------
    # Recursive entry
    # ------------------------------------------------------------------

    def define_solve_recursive(
        self,
        solve: str,
        parent_info: ParentSolveInfo,
        parent_scope_periods: set[str] | None = None,
        roll_steps: dict | None = None,
    ) -> SolveResult:
        """Walk the solve tree rooted at *solve*.

        For each invocation:

        1. Append *solve* to ``state.solve.real_solves`` (deduplicated).
        2. If *solve* has a parent and exactly one period overlaps,
           rename it to ``solve + "_" + period`` via
           :meth:`SolveConfig.derive_solve` and re-shape
           ``timesets_used_by_solves`` to keep only entries for that
           period.
        3. Compute the full active-time list via :func:`get_active_time`.
        4. If *parent_scope_periods* is non-empty, restrict the active-
           time list to those periods.
        5. Below a roll, restrict the active-time list of a rolling solve
           to the time of *roll_steps*; a solve without a step there does
           not run in this roll.
        6. Dispatch to :meth:`_process_rolling_solve` or
           :meth:`_process_single_solve`.

        A market design (``solve_mode`` ``market_design``) is expanded by its stage clock instead
        (``_run_model._market_clock.expand_market_design``).

        Args:
            solve: Solve name to process.
            parent_info: ParentSolveInfo (top-level call uses
                ``ParentSolveInfo(None, None)``).
            parent_scope_periods: Periods the parent committed to.
                ``None`` for top-level solves.
            roll_steps: The time steps ``{period: [ActiveTimeEntry, ...]}``
                that the roll above realizes; ``None`` when the parent
                does not roll.
        """
        if self.state.solve.solve_modes.get(solve) == MARKET_DESIGN:
            # Lazy import: the stage clock lives in the _run_model package, which imports this module.
            from flextool.engine.solve._run_model._market_clock import expand_market_design

            return expand_market_design(self, solve, parent_info)
        new_name = solve
        if new_name not in self.state.solve.real_solves:
            self.state.solve.real_solves.append(new_name)

        # Single-matching-period rename path.  When the child's period
        # set intersects the parent's by exactly one period, rename
        # ``solve`` → ``solve + "_" + period`` and carbon-copy the
        # parent dicts.  Multiple-period overlap keeps the original
        # name (single-solve-with-multi-period parent case).
        if parent_info.solve:
            current_solve_periods = self._rename_periods(solve, as_parent=False)
            parent_period = self._rename_periods(parent_info.solve, as_parent=True)
            matching_periods = list(current_solve_periods & parent_period)
            if len(matching_periods) == 1:
                current_solve_period = matching_periods[0]
                new_name = solve + "_" + str(current_solve_period)
                # The renamed solve is the solve itself for that one period: every per-solve field of
                # ``solve`` (derive_solve), with the timesets of the period (added to the ones of an earlier
                # rename of the same name).
                timesets = list(self.state.solve.timesets_used_by_solves.get(new_name, []))
                for pt in self.state.solve.timesets_used_by_solves.get(solve, []):
                    if pt[0] == current_solve_period and pt not in timesets:
                        timesets.append(pt)
                overrides: dict = {"timesets_used_by_solves": timesets}
                if new_name in self.state.solve.roll_counter:
                    # Under a rolling parent the solve comes back for each roll of the parent: its rolls count on, so
                    # that no two of them have one name.
                    overrides["roll_counter"] = self.state.solve.roll_counter[new_name]
                self.state.solve.derive_solve(solve, new_name, overrides=overrides)
                self._renamed_from[new_name] = solve
            # When multiple periods match (single-solve parent with
            # multiple periods), keep the original solve name and all
            # its timesets — the active time will be filtered by
            # parent scope later.

        # Full active time list for this solve (every timestep it
        # could potentially use).
        full_active_time_list_own = self._active_time(new_name)

        # Restrict to parent scope when applicable.
        if not parent_scope_periods:
            full_active_time_list = full_active_time_list_own
        else:
            full_active_time_list = self._filter_time_list_by_parent_scope(
                full_active_time_list_own, parent_scope_periods
            )

        if solve not in self.steps_to_run:
            # All its periods, also one that no solve above hands down: the results lack it then.
            self.steps_to_run[solve] = full_active_time_list_own if new_name == solve else self._active_time(solve)

        solve_mode = self.state.solve.solve_modes.get(new_name, "single_solve")
        above = self._renamed_from.get(parent_info.solve, parent_info.solve)
        if roll_steps is not None:
            in_roll = self._steps_in_roll(new_name, full_active_time_list, parent_info.solve, roll_steps)
            pair = (solve, above)
            self._found_in_rolls[pair] = self._found_in_rolls.get(pair, False) or bool(in_roll)
            if not in_roll:
                return SolveResult()
            if solve_mode == "rolling_window":
                full_active_time_list = in_roll

        # The complete solve is the *original* name, so renamed solves (e.g. ``storage_fullYear_6h_p2020``) keep mapping
        # back to the complete-solve name in ``state.solve.real_solves`` / ``solve_period_history``.
        if solve_mode == "rolling_window":
            # A solve inside a rolling solve covers what the roll realizes; its own rolling_duration is not read.
            duration = -1.0 if roll_steps is not None else float(self.state.solve.rolling_times[new_name][2])
            if above:
                handed = self._handed_down.setdefault(solve, {}).setdefault(above, {})
                for period, steps in full_active_time_list.items():
                    handed.setdefault(period, _HandedDown(
                        set(), (parent_info.solve, new_name), full_active_time_list_own[period], roll_steps is not None,
                    )).steps.update(step.index for step in steps)
            result = self._process_rolling_solve(new_name, solve, full_active_time_list, parent_info, duration)
        else:
            if parent_info.solve:
                self._check_runs_once(new_name, solve, parent_info.solve)
            result = self._process_single_solve(new_name, full_active_time_list, parent_info, complete_solve_name=solve)
        if not parent_info.solve:
            self._check_found_in_rolls()
        return result

    def _active_time(self, solve: str) -> dict:
        """``{period: [ActiveTimeEntry, ...]}``: every time step of *solve*."""
        timeline = self.state.timeline
        return get_active_time(solve, self.state.solve.timesets_used_by_solves, timeline.timeset_durations,
                               timeline.timelines, timeline.timesets__timeline)

    def _check_found_in_rolls(self) -> None:
        """The end of a tree: stop the run when a rolling solve of it contains a solve that has no time step in any of its
        rolls, so that it would never run."""
        self._hours_of_steps.clear()
        found, self._found_in_rolls = self._found_in_rolls, {}
        for (solve, parent), any_step in found.items():
            if not any_step:
                message = (f"Solve '{solve}' is contained in '{parent}', but has none of the time steps that '{parent}' "
                           "realizes: check the periods (period_timeset) and the timesets of both.")
                self.logger.error(message)
                raise FlexToolConfigError(message)
