"""N-1 security solved with only the rows that matter (``solve.n_1_solve_method``): the :class:`._repeated_solves.Problem` whose left-out rows are those
of the outages of lines and links, and the blocks and rows of those that reserve replaces.

It starts with the rows of a first guess or none, and :mod:`flextool.engine.model._n_1_check` finds the rows that a solution breaks, in all outages, each time anew."""
from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._common import _has_rows
from flextool.engine.model._n_1_check import CheckResult, Chosen, N1Check
from flextool.engine.model._n_1_injection import has_outages
from flextool.engine.model._n_1_security import has_feature, has_pairs
from flextool.engine.model._n_1_switched import has_feature as decides_lines
from flextool.engine.model._whole_units import FAMILIES, deciding
from flextool.engine.output._n_1_report import largest_overload, largest_uncovered
from flextool.engine.solve._orchestration._repeated_solves import Broken, Ending
from flextool.run_record import write_log_only

if TYPE_CHECKING:
    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.engine.solve._orchestration._lp_solver import SolveOutcome

#: *automatic* solves in rounds when all rows would be more than this.
AUTOMATIC_ROWS = 100_000
#: The same for a problem with integers: every row makes each step of its search longer.
AUTOMATIC_ROWS_INTEGERS = 10_000
#: At most this many rows are written from the first guess.
FIRST_GUESS_ROWS = 100_000
#: From this solve on every violated row is added, not only the worst outage of each line, direction and step, and where an outage that reserve replaces is broken all such
#: outages of its network get their blocks and rows in the step.
ADD_EVERY_FROM = 10
#: From this solve on the block of an outage that reserve replaces gets the rows of all its lines when it is broken again: such are few then, and each line would take a solve.
IN_FULL_FROM = 3


class N1Rounds:
    """The rows of one sub-solve with N-1 security."""

    def __init__(self, data: "FlexData", check: N1Check, label: str, guess: "pl.DataFrame | None") -> None:
        self._data, self._check = data, check
        self.title = f"N-1 security of solve {label}"
        #: A line that is built in part is no network, so its flows say little of those after an outage.
        lines = not data.relax_whole_units and (decides_lines(data) or _has_rows(data.dc_line_switched) and has_outages(data))
        self.keep_integers = ("v_line_in_service", *(whole for whole, _row in FAMILIES.values())) if lines else ()
        self._written = Chosen() if guess is None else check.first_guess(guess, FIRST_GUESS_ROWS)
        self._checked = 0
        #: The rows that the solution of the last check was solved with.
        self._solved_with = self._written
        self._last: "CheckResult | None" = None
        #: ``(p, o, steps)``: the pairs whose row was at its limit in the last solution, the first guess of a later solve.
        self.at_limit: "pl.DataFrame | None" = None
        write_log_only(f"{self.title}: {check.lines} lines x {check.outages} outages x "
                       f"{check.steps} steps, {check.size} rows (two directions, without the rows that cannot matter); solved with "
                       "the rows that matter, again until no outage is left out (n_1_solve_method)")

    def data(self) -> "FlexData":
        # Not dataclasses.replace: it loses the attributes for the outputs that are no fields.
        data = copy.copy(self._data)
        for name, chosen in self._check.fields(self._written).items():
            setattr(data, name, chosen)
        return data

    def size(self) -> str:
        return f"{self._check.count(self._written)} rows"

    def add_broken(self, outcome: "SolveOutcome") -> Broken:
        self._checked += 1
        self._solved_with = self._written
        every, in_full = (self._checked >= first and not outcome.partial for first in (ADD_EVERY_FROM, IN_FULL_FROM))
        found = self._last = self._check.of(outcome.data, outcome.solution, self._written, every=every, in_full=in_full)
        self._written = self._written | found.to_add
        return Broken(found.violated, f"{found.violated} rows left out are violated, by up to {found.worst:.4g} MW {found.where} after {found.outage}"
                      if found.violated else "no row left out is violated")

    def holds(self, outcome: "SolveOutcome") -> bool:
        return not self._check.of(outcome.data, outcome.solution, self._solved_with).violated

    def end(self, outcome: "SolveOutcome", ending: Ending) -> None:
        """Keep the pairs at their limit, and say whether the solve is N-1 secure: by the rule of the report, for all steps of the solve."""
        self.at_limit, unchecked = self._last.at_limit, self._last.unchecked
        overload, uncovered = largest_overload(outcome.data, outcome.solution), largest_uncovered(outcome.data, outcome.solution)
        parts = [*ending.cheap, f"{self._check.count(self._written)} of {self._check.size} rows", *([ending.above] if ending.above else [])]
        why = [] if overload is None else ["up to {:.4g} MW above the rating on {} after {}".format(*overload)]
        if uncovered is not None:
            why.append("up to {:.4g} MW not covered by reserve after {}".format(*uncovered))
        found = "not N-1 secure" if why else "not known to be N-1 secure" if unchecked else "N-1 secure"
        if unchecked:
            why.append(f"not checked: {', '.join(unchecked)}")
        print(f"{self.title}: {found} after {ending.solves} solve{'' if ending.solves == 1 else 's'} ({', '.join(parts)})"
              + (f": {'; '.join(why)}" if why else ""), flush=True)

    def not_done(self, solves: int, stopped: str = "") -> Exception:
        found = self._last
        largest = f"The largest violation is {found.worst:.4g} MW {found.where} after the outage of {found.outage}" if found.violated else "The last solve had no solution"
        if stopped:
            return FlexToolConfigError(
                f"{self.title}: no secure solution after {solves} solves with the violated outages.  A limit stopped the solve with integers: {stopped}  With the integers that it "
                f"found the rest was solved again and is not secure either.  {largest}.  Raise the limit.")
        return FlexToolConfigError(
            f"{self.title}: still not secure after {solves} solves with the violated outages. "
            f"{largest}.  Set "
            "n_1_solve_method of the solve to all_constraints: one solve with every outage (it needs more time and memory).")


def n_1_rounds(data: "FlexData", method: str, label: str, guess: "pl.DataFrame | None") -> "N1Rounds | None":
    """The rounds of the sub-solve *label* with *data*, or None for one solve with all rows: without outages, with
    ``n_1_solve_method`` *all_constraints*, and with *automatic* up to :data:`AUTOMATIC_ROWS` rows (:data:`AUTOMATIC_ROWS_INTEGERS` with integers).  *guess* ``(p, o, steps)``: the
    pairs at their limit in an earlier solve, whose rows the first solve gets; which they are has no effect on the result.

    Always all rows where a solve that leaves out whole units can build a line in part: such a line has no power flow after an outage, so nothing could
    say that a row that was left out holds."""
    if method == "all_constraints" or not (has_pairs(data) or has_outages(data)):
        return None
    if data.relax_whole_units and decides_lines(data):
        write_log_only(f"N-1 security of solve {label}: one solve with every outage, because a solve without whole units can build a line in part, which has no "
                       "flows after an outage to check")
        return None
    check = N1Check(data)
    if check.size == 0 or (method == "automatic" and check.size <= (AUTOMATIC_ROWS_INTEGERS if _has_integers(data) else AUTOMATIC_ROWS)):
        return None
    return N1Rounds(data, check, label, guess)


def _has_integers(data: "FlexData") -> bool:
    """Whether the solve has start-ups, capacity or connections with integers.  Those that only the reserve of a failure has come with start-ups."""
    operation = not data.relax_integrality and (_has_rows(data.process_online_integer) or _has_rows(data.process_exact))
    return operation or not data.relax_whole_units and bool(deciding(data))


def refuse_with_benders(data: Any, method: str, solve_name: str) -> None:
    """Raise for *violated_constraints* in a Benders solve with N-1 security: its master and regions have all rows."""
    if method == "violated_constraints" and has_feature(data):
        raise FlexToolConfigError(
            f"solve '{solve_name}': n_1_solve_method violated_constraints cannot be used with decomposition benders.  Use automatic or "
            "all_constraints (with benders both solve with every outage), or solve without benders.")
