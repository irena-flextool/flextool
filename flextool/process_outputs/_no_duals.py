"""The solves that have no duals: their prices, marginal values and reduced costs are empty in every result, never 0.

A solve with integer variables has those of a second solve by HiGHS, with the integers fixed (``engine.solve._orchestration._fixed_integers``).  It has none where that
second solve failed, where a commercial solver solved it, and with ``--save-memory``; nor has a solve whose solver returned none that are valid
(``engine.output._horizon_dump._duals_valid``).  A solve that leaves all its integers out (``reduce_unit_detail_method`` *integers*, and
``reduce_network_detail_method`` *whole_units* where it decides capacity in whole units) is an LP and has them.

* ``write_all_variables`` hands the writers of the duals a :class:`WithoutDuals` block for such a solve and marks the solve (:func:`dual_block`).
* ``read_variables`` empties the rows of the marked solves (:func:`solves_without_duals`): a table over several solves has 0 where a solve
  lacks a column (a limit it does not have), which is right only for a solve that has duals.
* :func:`log_solves_without_duals` says so in the log of the run, a line per solve.
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from flextool.process_outputs.solve_order import complete_solve_name

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.process_outputs._solve_tables import Cells
    from flextool.process_outputs.roll_store import RollBlock, StoredRolls
    from flextool.result_table import ResultTable

logger = logging.getLogger(__name__)

#: The report that marks a solve without duals; its column ``why``: the reason, for the log.
MARKER = "no_duals"


class WithoutDuals:
    """*block* for the dual tables of a solve that has no duals: each table has its rows and columns, and empty cells."""

    def __init__(self, block: RollBlock) -> None:
        self._block = block

    def variable(self, name: str, table: ResultTable) -> None:
        self._block.variable(name, table.emptied(pl.repeat(True, table.rows.height, eager=True)))

    def variable_cells(self, name: str, row_names: tuple, column_names: tuple, cells: Cells) -> None:
        self._block.variable_cells(name, row_names, column_names, replace(cells, values=np.full_like(cells.values, np.nan)))


def dual_block(sol: Solution, block: RollBlock) -> RollBlock | WithoutDuals:
    """What the writers of the duals of *sol* write to: *block*, or for a solve without duals, which is marked in *block*, one that keeps their
    cells empty."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not load.
    from flextool.engine.output._horizon_dump import _duals_valid

    if _duals_valid(sol):
        return block
    block.report(MARKER, pl.DataFrame({"why": [_why(sol)]}))
    return WithoutDuals(block)


def _why(sol: Solution) -> str:
    """Why the solve of *sol* has no duals."""
    if not any(getattr(variable, "integer", False) for variable in sol._vars.values()):
        return "none from the solver"
    solver = str(getattr(sol, "shim_solver", None) or "")
    if not solver:
        return "integer variables, and the solve with the integers fixed failed"
    return "integer variables with --save-memory" if solver.lower() == "highs" else f"integer variables with {solver}; HiGHS gives prices"


def solves_without_duals(rolls: StoredRolls) -> list[str]:
    """The solves (rolls) of *rolls* that have no duals."""
    return rolls.solves_with(MARKER)


def log_solves_without_duals(rolls: StoredRolls) -> None:
    """One line in the log for each solve of the run without duals, its rolls together."""
    marked = {solve: report["why"][0] for solve, report in zip(solves_without_duals(rolls), rolls.reports(MARKER), strict=True)}
    all_rolls, without = (Counter(map(complete_solve_name, solves)) for solves in (rolls.solves, marked))
    reasons: dict[str, list[str]] = {}
    for solve, why in marked.items():
        reasons.setdefault(complete_solve_name(solve), []).append(why)
    for solve, count in without.items():
        part = f" in {count} of its {all_rolls[solve]} rolls" if count < all_rolls[solve] else ""
        logger.info("Solve '%s' has no prices%s (%s): empty in the results.", solve, part, "; ".join(dict.fromkeys(reasons[solve])))
