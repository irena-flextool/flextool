"""The solves that a scenario of an input database runs, and which of them are investment solves.

The solve list is ``model.solves`` ("Sequence of solves in the model. Array."), the ordered list of the solves that the
model runs, in the scenario.  Only ``solve`` entities that are active in the scenario count, so a dangling name in
``model.solves`` gives no row.  The values are read as ``SolveConfig.load`` reads them (an empty array is no value), and
as there, when no ``model.solves`` is set and exactly one ``solve`` exists, that solve is the model's.

A solve is an investment solve when its ``invest_periods`` ("Array of periods where investments are allowed.") is there
and not empty.

Who has the scenario's input asks :func:`solves_of`, who has the database only :func:`read_scenario_solves`; the
FlexTool window asks :func:`flextool.gui.input_facts.scenario_solves`, which keeps the answer.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from flextool.input_data import InputData, load_input


#: What :func:`solves_of` reads.
SOLVE_PARAMETERS = (("model", "solves"), ("solve", "invest_periods"))


@dataclass(frozen=True)
class SolveInfo:
    """One solve referenced by a scenario.

    Attributes:
        name: The solve entity name.
        has_invest_periods: ``True`` when the solve's ``invest_periods`` Array
            is present and non-empty (an investment solve); ``False`` for a
            dispatch-style solve with an empty or absent ``invest_periods``.
    """

    name: str
    has_invest_periods: bool


def read_scenario_solves(
    source: str | os.PathLike[str], scenario_name: str, *, lock_timeout: float | None = None
) -> list[SolveInfo]:
    """The solves that *scenario_name* runs, in the order of its ``model.solves``.

    *source* is the path or the URL of a FlexTool input database; *lock_timeout* as in
    :func:`flextool.input_data.load_input`, whose ``FlexToolConfigError`` this raises for an unknown scenario, a database
    at another data version and one whose shipped defaults were changed."""
    return solves_of(load_input(source, scenario_name, parameters=SOLVE_PARAMETERS, classes=["model", "solve"],
                                lock_timeout=lock_timeout))


def solves_of(data: InputData) -> list[SolveInfo]:
    """The solves that the scenario of *data* runs, in the order of its ``model.solves``."""
    from flextool.engine.input._input_steps import plain_values  # (the engine: not at the start of the FlexTool window)

    existing = [name for (name,) in data.entities("solve")]
    of_model = plain_values(data, "model", "solves", text_as_list=True)
    listed = [name for names in of_model.values() for name in names] if of_model or len(existing) != 1 else existing
    investing = plain_values(data, "solve", "invest_periods")
    return [SolveInfo(name, name in investing) for name in dict.fromkeys(listed) if name in set(existing)]
