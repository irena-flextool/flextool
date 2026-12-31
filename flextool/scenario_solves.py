"""The solves that a scenario of an input database runs, and which of them are investment solves.

The solve list is ``model.solves`` ("Sequence of solves in the model. Array."), the ordered list of the solves that the
model runs, in the scenario.  Only ``solve`` entities that are active in the scenario count, so a dangling name in
``model.solves`` gives no row.  As in ``SolveConfig.load``, when no ``model.solves`` is set and exactly one ``solve``
exists, that solve is the model's.

A solve is an investment solve when its ``invest_periods`` ("Array of periods where investments are allowed.") is there
and not empty.

Who has the scenario's input asks :func:`solves_of`, who has the database only :func:`read_scenario_solves`; the
FlexTool window asks :func:`flextool.gui.input_facts.scenario_solves`, which keeps the answer.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from flextool.input_data import ArrayValue, InputData, MapValue, UnreadValue, load_input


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
    existing = [name for (name,) in data.entities("solve")]
    of_model = dict(_lists(data, "model", "solves"))
    listed = [name for names in of_model.values() for name in names] if of_model or len(existing) != 1 else existing
    investing = {solve for solve, periods in _lists(data, "solve", "invest_periods") if periods}
    return [SolveInfo(name, name in investing) for name in dict.fromkeys(listed) if name in set(existing)]


def _lists(data: InputData, entity_class: str, parameter: str) -> Iterator[tuple[str, list[Any]]]:
    """``(entity, the entries)`` of each value of a parameter that holds a list; a single text is a list of one."""
    for stored in data.values(entity_class, parameter):
        value = stored.value
        if value is not None and not isinstance(value, UnreadValue):
            yield stored.entity[0], list(value.values) if isinstance(value, ArrayValue | MapValue) else [value]
