"""Names of entities, solves, periods and time steps the model cannot carry (:mod:`flextool.safe_names`): an entity,
period or time step name is an index of the model's variables and constraints, read back from the solver's names; a
solve name is also part of the names of the files of its sub-solves and must not look like a roll of a rolling
solve, and so is a period name (a nested solve that runs one period of its parent is named ``<solve>_<period>``).

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from collections.abc import Iterable

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.safe_names import describe_name, lp_name_problem, period_name_problem, solve_name_problem


def validate_names(db, periods: Iterable[str] = (), timesteps: Iterable[str] = ()) -> None:
    """:class:`FlexToolConfigError` listing every one-dimensional entity of the scenario (``db``, the database
    mapping as stored, not the storage view) whose name :func:`lp_name_problem` refuses, every solve whose name
    :func:`solve_name_problem` refuses, every period of ``periods`` :func:`period_name_problem` refuses and every
    time step of ``timesteps`` :func:`lp_name_problem` refuses, with the reason."""
    errors: list[str] = []
    for ent in db.find_entities():
        byname = tuple(ent["entity_byname"])
        if len(byname) != 1:
            continue
        cls, name = ent["entity_class_name"], byname[0]
        reason = solve_name_problem(name) if cls == "solve" else lp_name_problem(name)
        if reason is not None:
            errors.append(f"{cls} {describe_name(name)} {reason}")
    for what, names, problem in (("period", periods, period_name_problem), ("time step", timesteps, lp_name_problem)):
        for name in set(names):
            reason = problem(name)
            if reason is not None:
                errors.append(f"{what} {describe_name(name)} {reason}")
    if errors:
        raise FlexToolConfigError(
            "Names the model cannot use: " + "; ".join(sorted(errors)) + ".  Rename them in the input database.")
