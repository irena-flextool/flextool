"""Names of entities, solves, periods and time steps the model cannot carry (:mod:`flextool.safe_names`): an entity,
period or time step name is an index of the model's variables and constraints, read back from the solver's names; a
solve name is also part of the names of the files of its sub-solves and must not look like a roll of a rolling
solve, and so is a period name (a nested solve that runs one period of its parent is named ``<solve>_<period>``).
A unit and a connection share the model's process index, so they cannot share a name either; nor can one of them and a
node, whose capacities (existing, invested, retired) the model keeps under the name alone.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from collections.abc import Iterable

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.safe_names import describe_name, lp_name_problem, period_name_problem, solve_name_problem

#: The classes whose entities are the model's processes (one index ``p``): a name may be used by only one of them.
_PROCESS_CLASSES = frozenset(("unit", "connection"))


def validate_names(db, periods: Iterable[str] = (), timesteps: Iterable[str] = ()) -> None:
    """:class:`FlexToolConfigError` listing every one-dimensional entity of the scenario (``db``, the database
    mapping as stored, not the storage view) whose name :func:`lp_name_problem` refuses, every solve whose name
    :func:`solve_name_problem` refuses, every period of ``periods`` :func:`period_name_problem` refuses and every
    time step of ``timesteps`` :func:`lp_name_problem` refuses, with the reason, and every name that is both a
    ``unit`` and a ``connection`` (the two are processes of the model, keyed by name: the connection's data would
    overwrite the unit's) or one of these and a ``node`` (the tables of the entities' capacities would have two rows for
    the name, which multiply in the joins on it, without end where one of the two can invest and the other retire).
    Only entities active in the scenario are in ``db``, so an inactive one does not count.  A storage may have the name
    of a node, unit or connection: the model keys it by its node or by its internal parts."""
    errors: list[str] = []
    processes: dict[str, set[str]] = {}
    nodes: set[str] = set()
    for ent in db.find_entities():
        byname = tuple(ent["entity_byname"])
        if len(byname) != 1:
            continue
        cls, name = ent["entity_class_name"], byname[0]
        reason = solve_name_problem(name) if cls == "solve" else lp_name_problem(name)
        if reason is not None:
            errors.append(f"{cls} {describe_name(name)} {reason}")
        if cls in _PROCESS_CLASSES:
            processes.setdefault(name, set()).add(cls)
        elif cls == "node":
            nodes.add(name)
    shared = False
    for name, classes in processes.items():
        shared |= len(classes) > 1 or name in nodes
        if len(classes) > 1:
            errors.append(f"unit and connection {describe_name(name)} have the same name (units and connections "
                          "are both processes of the model, so their names must differ)")
        if name in nodes:
            label = describe_name(name)
            errors.extend(f"{cls} {label} and node {label} have the same name and are both active in the scenario (the model "
                          "keeps the capacities of both under that name, so their names must differ)" for cls in classes)
    for what, names, problem in (("period", periods, period_name_problem), ("time step", timesteps, lp_name_problem)):
        for name in set(names):
            reason = problem(name)
            if reason is not None:
                errors.append(f"{what} {describe_name(name)} {reason}")
    if errors:
        which = " (where two entities share a name, one of the two)" if shared else ""
        raise FlexToolConfigError(
            "Names the model cannot use: " + "; ".join(sorted(errors)) + f".  Rename them in the input database{which}.")
