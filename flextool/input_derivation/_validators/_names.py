"""Names of entities and solves the model cannot carry (:mod:`flextool.safe_names`): an entity name is an index of the
model's variables and constraints, read back from the solver's names; a solve name is also part of the names of the
files of its sub-solves and must not look like a roll of a rolling solve.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.safe_names import describe_name, lp_name_problem, solve_name_problem


def validate_names(db) -> None:
    """:class:`FlexToolConfigError` listing every one-dimensional entity of the scenario (``db``, the database
    mapping as stored, not the storage view) whose name :func:`lp_name_problem` refuses, and every solve whose name
    :func:`solve_name_problem` refuses, with the reason."""
    errors: list[str] = []
    for ent in db.find_entities():
        byname = tuple(ent["entity_byname"])
        if len(byname) != 1:
            continue
        cls, name = ent["entity_class_name"], byname[0]
        reason = solve_name_problem(name) if cls == "solve" else lp_name_problem(name)
        if reason is not None:
            errors.append(f"{cls} {describe_name(name)} {reason}")
    if errors:
        raise FlexToolConfigError(
            "Names the model cannot use: " + "; ".join(sorted(errors)) + ".  Rename these entities in the input "
            "database.")
