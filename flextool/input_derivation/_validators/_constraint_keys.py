"""Map keys of the user-constraint coefficients (``constraint_*_coeff``, keyed by constraint name) that name no
``constraint``.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import difflib
import functools
from typing import TYPE_CHECKING

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_derivation._validators._common import value_label

if TYPE_CHECKING:
    from flextool.input_data import InputData


@functools.cache
def constraint_keyed_parameters() -> tuple[tuple[str, str], ...]:
    """``(class, parameter)`` of the shipped schema's coefficients keyed by constraint name: the map parameters
    named ``constraint_*_coeff`` (unit, connection, storage and the flows' ``constraint_flow_coeff``)."""
    from flextool.update_flextool.shipped_schema import shipped_schema

    schema = shipped_schema()
    return tuple(sorted(key for key in schema.parameters
                        if key[1].startswith("constraint_") and key[1].endswith("_coeff")
                        and any(kind == "map" for kind, _rank in schema.value_types.get(key, ()))))


def validate_constraint_keys(data: InputData) -> None:
    """:class:`FlexToolConfigError` listing every key of an explicit ``constraint_*_coeff`` value of the scenario
    (``data``: the names as the user gave them) that is no constraint: the engine joins the coefficients with the
    constraints and drops the rest, so a mistyped key left the constraint without that term (or, its only term,
    without any).

    The constraints are the ``constraint`` entities of the whole database: a key naming a constraint that the
    scenario leaves out is ignored by design (``user_constraints.md``).  Each error names the entity, the parameter,
    the alternative, the keys and the closest constraint name."""
    constraints = {name for (name,) in data.whole.entities["constraint"]}
    unknown: dict[int, list[str]] = {}  # the keys that are no constraint, by key list
    errors: list[str] = []
    for cls, par in constraint_keyed_parameters():
        table = data.values(cls, par)
        for row in range(table.height):
            keys = table.keys_of(row)
            if keys is None or keys.form != "map":
                continue
            if id(keys) not in unknown:
                unknown[id(keys)] = [key for key in map(str, keys.keys_of(keys.root)) if key not in constraints]
            bad = unknown[id(keys)]
            if not bad:
                continue
            hints = [f"'{close[0]}'" + ("" if len(bad) == 1 else f" (for '{key}')") for key in bad
                     if (close := difflib.get_close_matches(key, sorted(constraints), n=1, cutoff=0.6))]
            one = len(bad) == 1
            errors.append(
                f"{value_label(cls, par, table.row(row))}: key"
                f"{'' if one else 's'} {', '.join(repr(k) for k in bad)} {'is no constraint' if one else 'are no constraints'}"
                + (f". Did you mean {', '.join(hints)}?" if hints else "."))
    if errors:
        raise FlexToolConfigError(
            "User-constraint coefficients keyed by a name that is no constraint (the coefficient would be left out "
            "of the model):\n  " + "\n  ".join(errors))
