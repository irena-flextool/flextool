"""Map keys of the user-constraint coefficients (``constraint_*_coeff``, keyed by constraint name) that name no
``constraint``.

Part of :mod:`flextool.input_derivation._validators` (see the package docstring)."""

from __future__ import annotations

import difflib
import functools
import json

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_derivation._validators._common import _pv_rows


@functools.cache
def constraint_keyed_parameters() -> tuple[tuple[str, str], ...]:
    """``(class, parameter)`` of the shipped schema's coefficients keyed by constraint name: the map parameters
    named ``constraint_*_coeff`` (unit, connection, storage and the flows' ``constraint_flow_coeff``)."""
    from flextool.update_flextool.shipped_schema import shipped_schema

    schema = shipped_schema()
    return tuple(sorted(key for key in schema.parameters
                        if key[1].startswith("constraint_") and key[1].endswith("_coeff")
                        and any(kind == "map" for kind, _rank in schema.value_types.get(key, ()))))


def _map_keys(raw) -> list[str]:
    """The keys of a map value's outer level, from its database JSON."""
    value = json.loads(raw)
    data = value.get("data") if isinstance(value, dict) else None
    if isinstance(data, dict):
        return [str(k) for k in data]
    if isinstance(data, list):
        return [str(e[0]) for e in data if isinstance(e, list) and e]
    return []


def validate_constraint_keys(db, constraints: set[str] | None = None) -> None:
    """:class:`FlexToolConfigError` listing every key of an explicit ``constraint_*_coeff`` value of the scenario
    (``db``: the names as stored) that is no constraint: the engine joins the coefficients with the constraints and
    drops the rest, so a mistyped key left the constraint without that term (or, its only term, without any).

    ``constraints``: the ``constraint`` entities of the whole database (a key naming a constraint that the scenario
    leaves out is ignored by design, ``user_constraints.md``); None: the scenario's.  Each error names the entity,
    the parameter, the alternative, the keys and the closest constraint name."""
    if constraints is None:
        constraints = {ent["entity_byname"][0] for ent in db.find_entities(entity_class_name="constraint")}
    errors: list[str] = []
    for cls, par in constraint_keyed_parameters():
        for pv in _pv_rows(db, cls, par):
            if pv["type"] != "map":
                continue
            bad = [k for k in dict.fromkeys(_map_keys(pv["value"])) if k not in constraints]
            if not bad:
                continue
            entity = ", ".join(str(b) for b in pv["entity_byname"])
            hints = [f"'{close[0]}'" + ("" if len(bad) == 1 else f" (for '{key}')") for key in bad
                     if (close := difflib.get_close_matches(key, sorted(constraints), n=1, cutoff=0.6))]
            one = len(bad) == 1
            errors.append(
                f"{cls} '{entity}', parameter '{par}' (alternative '{pv['alternative_name']}'): key"
                f"{'' if one else 's'} {', '.join(repr(k) for k in bad)} {'is no constraint' if one else 'are no constraints'}"
                + (f". Did you mean {', '.join(hints)}?" if hints else "."))
    if errors:
        raise FlexToolConfigError(
            "User-constraint coefficients keyed by a name that is no constraint (the coefficient would be left out "
            "of the model):\n  " + "\n  ".join(errors))
