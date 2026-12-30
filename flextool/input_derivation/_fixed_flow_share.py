"""``fixed_flow_share`` of the outputs and inputs of units: the shares as the model uses them, and their input errors.

The engine reads the shares through :func:`shares_in_use` too (``engine/preprocess/params/_fixed_flow_share``), so that the checks and the model
cannot differ."""
from __future__ import annotations

from collections.abc import Collection, Iterable

from flextool.engine.input._solve_state import FlexToolConfigError

PARAMETER = "fixed_flow_share"
#: ``{side: its relationship class}``.
SIDES: dict[str, str] = {"output": "unit__outputNode", "input": "unit__inputNode"}
#: The shares of a side may add up to 1 ± this (rounded tables); they are scaled to exactly 1.
SUM_TOLERANCE = 1e-3
#: A smaller share is 0: no flow.
SMALLEST_SHARE = 1e-6


def shares_in_use(given: "dict[str, dict[str, float]]") -> "dict[str, dict[str, float]]":
    """``{unit: {node: share}}`` of one side as the model uses *given*: a share below :data:`SMALLEST_SHARE` is 0, and the others are scaled
    to add up to 1.  A unit with one share is left out: it has nothing to split."""
    out: dict[str, dict[str, float]] = {}
    for unit, shares in given.items():
        kept = {node: share if share >= SMALLEST_SHARE else 0.0 for node, share in shares.items()}
        total = sum(kept.values())
        if len(kept) > 1 and total > 0.0:
            out[unit] = {node: share / total for node, share in sorted(kept.items())}
    return out


def counted_minimums(given: "dict[str, float]", shares: "dict[str, float]") -> "dict[str, float]":
    """The minimum shares *given* ``{node: value}`` of one side of a unit as the model counts them: at the nodes with a share (*shares*, :func:`shares_in_use`) the largest of them,
    times the share."""
    largest = max((given.get(node, 0.0) for node, share in shares.items() if share > 0.0), default=0.0)
    return {node: shares[node] * largest if node in shares else value for node, value in given.items()}


def profile_name(profile: str, share: float, taken: Collection[str]) -> str:
    """The name in the model of *profile* times *share*, none of the names *taken* (the profiles of the database)."""
    name = f"{profile} (share {share:.12g})"
    while name in taken:
        name += "*"
    return name


def _values(db, entity_class: str, parameter: str) -> "dict[tuple[str, str], object]":
    return {tuple(pv["entity_byname"]): pv["parsed_value"]
            for pv in db.find_parameter_values(entity_class_name=entity_class, parameter_definition_name=parameter) if pv["type"] is not None}


def given_shares(db, side: str) -> "dict[str, dict[str, float]]":
    """``{unit: {node: share}}`` of the *side* (:data:`SIDES`) as given."""
    out: dict[str, dict[str, float]] = {}
    for (unit, node), share in _values(db, SIDES[side], PARAMETER).items():
        out.setdefault(unit, {})[node] = float(share)
    return out


def shared_profile_names(db, profiles: Iterable[str]) -> list[str]:
    """Every name that :func:`profile_name` can give the *profiles* of the database."""
    found = {share for side in SIDES for shares in shares_in_use(given_shares(db, side)).values() for share in shares.values()}
    names = set(profiles)
    return sorted(profile_name(profile, share, names) for profile in names for share in found)


def _listed(values: "dict[str, float]") -> str:
    return ", ".join(f"{node} {value:g}" for node, value in sorted(values.items()))


def validate_fixed_flow_shares(db) -> None:
    """:class:`FlexToolConfigError` for the shares of a unit's outputs, or inputs, that the model cannot use: one below 0, a sum other than 1,
    nodes with different ``conversion_flow_coeff`` or ``inertia_constant``, or a ``startup_only`` input, which has no flow."""
    from flextool.input_derivation._validators._processes import startup_only_arcs

    errors: list[str] = []
    no_flow = startup_only_arcs(db)
    for side, cls in SIDES.items():
        coefficients, inertia = _values(db, cls, "conversion_flow_coeff"), _values(db, cls, "inertia_constant")
        for unit, shares in sorted(given_shares(db, side).items()):
            start = f"unit '{unit}', {side}s: "
            if side == "input" and (idle := sorted(n for n in shares if (unit, n) in no_flow)):
                errors.append(f"{start}{', '.join(idle)} has a share, but with startup_input_method startup_only it has no flow.  Remove its share.")
            if any(share < 0.0 for share in shares.values()):
                errors.append(f"{start}a share is below 0 ({_listed(shares)}).")
            elif abs(sum(shares.values()) - 1.0) > SUM_TOLERANCE + 1e-9:
                errors.append(f"{start}the shares add up to {sum(shares.values()):g}, not to 1 ({_listed(shares)}).")
            of_nodes = {node: float(coefficients.get((unit, node), 1.0)) for node in shares}
            if len(set(of_nodes.values())) > 1:
                errors.append(f"{start}conversion_flow_coeff differs between the nodes with a share ({_listed(of_nodes)}).  The shares split one "
                              "product: give these nodes the same coefficient, or take the share away from another product.")
            constants = {node: float(inertia[unit, node]) for node in shares if (unit, node) in inertia}
            if len(set(constants.values())) > 1:
                errors.append(f"{start}inertia_constant differs between the nodes with a share ({_listed(constants)}).  It is of the whole unit: give it at one node, "
                              "or the same at all of them.")
    if errors:
        raise FlexToolConfigError(f"Invalid {PARAMETER}:\n  " + "\n  ".join(errors))


__all__ = ["PARAMETER", "SIDES", "counted_minimums", "given_shares", "profile_name", "shared_profile_names", "shares_in_use", "validate_fixed_flow_shares"]
