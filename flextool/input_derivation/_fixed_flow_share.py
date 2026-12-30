"""``fixed_flow_share`` of the outputs and inputs of units: the shares as the model uses them, and their input errors.

The engine reads the shares through :func:`shares_in_use` too (``engine/preprocess/params/_fixed_flow_share``), so that the checks and the model
cannot differ.  The functions take the shares of a side as plain values, ``{(unit, node): share}``: each caller reads its own source."""
from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.input_data import InputData

PARAMETER = "fixed_flow_share"
#: ``{side: its relationship class}``.
SIDES: dict[str, str] = {"output": "unit__outputNode", "input": "unit__inputNode"}
#: The shares of a side may add up to 1 ± this (rounded tables); they are scaled to exactly 1.
SUM_TOLERANCE = 1e-3
#: A smaller share is 0: no flow.
SMALLEST_SHARE = 1e-6


def shares_in_use(given: "Mapping[tuple[str, str], Any]") -> "dict[str, dict[str, float]]":
    """``{unit: {node: share}}`` of one side as the model uses *given* ``{(unit, node): share}``: a share below :data:`SMALLEST_SHARE` is 0, and the others are scaled
    to add up to 1.  A unit with one share is left out: it has nothing to split."""
    out: dict[str, dict[str, float]] = {}
    for unit, shares in _by_unit(given).items():
        kept = {node: share if share >= SMALLEST_SHARE else 0.0 for node, share in shares.items()}
        total = sum(kept.values())
        if len(kept) > 1 and total > 0.0:
            out[unit] = {node: share / total for node, share in sorted(kept.items())}
    return out


def _given(data: InputData, cls: str, parameter: str) -> "dict[tuple[str, str], Any]":
    from flextool.input_derivation._validators._time_facts import rows

    return {arc: value for arc, _, value in rows(data.values(cls, parameter))}


def shares_of(data: InputData, side: str) -> "dict[str, dict[str, float]]":
    """:func:`shares_in_use` of the *side* (:data:`SIDES`) in the input."""
    return shares_in_use(_given(data, SIDES[side], PARAMETER))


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


def _by_unit(values: "Mapping[tuple[str, str], Any]") -> "dict[str, dict[str, float]]":
    out: dict[str, dict[str, float]] = {}
    for (unit, node), share in values.items():
        out.setdefault(unit, {})[node] = float(share)
    return out


def shared_profile_names(given: "Iterable[Mapping[tuple[str, str], Any]]", profiles: Iterable[str]) -> list[str]:
    """Every name that :func:`profile_name` can give the *profiles* of the database.  *given*: the shares of each side."""
    found = {share for of_side in given for shares in shares_in_use(of_side).values() for share in shares.values()}
    names = set(profiles)
    return sorted(profile_name(profile, share, names) for profile in names for share in found)


def _listed(values: "dict[str, float]") -> str:
    return ", ".join(f"{node} {value:g}" for node, value in sorted(values.items()))


def validate_fixed_flow_shares(data: InputData) -> None:
    """:class:`FlexToolConfigError` for the shares of a unit's outputs, or inputs, that the model cannot use: one below 0, a sum other than 1,
    nodes with different ``conversion_flow_coeff`` or ``inertia_constant``, or a ``startup_only`` input, which has no flow."""
    from flextool.input_derivation._validators._processes import startup_only_arcs

    errors: list[str] = []
    no_flow = startup_only_arcs(data)
    for side, cls in SIDES.items():
        coefficients, inertia = _given(data, cls, "conversion_flow_coeff"), _given(data, cls, "inertia_constant")
        for unit, shares in sorted(_by_unit(_given(data, cls, PARAMETER)).items()):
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


__all__ = ["PARAMETER", "SIDES", "counted_minimums", "profile_name", "shared_profile_names", "shares_in_use", "shares_of", "validate_fixed_flow_shares"]
