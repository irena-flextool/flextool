"""The place of a representative-period selection among the alternatives of a scenario.

A scenario is an ordered list of alternatives; a later one overrides the values of those below it.  A selection (the timeset with
its weights, and the ``period_timeset`` of the solves that use it) is in an alternative of its own, so it has an effect only when
the scenario has that alternative and none above it sets the same.

:func:`place_on_top` gives the change that puts a selection into a scenario, for the write of the selection itself, so that both
are in the database or none.  It goes on top, also when it is in the scenario already: the selection that was made last is the one
that is used.  An alternative above it that the user made is not overruled: the caller gets an error that names it.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence

from flextool._errors import FlexToolConfigError
from flextool.input_data import InputData, MapValue, load_when_free
from flextool.input_writer import AddToScenario, Change, SetScenario, Wait

#: Of a selection in the alternative X, the net-load iteration has the solves of its runs in ``X_solves`` while it runs.
SOLVES_SUFFIX = "_solves"

_TIMESET = ("timeline", "timeset_duration", "representative_period_weights")
_PARAMETERS = (("solve", "period_timeset"), *(("timeset", name) for name in _TIMESET))


def dedup_alternative_name(base: str, taken: set[str]) -> str:
    """Return *base*, or the first free ``base_2`` / ``base_3`` / … suffix.

    Pure helper (no DB access) so the GUI can compute the de-duplicated name
    against a cached name set both for the live CLI preview and for the launch,
    keeping the two in lock-step.

    Args:
        base: The desired alternative name.
        taken: Names already in use (case-sensitive).

    Returns:
        *base* if free, else ``f"{base}_{n}"`` for the smallest ``n >= 2`` that
        is not in *taken*.
    """
    if base not in taken:
        return base
    n = 2
    while f"{base}_{n}" in taken:
        n += 1
    return f"{base}_{n}"


def has_selection(data: InputData, alternative: str) -> bool:
    """Whether the *alternative* holds a selection of these tools: the timeset of its own name, with its weights."""
    return any((value.entity, value.alternative) == ((alternative,), alternative)
               for value in data.values("timeset", "representative_period_weights"))


def _is_only_a_selection(data: InputData, alternative: str) -> bool:
    """Whether these tools made the periods that the *alternative* gives solves: all of them are its own selection."""
    given = [value.value for value in data.values("solve", "period_timeset") if value.alternative == alternative]
    return has_selection(data, alternative) and all(
        isinstance(value, MapValue) and set(value.values) == {alternative} for value in given)


def hidden_by(source: str, stack: Sequence[str], alternative: str, solves: Collection[str], *, wait: float | Wait,
              also_selections: bool = False) -> dict[str, list[str]]:
    """The alternatives above *alternative* in the *stack* (the lowest first) that hide its selection for the *solves*, with what
    they set: ``{name: ["solve invest: period_timeset"]}``.  A null hides as well as a value.  Those of these tools are left out
    but for *also_selections*.  The database *source* is read only when something is above."""
    above = stack[stack.index(alternative) + 1:] if alternative in stack else ()
    if not above:
        return {}
    data = load_when_free(source, wait=wait, alternatives="all", parameters=_PARAMETERS, classes=["solve", "timeset"])
    found: dict[str, list[str]] = {}
    for cls, parameter in _PARAMETERS:
        for value in data.values(cls, parameter).stored():      # (nulls too)
            [entity] = value.entity
            if value.alternative in above and (entity in solves if cls == "solve" else entity == alternative):
                found.setdefault(value.alternative, []).append(f"{cls} {entity}: {parameter}")
    return {name: found[name] for name in above
            if name in found and (also_selections or not _is_only_a_selection(data, name))}


def place_on_top(source: str, scenarios: Mapping[str, Sequence[str]], scenario: str, alternative: str, solves: Collection[str], *,
                 wait: float | Wait, new_scenario: str | None = None) -> Change:
    """The change that puts the selection *alternative* for the *solves* on top of the *scenario*, or of *new_scenario*: a copy of
    it, made if it is not there.  *scenarios* are those of the database *source*, with their alternatives.

    Raises ``FlexToolConfigError`` when an alternative that the user made is above the selection in that scenario and sets the
    periods of the solves or the timeset, and when *new_scenario* is another scenario than a copy."""
    target, stack = scenario, scenarios[scenario]
    if new_scenario is not None:
        there = scenarios.get(new_scenario)
        if there is not None and [a for a in there if a != alternative] != [a for a in stack if a != alternative]:
            raise FlexToolConfigError(
                f"There is a scenario '{new_scenario}' already, with other alternatives than '{scenario}' and the new one.  It was not "
                "changed: give the new scenario another name.")
        target, stack = new_scenario, stack if there is None else there
    if hiding := hidden_by(source, stack, alternative, solves, wait=wait):
        raise FlexToolConfigError(
            f"Scenario '{scenario if target not in scenarios else target}' has the alternative '{alternative}' for the representative "
            "periods, but above it in the scenario are alternatives of yours that set the same, so the new periods would not be used:\n"
            + "\n".join(f"  - '{name}' ({'; '.join(what)})" for name, what in hiding.items())
            + "\nNothing was written.  Move them below it in the scenario, or take them out of the scenario or these values out of them.  "
              "Or give another name with --alternative-name: a new alternative goes on top of all.")
    if target in scenarios:
        return AddToScenario(target, alternative, on_top=True, below=(f"{alternative}{SOLVES_SUFFIX}",))
    return SetScenario(target, (*(name for name in stack if name != alternative), alternative))


def other_scenarios(scenarios: Mapping[str, Sequence[str]], alternative: str, *own: str | None) -> list[str]:
    """The scenarios that have the *alternative*, but for the *own* ones."""
    return [name for name, stack in scenarios.items() if alternative in stack and name not in own]


__all__ = ["SOLVES_SUFFIX", "dedup_alternative_name", "has_selection", "hidden_by", "other_scenarios", "place_on_top"]
