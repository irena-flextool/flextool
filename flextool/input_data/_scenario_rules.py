"""The rules by which a scenario chooses its entities and values, those of Spine's scenario filter: for the load of one
scenario (:mod:`flextool.input_data.spine`) and for a reader that holds every alternative (the AI assistant)."""

from __future__ import annotations

from collections.abc import Collection, Hashable, Iterable, Mapping
from typing import Any, Protocol, TypeVar


class _Placed(Protocol):
    """A value, or what stands for one, with its entity and its alternative."""

    entity: Any
    alternative: Any


V = TypeVar("V", bound=_Placed)
E = TypeVar("E", bound=Hashable)
A = TypeVar("A", bound=Hashable)


def stated_activity(set_active: Iterable[tuple[E, A, bool]], rank: Mapping[A, int]) -> dict[E, tuple[A, bool]]:
    """What the highest of the scenario's alternatives (*rank*: the highest number wins) that say something of an entity
    says: ``{entity: (alternative, active)}``."""
    said: dict[E, tuple[A, bool]] = {}
    for entity, alternative, active in set_active:
        if alternative in rank and (entity not in said or rank[alternative] > rank[said[entity][0]]):
            said[entity] = (alternative, bool(active))
    return said


def active_entities(
    classes: Mapping[Hashable, bool],
    entity_class: Mapping[E, Hashable],
    elements: Mapping[E, Collection[E]],
    set_active: Iterable[tuple[E, A, bool]],
    rank: Mapping[A, int],
) -> set[E]:
    """The entities in the scenario. An entity's own activity is its :func:`stated_activity`, else the default of its
    class (*classes*); an entity with elements needs its elements active too."""
    said = stated_activity(set_active, rank)
    own = {entity for entity, cls in entity_class.items() if (said[entity][1] if entity in said else classes[cls])}
    return {entity for entity in own if own.issuperset(elements.get(entity, ()))}


def winners(values: Iterable[V], rank: Mapping[Any, int], active: Collection[Any] | None = None) -> list[V]:
    """Of the values of one parameter, for each of the *active* entities (``None``: every one) the one in the highest of
    the scenario's alternatives (a null too)."""
    best: dict[Any, V] = {}
    for value in values:
        if value.alternative in rank and (active is None or value.entity in active):
            held = best.get(value.entity)
            if held is None or rank[value.alternative] > rank[held.alternative]:
                best[value.entity] = value
    return list(best.values())
