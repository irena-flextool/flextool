"""The order in which plots show the labels of a level.  The planners and renderers take the order from here and never
sort labels themselves.

A level is one of three kinds, by its letter in ``map_dimensions_for_plots`` (:func:`level_kind`):

* :data:`TIME` (periods, steps, solves, stochastic stages and branches): the order of the result table;
* :data:`ENTITY` (entities, groups, scenarios): by label (:func:`entity_key`);
* :data:`CATEGORY` (FlexTool's own categories: cost types, flow kinds): the order of the result table.
"""
from __future__ import annotations

from collections.abc import Sequence

TIME, ENTITY, CATEGORY = "time", "entity", "category"

_TIME_LETTERS, _ENTITY_LETTERS = frozenset("dt"), frozenset("eg")
#: Levels that are time-like whatever letter a plot gives them.  (The letter ``s`` is the solve among the row levels and
#: the compared scenario among the column levels, so it is told by the name.)
TIME_LEVELS = frozenset({"solve", "period", "time", "solve_period", "stage", "branch", "forecast"})
SCENARIO_LEVEL = "scenario"


def level_kind(level: str, letter: str) -> str:
    """The kind (module text) of the level named *level* with *letter* in ``map_dimensions_for_plots``."""
    if level == SCENARIO_LEVEL:
        return ENTITY
    if level.lower() in TIME_LEVELS or letter in _TIME_LETTERS:
        return TIME
    return ENTITY if letter in _ENTITY_LETTERS else CATEGORY


def entity_key(label: str):
    """The sort key of an entity label."""
    return label


def label_ranks(labels: Sequence[str], kind: str) -> dict[str, int]:
    """Each distinct label of a level of *kind* -> its place; *labels* come in table order."""
    ordered = dict.fromkeys(labels)
    return {label: i for i, label in enumerate(sorted(ordered, key=entity_key) if kind == ENTITY else ordered)}
