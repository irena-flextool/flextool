"""The order in which plots show the labels of a level.  The planners and renderers take the order from here and never
sort labels themselves.

An explicit setting comes first on every axis: ``subplot_order`` for the subplots, then the entities and scenarios
listed in the plot settings, in their order (:func:`settings_labels`).  The labels it does not list follow by the kind of
the level (its letter in ``map_dimensions_for_plots``, :func:`level_kind`):

* :data:`TIME` (periods, steps, solves, stochastic stages and branches): the order of the result table;
* :data:`ENTITY` (entities, groups, scenarios): alphabetical without regard to case, numbers as numbers
  (:func:`natural_key`);
* :data:`CATEGORY` (FlexTool's own categories: cost types, flow kinds): the order of the result table.

(The bars still order their labels in ``orchestrator`` and ``subplot_helpers._sort_subs``.)
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence

from flextool.plot_outputs.color_template import template_label_order

TIME, ENTITY, CATEGORY = "time", "entity", "category"

_TIME_LETTERS, _ENTITY_LETTERS = frozenset("dt"), frozenset("eg")
#: Levels that are time-like whatever letter a plot gives them.  (The letter ``s`` is the solve among the row levels and
#: the compared scenario among the column levels, so it is told by the name.)
TIME_LEVELS = frozenset({"solve", "period", "time", "solve_period", "stage", "branch", "forecast"})
SCENARIO_LEVEL = "scenario"

#: The entity classes of the plot settings that can list the labels of a level, by the level's name.
_SETTINGS_CLASSES: dict[str, tuple[str, ...]] = {
    "unit": ("unit",), "connection": ("connection",), "process": ("unit", "connection"),
    "node": ("node", "storage"), "source": ("node", "storage"), "sink": ("node", "storage"), "storage": ("storage",),
    "group": ("nodeGroup", "flowGroup"), "node_group": ("nodeGroup",), "nodeGroup": ("nodeGroup",),
    "flow_group": ("flowGroup",), "flowGroup": ("flowGroup",),
}


def level_kind(level: str, letter: str) -> str:
    """The kind (module text) of the level named *level* with *letter* in ``map_dimensions_for_plots``."""
    if level == SCENARIO_LEVEL:
        return ENTITY
    if level.lower() in TIME_LEVELS or letter in _TIME_LETTERS:
        return TIME
    return ENTITY if letter in _ENTITY_LETTERS else CATEGORY


def natural_key(label: str) -> tuple:
    """The sort key of entity labels: case ignored, runs of digits as numbers (``node2`` before ``node10``); labels that
    differ in case or leading zeros only, by code point."""
    parts = re.split(r"([0-9]+)", label.casefold())
    return tuple(int(part) if i % 2 else part for i, part in enumerate(parts)), label


def settings_labels(template: Mapping | None, level: str) -> list[str]:
    """The labels that the plot settings *template* list for the level named *level*, in file order."""
    if level == SCENARIO_LEVEL:
        return template_label_order(template, scenario=True)
    return [label for cls in _SETTINGS_CLASSES.get(level, ())
            for label in template_label_order(template, entity_class=cls)]


def ordered_labels(labels: Sequence[str], kind: str, listed: Sequence[str] = ()) -> list[str]:
    """The distinct *labels* (given in table order) of a level of *kind* in the order of the rule: those *listed* in the
    plot settings (found without regard to case, as their colours are), then the others."""
    distinct = list(dict.fromkeys(labels))
    if kind == TIME:
        return distinct
    if kind == ENTITY:
        distinct.sort(key=natural_key)
    return listed_first(distinct, listed, key=str.lower)


def listed_first(labels: Sequence[str], listed: Sequence[str], key: Callable[[str], str] = str) -> list[str]:
    """*labels* with those in *listed* (compared by *key*) first, in its order; the others keep their order."""
    place = {key(str(label)): i for i, label in reversed(list(enumerate(listed)))}
    return sorted(labels, key=lambda label: place.get(key(label), len(place) + len(listed)))


def ordered_keys(keys: Iterable[tuple[str, ...]], levels: Sequence[str], orders: Mapping[str, Sequence[str]],
                 ) -> list[tuple[str, ...]]:
    """The distinct *keys* (label tuples over *levels*) in the order they are shown, with the labels of each level in the
    order *orders* gives: by the first level, then within each of its labels by the next; the scenario goes before the
    other levels."""
    by = sorted(range(len(levels)), key=lambda i: levels[i] != SCENARIO_LEVEL)
    rank = [{label: n for n, label in enumerate(orders[level])} for level in levels]
    return sorted(set(keys), key=lambda key: tuple(rank[i][key[i]] for i in by))
