"""The order in which plots show the labels of a level.  The planners and renderers take the order from here and never
sort labels themselves.

An explicit setting comes first on every axis: ``subplot_order`` for the subplots, then the entities and scenarios
listed in the plot settings, in their order (:func:`settings_labels`).  The labels it does not list follow by the kind of
the level (its letter in ``map_dimensions_for_plots``, :func:`level_kind`):

* :data:`TIME` (periods, steps, solves, stochastic stages and branches): the order of the result table;
* :data:`ENTITY` (entities, groups, scenarios): alphabetical without regard to case, numbers as numbers
  (:func:`natural_key`);
* :data:`CATEGORY` (FlexTool's own categories: cost types, flow kinds): the order of the result table.

Where a time-like level comes in several orders (the steps of compared scenarios, of the periods or of the rolls), the
orders are merged (:func:`merged_rows`): a common step has one place, a step that only some have stands at its place among
them.

(The bars still order their labels in ``orchestrator`` and ``subplot_helpers._sort_subs``.)
"""
from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from heapq import heapify, heappop, heappush
from itertools import chain, groupby, pairwise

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
                 scenario_first: bool = True) -> list[tuple[str, ...]]:
    """The distinct *keys* (label tuples over *levels*) in the order they are shown, with the labels of each level in the
    order *orders* gives: by the first level, then within each of its labels by the next; the scenario goes before the
    other levels, unless *scenario_first* is off (bar labels, which are read from the first level to the last)."""
    by = sorted(range(len(levels)), key=lambda i: scenario_first and levels[i] != SCENARIO_LEVEL)
    rank = [{label: n for n, label in enumerate(orders[level])} for level in levels]
    return sorted(set(keys), key=lambda key: tuple(rank[i][key[i]] for i in by))


# ---------------------------------------------------------------------------
#  Merging the orders of several scenarios, periods or rolls
# ---------------------------------------------------------------------------

def merged_rows(sequences: Iterable[Sequence[tuple]]) -> tuple[list[tuple], list[tuple]]:
    """``(rows, contradicted)``: the distinct label tuples of *sequences* (each in its own order, such as the ``(period,
    step)`` rows of one scenario) in one order that keeps the order of each, and the labels they order differently.

    The first level is ordered first, then the next within each of its labels, so a period stays in one piece.  Labels
    that no chain of sequences puts in an order are in the order first seen; so are, among themselves, labels whose
    orders contradict each other.
    """
    unique = [s for s in dict.fromkeys(tuple(dict.fromkeys(sequence)) for sequence in sequences) if s]
    if len(unique) < 2:
        return list(unique[0]) if unique else [], []
    if len(unique[0][0]) == 1 or not all(_in_blocks(sequence) for sequence in unique):
        return _merged(unique)
    contradicted: list[tuple] = []
    heads, crossed = _merged([list(dict.fromkeys(row[:1] for row in sequence)) for sequence in unique])
    contradicted += crossed
    tails: dict[tuple, list[list[tuple]]] = {head: [] for head in heads}
    for sequence in unique:
        own: dict[tuple, list[tuple]] = {}
        for row in sequence:
            own.setdefault(row[:1], []).append(row[1:])
        for head, part in own.items():
            tails[head].append(part)
    rows = []
    for head in heads:
        part, crossed = merged_rows(tails[head])
        rows += [head + row for row in part]
        contradicted += [head + row for row in crossed]
    return rows, contradicted


def _in_blocks(sequence: Sequence[tuple]) -> bool:
    """Whether the rows of *sequence* with the same first label are next to each other."""
    heads = [head for head, _ in groupby(sequence, key=lambda row: row[0])]
    return len(heads) == len(set(heads))


def _merged(sequences: Sequence[Sequence[tuple]]) -> tuple[list[tuple], list[tuple]]:
    """:func:`merged_rows` with the labels taken as they are: the topological order of the pairs of neighbours, the label
    first seen first among those that can come next."""
    labels = list(dict.fromkeys(chain.from_iterable(sequences)))
    place = {label: i for i, label in enumerate(labels)}            # a label is its place in the order first seen
    lines = [[place[label] for label in sequence] for sequence in sequences]
    after: list[set[int]] = [set() for _ in labels]
    for line in lines:
        if len(line) == len(labels) and all(_ascending(line, other) for other in lines):
            return [labels[i] for i in line], []                    # one sequence has every label, and the others agree
        for a, b in pairwise(line):
            after[a].add(b)
    order = _topological(after)
    if len(order) == len(labels):
        return [labels[i] for i in order], []
    # Some labels contradict each other: each such set takes one place, its labels as first seen.
    group = list(range(len(labels)))
    members = {}
    for component in _components(after):
        members[first := min(component)] = sorted(component)
        for i in component:
            group[i] = first
    links: list[set[int]] = [set() for _ in labels]
    for a, following in enumerate(after):
        links[group[a]] |= {group[b] for b in following if group[b] != group[a]}
    order = [i for first in _topological(links, members) for i in members[first]]
    return [labels[i] for i in order], [labels[i] for i in sorted(
        i for component in members.values() if len(component) > 1 for i in component)]


def _ascending(line: Sequence[int], other: Sequence[int]) -> bool:
    """Whether *other* has its labels in the order *line* has them."""
    if line is other:
        return True
    at = [0] * len(line)
    for i, label in enumerate(line):
        at[label] = i
    return all(at[a] < at[b] for a, b in pairwise(other))


def _topological(after: Sequence[Collection[int]], nodes: Iterable[int] | None = None) -> list[int]:
    """The numbers *nodes* (default: all) so that each comes before those in ``after[number]``, the smallest first among
    those that can come next; numbers on or behind a cycle are left out."""
    waits = [0] * len(after)
    for following in after:
        for b in following:
            waits[b] += 1
    ready = [i for i in (range(len(after)) if nodes is None else nodes) if not waits[i]]
    heapify(ready)
    out = []
    while ready:
        out.append(first := heappop(ready))
        for b in after[first]:
            waits[b] -= 1
            if not waits[b]:
                heappush(ready, b)
    return out


def _components(after: Sequence[Collection[int]]) -> list[list[int]]:
    """The strongly connected components of the graph *after* (number -> the numbers that follow it): numbers in one
    component come both before and after each other (Tarjan's algorithm, without recursion)."""
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    out = []
    for root in range(len(after)):
        if root in index:
            continue
        work = [(root, iter(after[root]))]
        index[root] = low[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        while work:
            node, following = work[-1]
            for other in following:
                if other not in index:
                    index[other] = low[other] = len(index)
                    stack.append(other)
                    on_stack.add(other)
                    work.append((other, iter(after[other])))
                    break
                if other in on_stack:
                    low[node] = min(low[node], index[other])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[node])
                if low[node] == index[node]:
                    component = []
                    while not component or component[-1] != node:
                        component.append(stack.pop())
                        on_stack.discard(component[-1])
                    out.append(component)
    return out
