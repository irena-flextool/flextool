"""The ordering rule of plots, checked on plan forms against the result tables (not against another snapshot).

The rule, by the letter of the level in ``map_dimensions_for_plots``:

* an explicit setting first, on every axis: ``subplot_order`` for the subplots, then the entities and scenarios listed
  in the plot settings, in their order; the rules below order the labels it does not list, after the listed ones;
* time-like levels (``d``, ``t``, ``s``): the order of the result table, also when several of them share an axis.  Where
  they come in several orders (the scenarios compared, the periods, rolls or entities of a table) the drawn order keeps
  each of them (:func:`_time_faults`): two labels that none of them orders are in the order first seen, and so are labels
  whose orders contradict each other;
* entities (``e``, ``g``) and scenarios: alphabetical without regard to case, numbers as numbers (:func:`natural_key`);
* every other level (cost types, flow kinds, ...): the order in which the result table first has them.

An axis with several levels is ordered by its first level, then within each value by the next.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path

from .plan_form import PlanForm

TIME, ENTITY, CATEGORY, SCENARIO = "time", "entity", "category", "scenario"
_TIME_LETTERS, _ENTITY_LETTERS = "dts", "eg"
#: Levels that are time-like whatever letter a plot gives them.
_TIME_NAMES = frozenset({"period", "time", "solve", "branch", "stage", "forecast", "solve_period"})


def natural_key(label: str) -> tuple:
    """The sort key of entity labels: case ignored, digit runs as numbers, ties (``Coal`` / ``coal``) by code point."""
    parts = re.split(r"([0-9]+)", label.casefold())
    return tuple(int(p) if i % 2 else p for i, p in enumerate(parts)), label


@dataclass
class ResultTable:
    """The labels of one result table of one scenario, in table order: *rows* and *columns* are label tuples over
    *row_levels* and *column_levels* (without the scenario level)."""
    row_levels: list[str]
    rows: list[tuple]
    column_levels: list[str]
    columns: list[tuple]


@dataclass
class PlotRule:
    """What orders one plot: the *tables* it draws (one per scenario), the class of each level (:data:`TIME`, ...),
    ``subplot_order``, *settings*: the labels the plot settings list for a level, in their order, and *listed*: the key of
    a drawn item (a label tuple over the item levels) among the labels of the plot's own colour section, ``None`` for an
    unlisted one."""
    tables: list[ResultTable]
    classes: dict[str, str]
    subplot_order: list[str] = field(default_factory=list)
    listed: Callable[[tuple], object] = lambda item: None
    settings: dict[str, list[str]] = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    # -- the table's own orders ------------------------------------------------------------------------------------
    def first_seen(self, levels: tuple[str, ...]) -> dict[tuple, int]:
        """Each label tuple of *levels* -> its place in the order the tables first have it."""
        if levels not in self._cache:
            seen: dict[tuple, int] = {}
            for table in self.tables:
                for key, _ in self._projection(table, levels):
                    seen.setdefault(key, len(seen))
            self._cache[levels] = seen
        return self._cache[levels]

    def timelines(self, levels: tuple[str, ...]) -> list[dict[tuple, int]]:
        """The orders the time-like *levels* have in the tables: one per scenario and per value of the row levels that
        are not in *levels* (the steps of each period, when a plot shows the steps only; the periods of each entity)."""
        key = ("timelines", levels)
        if key not in self._cache:
            out = []
            for table in self.tables:
                blocks: dict[tuple, dict[tuple, int]] = {}
                for label, rest in self._projection(table, levels):
                    block = blocks.setdefault(rest, {})
                    block.setdefault(label, len(block))
                out += blocks.values()
            self._cache[key] = [b for b in out if len(b) > 1]
        return self._cache[key]

    def _projection(self, table: ResultTable, levels: tuple[str, ...]):
        """``(labels of levels, labels of the other levels)`` per row or column of *table*."""
        for names, keys in ((table.row_levels, table.rows), (table.column_levels, table.columns)):
            if all(level in names for level in levels):
                at = [names.index(level) for level in levels]
                rest = [i for i, n in enumerate(names) if n not in levels]
                for k in keys:
                    yield tuple(k[i] for i in at), tuple(k[i] for i in rest)
                return


def _monotone(values: list, key: Callable) -> bool:
    keys = [key(v) for v in values]
    return all(a <= b for a, b in zip(keys, keys[1:], strict=False))


def _leads(follows: dict[tuple, set[tuple]], a: tuple, b: tuple) -> bool:
    """Whether a chain of *follows* (label -> the labels next to it in some order) goes from *a* to *b*."""
    reached, todo = {a}, [a]
    while todo:
        for label in follows.get(todo.pop(), ()):
            if label == b:
                return True
            if label not in reached:
                reached.add(label)
                todo.append(label)
    return False


def _merge_faults(drawn: list[tuple], lines: list[list[tuple]], seen: dict[tuple, int]) -> bool:
    """Whether *drawn* is not a merge of the orders *lines*, said without computing one.

    ``x`` goes before ``y`` when a chain of lines leads from ``x`` to ``y``; labels with a chain both ways contradict each
    other.  *drawn* is a merge when no line goes backwards, contradicting labels aside, and when neighbours that no chain
    orders (or that contradict each other) are as first *seen*: they could be swapped."""
    follows: dict[tuple, set[tuple]] = {}
    for line in lines:
        for a, b in zip(line, line[1:], strict=False):
            follows.setdefault(a, set()).add(b)
    place = {label: i for i, label in enumerate(drawn)}
    for line in lines:
        shown = [label for label in line if label in place]
        if any(place[a] > place[b] and not _leads(follows, b, a) for a, b in zip(shown, shown[1:], strict=False)):
            return True
    return any(seen[a] > seen[b] and (not _leads(follows, a, b) or _leads(follows, b, a))
               for a, b in zip(drawn, drawn[1:], strict=False))


def _time_faults(rule: PlotRule, drawn: list[tuple], names: tuple[str, ...]) -> bool:
    """Whether the labels *drawn* of neighbouring time-like levels are not in the order of the rule.  Several levels are
    checked one by one (the periods, then the steps within each) when every order has each period in one piece; then the
    drawn order has to have them so too."""
    lines, seen = [list(line) for line in rule.timelines(names)], rule.first_seen(names)
    if len(names) == 1 or not all(_in_pieces(line) for line in lines):
        return _merge_faults(drawn, lines, seen)
    if not _in_pieces(drawn):
        return True

    def below(labels, head: tuple) -> list[tuple]:
        n = len(head)
        return list(dict.fromkeys(label[n:n + 1] for label in labels if label[:n] == head))
    heads = {label[:n] for label in drawn for n in range(len(names))}
    return any(_merge_faults(below(drawn, head), [below(line, head) for line in lines],
                             {label: i for i, label in enumerate(below(seen, head))}) for head in heads)


def _in_pieces(labels: list[tuple]) -> bool:
    """Whether the labels under each label of the outer levels are next to each other."""
    return all(len(runs) == len(set(runs)) for n in range(1, len(labels[0]) if labels else 0)
               for runs in [[head for head, _ in groupby(labels, key=lambda label: label[:n])]])


def _merge(lines: list[list[tuple]], seen: dict[tuple, int]) -> list[tuple]:
    """The merge of the orders *lines*, for the text of a finding: again and again the label first seen of those that no
    label still left comes before (contradictions aside)."""
    before: dict[tuple, set[tuple]] = {}
    follows: dict[tuple, set[tuple]] = {}
    for line in lines:
        for a, b in zip(line, line[1:], strict=False):
            follows.setdefault(a, set()).add(b)
            before.setdefault(b, set()).add(a)
    left = sorted(seen, key=seen.__getitem__)
    out = []
    while left:
        out.append(next((x for x in left if not any(a in left and not _leads(follows, x, a) for a in before.get(x, ()))),
                        left[0]))
        left.remove(out[-1])
    return out


def _level_key(rule: PlotRule, level: str, listed: list[str]) -> Callable[[tuple], tuple]:
    """The sort key of the 1-tuples of an entity, scenario or category *level*: the *listed* labels, then those of the
    plot settings (found without regard to case, as their colours are), then the others."""
    first = {label: i for i, label in enumerate(listed)}
    second = {label.lower(): i for i, label in reversed(list(enumerate(rule.settings.get(level, ()))))}
    category = rule.classes[level] == CATEGORY
    seen = rule.first_seen((level,)) if category else {}

    def key(value: tuple) -> tuple:
        label = value[0]
        if label in first:
            return 0, first[label]
        if label.lower() in second:
            return 1, second[label.lower()]
        return 2, (seen.get(value, len(seen)) if category else natural_key(label))
    return key


def expected_order(rule: PlotRule, labels: list[tuple], levels: list[str], listed: list[str] = ()) -> list[tuple] | None:
    """*labels* (tuples over *levels*, drawn in this order) in the order of the rule, ``None`` when they already are.

    A label may be repeated next to itself (a timeline gap, the parts of a split subplot)."""
    labels = [k for k, _ in groupby(labels)]
    blocks: list[tuple[int, int]] = []                  # neighbouring time-like levels are one block
    for i, level in enumerate(levels):
        if blocks and rule.classes[level] == TIME and rule.classes[levels[i - 1]] == TIME:
            blocks[-1] = (blocks[-1][0], i + 1)
        else:
            blocks.append((i, i + 1))

    def ordered(part: list[tuple], depth: int) -> bool:
        if depth == len(blocks) or len(part) < 2:
            return True
        lo, hi = blocks[depth]
        runs = [(k, list(g)) for k, g in groupby(part, key=lambda t: t[lo:hi])]
        values = [k for k, _ in runs]
        if len(set(values)) != len(values):
            return False
        names = tuple(levels[lo:hi])
        if rule.classes[names[0]] == TIME:
            good = not _time_faults(rule, values, names)
        else:
            good = _monotone(values, _level_key(rule, names[0], listed))
        return good and all(ordered(g, depth + 1) for _, g in runs)

    if ordered(labels, 0):
        return None
    merged = {names: {label: i for i, label in enumerate(
        _merge([list(line) for line in rule.timelines(names)], rule.first_seen(names)))}
        for lo, hi in blocks if rule.classes[(names := tuple(levels[lo:hi]))[0]] == TIME}

    def key(label: tuple) -> tuple:
        out = []
        for lo, hi in blocks:
            names = tuple(levels[lo:hi])
            if rule.classes[names[0]] == TIME:
                out.append((1, merged[names][label[lo:hi]]))
            else:
                out.append(_level_key(rule, names[0], listed)(label[lo:hi]))
        return tuple(out)
    return sorted(dict.fromkeys(labels), key=key)


def expected_items(rule: PlotRule, items: list[tuple], levels: list[str]) -> list[tuple] | None:
    """:func:`expected_order` of drawn items (lines, stack parts, grouped bars): the labels listed in the plot
    settings first; with a scenario among several levels, by scenario first."""
    if levels == [SCENARIO]:
        return expected_order(rule, items, levels)
    if SCENARIO in levels:
        order = sorted(range(len(levels)), key=lambda i: levels[i] != SCENARIO)
        found = expected_order(rule, [tuple(t[i] for i in order) for t in items], [levels[i] for i in order])
        back = [order.index(i) for i in range(len(levels))]
        return None if found is None else [tuple(t[i] for i in back) for t in found]
    keys = {item: rule.listed(item) for item in items}
    named = [i for i in items if keys[i] is not None]
    # The listed items by their setting; items on one place of it (a flow kind, not each entity) by the rule.
    head: list[tuple] = []
    for place in sorted({keys[i] for i in named}):
        tied = [i for i in named if keys[i] == place]
        head += expected_order(rule, tied, levels) or tied
    rest = [i for i in items if keys[i] is None]
    expected = head + (expected_order(rule, rest, levels) or rest)
    return None if expected == items else expected


def check_plan(form: PlanForm, rule: PlotRule) -> list[dict]:
    """The places where the drawn order of *form* is not the rule's: ``{plan, axis, subplot, levels, drawn,
    expected}``, *axis* being ``rows``, ``subplots``, ``groups`` (the outer level of a bar's label), ``series`` or
    ``legend``."""
    info = form.info
    out: list[dict] = []

    def note(axis: str, where, levels: list[str], drawn: list[tuple], expected: list[tuple] | None) -> None:
        if expected is not None:
            out.append({"plan": form.name, "axis": axis, "subplot": where, "levels": list(levels),
                        "drawn": [list(t) for t in dict.fromkeys(drawn)], "expected": [list(t) for t in expected]})

    unknown = [n for n in (*info["row_levels"], *info["series_levels"], *info["subplot_levels"])
               if n not in rule.classes]
    if unknown:
        raise KeyError(f"{form.name}: levels {unknown} are not levels of its result table ({sorted(rule.classes)})")

    if info["rows"] is not None:
        rows = [tuple(r) for r in info["rows"]]
        note("rows", None, info["row_levels"], rows, expected_order(rule, rows, info["row_levels"]))
    if info["subplot_levels"]:
        # a plan joined from several file members shows the subplots of one member after those of the other
        titles = info.get("batch_titles")
        for _, member in groupby(info["subplots"], key=lambda s: titles and titles[s["file"]]):
            subs = [tuple(s["sub"]) for s in member]
            note("subplots", None, info["subplot_levels"], subs,
                 expected_order(rule, subs, info["subplot_levels"], rule.subplot_order))
    n_outer = len(info["meta"]["expand_axis_level_names"]) if info["chart_type"] == "bar" else 0
    outer_levels, item_levels = info["series_levels"][:n_outer], info["series_levels"][n_outer:]
    items_seen: dict[tuple, None] = {}
    for sub in info["subplots"]:
        if sub["rows"] is not None:
            rows = [tuple(r) for r in sub["rows"]]
            note("rows", sub["title"], info["row_levels"], rows, expected_order(rule, rows, info["row_levels"]))
        series = [tuple(s) for s in sub["series"]]
        if outer_levels:
            groups = [s[:n_outer] for s in series]
            note("groups", sub["title"], outer_levels, groups, expected_order(rule, groups, outer_levels))
        if item_levels:
            for _, same in groupby(series, key=lambda s: s[:n_outer]):
                items = [s[n_outer:] for s in same]
                items_seen.update(dict.fromkeys(items))
                note("series", sub["title"], item_levels, items, expected_items(rule, items, item_levels))
    if item_levels and info["legend"]:
        by_label = {_legend_label(info, item): item for item in items_seen}
        legend = [by_label[label] for label, _ in info["legend"] if label in by_label]
        note("legend", None, item_levels, legend, expected_items(rule, legend, item_levels))
    return out


def _legend_label(info: dict, item: tuple) -> str:
    if info["chart_type"] == "bar":
        return " | ".join(item)
    return item[0] if len(item) == 1 else str(item)


# ---------------------------------------------------------------------------
# The rule of a plot, from the settings and the result parquets
# ---------------------------------------------------------------------------

def result_table(path: Path) -> ResultTable:
    """The labels of the result parquet at *path*."""
    from flextool.lean_parquet import lean_parquet_layout, read_lean_parquet_wide

    layout = lean_parquet_layout(path)
    frame = read_lean_parquet_wide(path, keep=[], layout=layout)
    rows = list(zip(*([str(v) for v in frame[level].to_list()] for level in layout.idx), strict=True))
    keep = [i for i, n in enumerate(layout.col) if n != SCENARIO]
    columns = list(dict.fromkeys(tuple(key[i] for i in keep) for key in layout.columns))
    return ResultTable(list(layout.idx), rows, [layout.col[i] for i in keep], columns)


def level_classes(table: ResultTable, dimension_letters: str) -> dict[str, str]:
    """Level name -> class, from the first element of ``map_dimensions_for_plots`` (``dt_ee``; a comparison's has an
    ``s`` for the scenario before the column letters)."""
    row_letters, column_letters = dimension_letters.split("_")
    if len(column_letters) == len(table.column_levels) + 1:
        column_letters = column_letters[1:]
    pairs = [*zip(table.row_levels, row_letters, strict=True), *zip(table.column_levels, column_letters, strict=True)]
    out = {SCENARIO: SCENARIO, "sum": CATEGORY, "mean": CATEGORY}       # a collapsed axis has one label
    if not table.column_levels:
        out["level_0"] = CATEGORY                       # a table of one value column: the column has no level name
    for name, letter in pairs:
        out[name] = (TIME if name in _TIME_NAMES or letter in _TIME_LETTERS
                     else ENTITY if letter in _ENTITY_LETTERS else CATEGORY)
    return out


def _section(template: dict, *path: str) -> list[str]:
    """The labels a section of the plot settings lists, in file order (read here, not with the plot code's reader, so
    a plot code that ignores the section does not also blind the check)."""
    for name in path:
        template = template.get(name) or {}
    return [str(label) for label in template]


def listed_labels(template: dict, category: str | None, entity_class: str | None) -> Callable[[tuple], object]:
    """The key of a drawn item among the labels listed in the plot settings *template* (``None``: not listed).

    A flow of the composite category ``nodegroup_flows`` always has one: the band of its kind, then the place of its
    entity in the settings; the entities they do not list share the last place of the band."""
    from flextool.plot_outputs import color_template as ct

    if entity_class:
        place = {k.lower(): i for i, k in enumerate(_section(template, "entities", entity_class))}
        return lambda item: place.get(item[0].lower()) if len(item) == 1 else None
    if not category:
        return lambda item: None
    section = {k: i for i, k in enumerate(_section(template, "categories", category))}
    if not ct.is_composite_category(category):
        return lambda item: section.get(item[0]) if len(item) == 1 else None
    bands = {kind: i for i, kind in enumerate(ct._NODEGROUP_TYPE_ORDER)}

    def composite(item: tuple) -> tuple | None:
        if len(item) != 2:
            return None
        kind, name = item
        cls = ct._NODEGROUP_TYPE_TO_ENTITY_CLASS.get(kind)
        if cls is None:
            return bands.get(kind, len(bands)), section.get(f"{kind}_{name}", section.get(kind, len(section)))
        place = {k.lower(): i for i, k in enumerate(_section(template, "entities", cls))}
        return bands[kind], place.get(name.lower(), len(place))
    return composite


#: The sections of the plot settings that can list the labels of a level, by the level's name.
_SECTIONS = {
    "unit": ("unit",), "connection": ("connection",), "process": ("unit", "connection"),
    "node": ("node", "storage"), "source": ("node", "storage"), "sink": ("node", "storage"), "storage": ("storage",),
    "group": ("nodeGroup", "flowGroup"), "node_group": ("nodeGroup",), "nodeGroup": ("nodeGroup",),
    "flow_group": ("flowGroup",), "flowGroup": ("flowGroup",),
}


def level_settings(template: dict) -> dict[str, list[str]]:
    """The labels the plot settings *template* list for each level: its entity classes one after the other, and the
    scenarios."""
    out = {level: [label for section in sections for label in _section(template, "entities", section)]
           for level, sections in _SECTIONS.items()}
    out[SCENARIO] = _section(template, "scenarios")
    return {level: labels for level, labels in out.items() if labels}
