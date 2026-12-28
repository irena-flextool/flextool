"""What kind of difference two plans, CSVs or figures have: their content, the palette, or only an order.

``compare`` fails on every difference; the kind only says what has to be explained.  Everything that is not an order is
listed on its own, also when the order changed too:

``CONTENT``
    A value, a label, a title, a setting, the split into files, or a colour that no other label had before.
``PALETTE``
    The labels swapped colours among themselves while the legend order changed: an unlisted label takes the next free
    colour of the palette, so a new order moves the colours.
``ORDER``
    The same things in another order, with the axes that changed (``rows``, ``subplots``, ``groups``, ``series``,
    ``legend``, ``files``): whether BASE's order findings expect it, and whether NEW still breaks the ordering rule there.
"""
from __future__ import annotations

import csv
import io
import re
from collections import Counter


from .plan_form import PlanForm, close, diff_tree

CONTENT, PALETTE, ORDER = "CONTENT", "PALETTE", "ORDER"


def _counted(labels) -> list[tuple]:
    """Each label with its occurrence number (a timeline-gap row repeats the label of the row before it)."""
    seen: Counter = Counter()
    out = []
    for label in map(tuple, labels):
        out.append((label, seen[label]))
        seen[label] += 1
    return out


def _subplot_keys(form: PlanForm) -> list[tuple]:
    return _counted([(*s["sub"], s["title"]) for s in form.info["subplots"]])


def _outer(info: dict) -> int:
    return len(info["meta"]["expand_axis_level_names"]) if info["chart_type"] == "bar" else 0


def _cells(form: PlanForm) -> dict[tuple, list[float]]:
    """Every value under its labels: (file title, subplot value, row, series).  The parts of a subplot split by item
    count share its value, since a new order moves items between them."""
    out: dict[tuple, list[float]] = {}
    batch_titles = form.info.get("batch_titles")
    for i, sub in enumerate(form.info["subplots"]):
        where = (batch_titles[sub["file"]] if batch_titles else None, *sub["sub"])
        rows = _counted(form.rows_of(i))
        for c, series in enumerate(sub["series"]):
            for row, value in zip(rows, form.values[i][:, c].tolist(), strict=True):
                out.setdefault((where, row, tuple(series)), []).append(value)
    return out


def _cell_differences(a: dict, b: dict, same) -> list[str]:
    only = [[k for k in x if k not in y] for x, y in ((a, b), (b, a))]
    off = [k for k in a if k in b and not (len(a[k]) == len(b[k]) and all(
        same(x, y) for x, y in zip(_sorted(a[k]), _sorted(b[k]), strict=True)))]
    out = [f"{len(keys)} cells only in {side}, first {keys[0]}" for side, keys in zip(("BASE", "NEW"), only, strict=True)
           if keys]
    if off:
        out.append(f"{len(off)} cells differ, first {off[0]}: {a[off[0]]} != {b[off[0]]}")
    return out


def _sorted(values: list) -> list:
    return values if len(values) == 1 else sorted(values, key=repr)


def form_content(a: PlanForm, b: PlanForm) -> list[str]:
    """What differs between two plans whatever the order of rows, subplots, series and legend.  Legend colours are
    left to :func:`form_palette`."""
    out = []
    for key in sorted((a.info.keys() | b.info.keys()) - {"rows", "subplots", "legend", "meta"}):
        out += diff_tree(a.info.get(key), b.info.get(key), key)
    metas = [{k: v for k, v in f.info["meta"].items() if k != "subplot_y_ranges"} for f in (a, b)]
    out += diff_tree(*metas, "meta")
    keys = [_subplot_keys(f) for f in (a, b)]
    if Counter(keys[0]) != Counter(keys[1]):
        lost, new = (sorted(k[0] for k in (Counter(x) - Counter(y))) for x, y in (keys, keys[::-1]))
        out.append(f"subplots (value, title): {lost} != {new}")
    paint = [{k: s.get("color_label") for k, s in zip(ks, f.info["subplots"], strict=True)}
             for f, ks in zip((a, b), keys, strict=True)]
    if off := [k for k in paint[0] if k in paint[1] and paint[0][k] != paint[1][k]]:
        out.append(f"label that colours the subplot {off[0][0]}: {paint[0][off[0]]} != {paint[1][off[0]]}")
    # The files are filled subplot by subplot: a new order leaves the number of subplots in each as it was.
    files = [[s["file"] for s in f.info["subplots"]] for f in (a, b)]
    if files[0] != files[1]:
        out.append(f"file of each subplot, in order: {files[0]} != {files[1]}")
    ranges = [f.info["meta"].get("subplot_y_ranges") or [] for f in (a, b)]
    if [len(r) for r in ranges] == [len(k) if r else 0 for k, r in zip(keys, ranges, strict=True)]:
        by_key = [dict(zip(k, r, strict=False)) for k, r in zip(keys, ranges, strict=True)]
        for key in [k for k in by_key[0] if k in by_key[1]]:
            out += diff_tree(by_key[0][key], by_key[1][key], f"y range of subplot {key[0]}")
        if bool(ranges[0]) != bool(ranges[1]):
            out.append(f"y ranges: {len(ranges[0])} != {len(ranges[1])}")
    else:
        out += diff_tree(*ranges, "meta.subplot_y_ranges")
    labels = [Counter(label for label, _ in f.info["legend"]) for f in (a, b)]
    if labels[0] != labels[1]:
        out.append(f"legend labels: {sorted((labels[0] - labels[1]).elements())} != "
                   f"{sorted((labels[1] - labels[0]).elements())}")
    return out + _cell_differences(_cells(a), _cells(b), close)


def form_palette(a: PlanForm, b: PlanForm) -> tuple[str, str] | None:
    """The kind and text of the colour changes of the labels both legends have; ``None`` without one."""
    maps = [{label: tuple(color) for label, color in f.info["legend"]} for f in (a, b)]
    moved = [k for k in maps[0] if k in maps[1] and maps[0][k] != maps[1][k]]
    if not moved:
        return None
    reordered = [k for k in maps[0] if k in maps[1]] != [k for k in maps[1] if k in maps[0]]
    swapped = reordered and Counter(maps[0].values()) == Counter(maps[1].values())
    k = moved[0]
    text = f"{len(moved)} labels have another colour, first {k!r}: {_hex(maps[0][k])} != {_hex(maps[1][k])}"
    if swapped:
        return PALETTE, f"{text} (the same colours, moved with the legend order)"
    return CONTENT, f"legend colours: {text} ({'not only moved' if reordered else 'the legend order is the same'})"


def _hex(color: tuple) -> str:
    return "#" + "".join(f"{round(255 * c):02x}" for c in color[:3])


def form_order(a: PlanForm, b: PlanForm) -> list[str]:
    """The axes whose order differs (names as in the order findings).  An item that moved to another part of a split
    subplot counts for its axis."""
    out = []
    keys = [_subplot_keys(f) for f in (a, b)]
    if keys[0] != keys[1]:
        out.append("subplots")
    at = {key: i for i, key in enumerate(keys[1])}
    pairs = [(i, at[key]) for i, key in enumerate(keys[0]) if key in at]
    if any(a.rows_of(i) != b.rows_of(j) for i, j in pairs):
        out.append("rows")
    n = _outer(a.info)
    series = [[[tuple(s) for s in f.info["subplots"][k]["series"]] for k in ks]
              for f, ks in zip((a, b), zip(*pairs, strict=True), strict=True)] if pairs else [[], []]
    if any(list(dict.fromkeys(s[:n] for s in x)) != list(dict.fromkeys(s[:n] for s in y))
           for x, y in zip(*series, strict=True)):
        out.append("groups")

    def items(drawn: list[tuple]) -> dict[tuple, list]:
        inner: dict[tuple, list] = {}
        for s in drawn:
            inner.setdefault(s[:n], []).append(s[n:])
        return inner
    if any(items(x) != items(y) for x, y in zip(*series, strict=True)):
        out.append("series")
    if [x[0] for x in a.info["legend"]] != [x[0] for x in b.info["legend"]]:
        out.append("legend")
    return out


def order_text(axes: list[str], expected: set[str], still: set[str]) -> str:
    """*axes* changed order; *expected* are the axes with a finding of the ordering rule in BASE, *still* in NEW."""
    text = f"{', '.join(axes)}"
    if rest := [x for x in axes if x not in expected]:
        text += f"; NOT in BASE's order findings: {', '.join(rest)}"
    if rest := [x for x in axes if x in still]:
        text += f"; still not in the order of the rule in NEW: {', '.join(rest)}"
    return text


def classify_forms(a: PlanForm, b: PlanForm, expected: set[str], still: set[str]) -> list[tuple[str, list[str]]]:
    """``(kind, differences)`` of two plans that differ, every kind on its own."""
    content = form_content(a, b)
    palette = form_palette(a, b)
    if palette and palette[0] == CONTENT:
        content.append(palette[1])
    axes = form_order(a, b)
    out = [(CONTENT, content)] if content else []
    if palette and palette[0] == PALETTE:
        out.append((PALETTE, [palette[1]]))
    if axes:
        out.append((ORDER, [order_text(axes, expected, still)]))
    return out


# ---------------------------------------------------------------------------
# The CSVs and figure descriptions of one plot (all its files together: a new order moves things between files)
# ---------------------------------------------------------------------------

def _plain_title(title: str) -> str:
    return re.sub(r" \(\d+/\d+\)$", "", title)


def _csv_cells(files: dict[str, bytes], figures: dict[str, dict], n_index: int, value_of: dict) -> tuple[dict, list]:
    """The cells of a plot's CSVs as text under their labels, and what is not as ``write_plot_data_csv`` writes it."""
    cells: dict[tuple, list[str]] = {}
    odd = []
    for name, data in files.items():
        figure = figures[name.removesuffix(".csv") + ".png"]
        rows = list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))
        again = io.StringIO()
        csv.writer(again, lineterminator="\n").writerows(rows)
        if again.getvalue().encode("utf-8") != data:
            odd.append(f"{name}: written differently (quotes, line ends)")
        header, *lines = rows or [[]]
        lead = int(header[:1] == ["subplot"] and len(figure["subplots"]) > 1)
        only_title = figure["subplots"][0]["title"] if figure["subplots"] else ""
        cells.setdefault(("index", *header[lead:lead + n_index]), []).append("")
        for line in lines:
            if len(line) != len(header):
                odd.append(f"{name}: a line of {len(line)} instead of {len(header)} cells: {line}")
                continue
            title = line[0] if lead else only_title
            where = _plain_title(figure["title"]), value_of.get(title, title)
            index = tuple(line[lead:lead + n_index])
            for column, text in zip(header[lead + n_index:], line[lead + n_index:], strict=True):
                # a cell of a series that another subplot of the file has is empty here
                if text or not lead:
                    cells.setdefault((where, index, column), []).append(text)
    return cells, odd


def classify_csvs(files: list[dict[str, bytes]], figures: list[dict], n_index: int, value_of: dict) -> str:
    """The verdict on a plot whose CSVs differ between BASE and NEW (*files* and *figures* of each)."""
    (a, odd_a), (b, odd_b) = (_csv_cells(f, g, n_index, value_of) for f, g in zip(files, figures, strict=True))
    out = [] if odd_a == odd_b else [f"{side} {x}" for side, odd in (("BASE", odd_a), ("NEW", odd_b)) for x in odd]
    for x in (a, b):
        for key in [k for k in x if k[0] == "index"]:
            x[key] = [""]                               # the row levels, not how many files have them
    out += _cell_differences(a, b, lambda x, y: x == y)
    return f"{CONTENT}: {'; '.join(out)}" if out else f"{ORDER}: the same cells under the same labels"


def _figure_parts(figures: list[dict], value_of: dict) -> tuple[dict, dict, set]:
    """Of a plot's figures: what belongs to a subplot (by its title), what belongs to the plot whatever subplot shows
    it (only the outer subplots have axis labels and a legend), and the colours of each subplot."""
    own: dict[tuple, list] = {}
    colors: dict[tuple, list] = {}
    plot = {"title": sorted({_plain_title(f["title"]) for f in figures}),
            "figure size": sorted(f["size"] for f in figures),
            "axis labels": sorted({s[k] for f in figures for s in f["subplots"] for k in ("xlabel", "ylabel")}),
            "legend entries": sorted({x for f in figures for s in f["subplots"] for x in s["legend"] or []})}
    for f in figures:
        for s in f["subplots"]:
            key = _plain_title(f["title"]), s["title"], value_of.get(s["title"])
            own.setdefault(key, []).append({"number of drawn shapes": s["shapes"], "axis limits": [s["xlim"], s["ylim"]],
                                            "tick labels": [sorted(s["xticks"]), sorted(s["yticks"])]})
            colors.setdefault(key, []).append(sorted(s["colors"]))
    return own, plot, colors


#: What ``figures.json`` does not say, for the verdicts that rest on it.
FIGURES_CANNOT_TELL = "lengths of bars, courses of lines and which label has which colour: see the plan and the CSV"


def classify_figures(a: list[dict], b: list[dict], value_of: dict) -> str:
    """The verdict on a plot whose PNGs differ, as far as the figure descriptions tell."""
    (own_a, plot_a, colors_a), (own_b, plot_b, colors_b) = (_figure_parts(f, value_of) for f in (a, b))
    content = [name for name in plot_a if plot_a[name] != plot_b[name]]
    if own_a.keys() != own_b.keys():
        content.append("subplot titles")
    for key in own_a.keys() & own_b.keys():
        pairs = list(zip(own_a[key], own_b[key], strict=False))
        content += [name for name in own_a[key][0] if any(x[name] != y[name] for x, y in pairs)]
    pooled = [{c for lists in colors.values() for x in lists for c in x} for colors in (colors_a, colors_b)]
    if pooled[0] != pooled[1]:
        content.append("colours")
    if not content and a == b:
        content.append("the drawing, with the same description")
    kinds = [f"{CONTENT}: {', '.join(dict.fromkeys(content))}"] if content else []
    if pooled[0] == pooled[1] and colors_a != colors_b:
        kinds.append(f"{PALETTE}: subplots swapped colours")
    if not kinds:
        kinds.append(ORDER)
    return f"{'; '.join(kinds)} (by figures.json, which does not tell the {FIGURES_CANNOT_TELL})"
