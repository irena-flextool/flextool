"""The storage-independent form of a plot plan, its files and its comparison.

A form says what a plan draws, not how the plan stores it::

    {"result_key", "sub_config", "chart_type", "title",
     "row_levels": [level name, ...],
     "rows": [[label per level], ...] or null,          # the shared time axis; null: each subplot has its own rows
     "series_levels": [level name, ...],                # the levels a series is drawn by, outermost first
     "subplot_levels": [level name, ...],
     "subplots": [{"title", "file", "sub": [value per subplot level], "rows": null or [[label, ...], ...],
                   "series": [[value per series level], ...]}, ...],
     "legend": [[label, [r, g, b]], ...],               # in legend order
     "meta": {field: value}}

A subplot of a bar chart also has "color_label": the label that colours all its bars (on the level "color_bar_level" of
the meta), null when the bars have a colour each or the plot has no such level.  A plan the viewer joined from several file members also has "batch_titles", the title of each file.  To the info comes
one float matrix (rows x series, NaN = empty) per subplot.  Rows and series are in the order they are drawn;
labels are text.  A snapshot stores the forms its own checkout's reader made (``<name>.json`` and ``<name>.npz``), so a
compare never reads the plan files of another version.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Relative tolerance of plan floats (values and metadata); text, integers and empty cells are exact.
RTOL = 1e-12


@dataclass
class PlanForm:
    """One plan: the JSON part *info* (module text) and one matrix per subplot."""
    info: dict
    values: list[np.ndarray] = field(default_factory=list)

    @property
    def name(self) -> str:
        return f"{self.info['result_key']}__{self.info['sub_config']}"

    def rows_of(self, i: int) -> list:
        own = self.info["subplots"][i]["rows"]
        return self.info["rows"] if own is None else own


def save_form(form: PlanForm, folder: Path, stem: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.json").write_text(json.dumps(form.info, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(folder / f"{stem}.npz", **{f"s{i}": m for i, m in enumerate(form.values)})


def color_label(info: dict, i: int) -> str | None:
    """The "color_label" of subplot *i* of the bar chart *info* as its other parts tell it: its label on the subplot level,
    or the file member in the title of its file.  Raises for a level that is none of these."""
    level, sub = info["meta"]["color_bar_level"], info["subplots"][i]
    if level is None or level in (*info["row_levels"], *info["series_levels"]):
        return None
    if level in info["subplot_levels"]:
        return sub["sub"][info["subplot_levels"].index(level)]
    titles = info.get("batch_titles")
    title = titles[sub["file"]] if titles else info["title"]
    if " \u2014 " not in title:
        raise ValueError(f"{info['result_key']}__{info['sub_config']}: the colour level {level!r} is drawn nowhere")
    return title.rpartition(" \u2014 ")[2]


def load_form(folder: Path, stem: str) -> PlanForm:
    info = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
    if info["chart_type"] == "bar":
        for i, sub in enumerate(info["subplots"]):
            if "color_label" not in sub:            # a snapshot of an earlier tool
                sub["color_label"] = color_label(info, i)
    with np.load(folder / f"{stem}.npz") as z:
        return PlanForm(info, [z[f"s{i}"] for i in range(len(info["subplots"]))])


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def close(a: float, b: float) -> bool:
    """Equal within :data:`RTOL`; an infinite or empty (NaN) value only equals itself."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return a == b or math.isnan(a) and math.isnan(b)
    return abs(a - b) <= RTOL * max(abs(a), abs(b))


def diff_tree(a, b, where: str = "") -> list[str]:
    """The differences of two JSON trees: floats within :data:`RTOL`, everything else exact, the type included (an
    integer is not the float of the same value)."""
    if type(a) is not type(b):
        return [f"{where}: {_short(a)} != {_short(b)}"]
    if isinstance(a, float):
        return [] if close(a, b) else [f"{where}: {a!r} != {b!r}"]
    if isinstance(a, dict):
        out = [f"{where}.{k}: only in {'BASE' if k in a else 'NEW'}" for k in sorted(a.keys() ^ b.keys())]
        for k in a:
            if k in b:
                out += diff_tree(a[k], b[k], f"{where}.{k}" if where else str(k))
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{where}: {len(a)} items != {len(b)}: {_short(a)} != {_short(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in diff_tree(x, y, f"{where}[{i}]")]
    return [] if a == b else [f"{where}: {_short(a)} != {_short(b)}"]


def _short(value, limit: int = 160) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + "..."


def diff_values(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The positions where two equally shaped matrices differ: numbers within :data:`RTOL`, infinite and empty
    values exactly."""
    finite = np.isfinite(a) & np.isfinite(b)
    with np.errstate(invalid="ignore", over="ignore"):
        near = np.abs(a - b) <= RTOL * np.maximum(np.abs(a), np.abs(b))
    return np.argwhere(~np.where(finite, near, (a == b) | (np.isnan(a) & np.isnan(b))))


def diff_forms(a: PlanForm, b: PlanForm) -> list[str]:
    """What differs between plan *a* (BASE) and *b* (NEW), in the order drawn; empty: the same plan."""
    out = []
    for key in sorted(a.info.keys() | b.info.keys()):
        if key != "subplots":
            out += diff_tree(a.info.get(key), b.info.get(key), key)
    subs_a, subs_b = a.info["subplots"], b.info["subplots"]
    if len(subs_a) != len(subs_b):
        return [*out, f"subplots: {len(subs_a)} != {len(subs_b)}"]
    for i, (sa, sb) in enumerate(zip(subs_a, subs_b, strict=True)):
        at = f"subplot {i} ({sa['title']})"
        found = diff_tree(sa, sb, at)
        out += found
        ma, mb = a.values[i], b.values[i]
        if ma.shape != mb.shape:
            out.append(f"{at}: values {ma.shape} != {mb.shape}")
        elif len(cells := diff_values(ma, mb)):
            r, c = cells[0]
            label = " | ".join(a.rows_of(i)[r]) if r < len(a.rows_of(i)) else r
            out.append(f"{at}: {len(cells)} of {ma.size} values differ, first at row {label!r}, series "
                       f"{sa['series'][c]}: {ma[r, c]!r} != {mb[r, c]!r}")
    return out
