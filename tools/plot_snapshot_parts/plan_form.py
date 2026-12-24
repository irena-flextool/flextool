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

plus one float matrix (rows x series, NaN = empty) per subplot.  Rows and series are in the order they are drawn;
labels are text.  A snapshot stores the forms its own checkout's reader made (``<name>.json`` and ``<name>.npz``), so a
compare never reads the plan files of another version.
"""
from __future__ import annotations

import json
import math
from collections import Counter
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


def load_form(folder: Path, stem: str) -> PlanForm:
    info = json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))
    with np.load(folder / f"{stem}.npz") as z:
        return PlanForm(info, [z[f"s{i}"] for i in range(len(info["subplots"]))])


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def close(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b or abs(a - b) <= RTOL * max(abs(a), abs(b))


def diff_tree(a, b, where: str = "") -> list[str]:
    """The differences of two JSON trees: floats within :data:`RTOL`, everything else exact."""
    number = (int, float)
    if isinstance(a, number) and isinstance(b, number) and not isinstance(a, bool) and not isinstance(b, bool):
        return [] if (a == b if isinstance(a, int) and isinstance(b, int) else close(a, b)) else [
            f"{where}: {a!r} != {b!r}"]
    if type(a) is not type(b):
        return [f"{where}: {_short(a)} != {_short(b)}"]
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
    """The positions where two equally shaped matrices differ (empty against a number included)."""
    empty_a, empty_b = np.isnan(a), np.isnan(b)
    with np.errstate(invalid="ignore"):
        off = (a != b) & ~(np.abs(a - b) <= RTOL * np.maximum(np.abs(a), np.abs(b)))
    return np.argwhere((empty_a != empty_b) | (off & ~empty_a & ~empty_b))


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


def same_content(a: PlanForm, b: PlanForm) -> bool:
    """Whether the plans draw the same cells under the same titles, whatever the order of rows, series, subplots and
    legend and whatever the palette: the difference is one of order only.  Subplots split by item count (``x_1``,
    ``x_2``) and the files are not told apart, since a new order moves items between them."""
    def cells(form: PlanForm) -> Counter:
        out: Counter = Counter()
        for i, sub in enumerate(form.info["subplots"]):
            rows = [tuple(r) for r in form.rows_of(i)]
            seen: Counter = Counter()
            keys = []
            for row in rows:                    # a timeline-gap row repeats the label before it
                keys.append((row, seen[row]))
                seen[row] += 1
            for c, series in enumerate(sub["series"]):
                for r, v in enumerate(form.values[i][:, c]):
                    out[tuple(sub["sub"]), keys[r], tuple(series), "" if np.isnan(v) else float(f"{v:.11e}")] += 1
        return out
    return (sorted(x[0] for x in a.info["legend"]) == sorted(x[0] for x in b.info["legend"])
            and all(a.info[k] == b.info[k] for k in ("chart_type", "title", "row_levels", "series_levels"))
            and cells(a) == cells(b))
