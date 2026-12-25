"""Pictures and figure descriptions of ``tools/plot_snapshot.py``."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _colors(ax) -> list[str]:
    """The colours of the lines, bars and areas of *ax*, each once, in drawing order."""
    from matplotlib.colors import to_hex

    drawn = [*(line.get_color() for line in ax.lines), *(patch.get_facecolor() for patch in ax.patches),
             *(color for area in ax.collections for color in area.get_facecolor())]
    return list(dict.fromkeys(to_hex(color, keep_alpha=True) for color in drawn))


def describe_figure(figure) -> dict:
    """What a drawn figure shows, as text and numbers: its size and, per subplot, the title, axis labels, limits, tick
    labels, legend, colours and the number of drawn shapes.  Says why two pictures differ; the pixels decide whether they do."""
    axes = []
    for ax in figure.axes:
        legend = ax.get_legend()
        axes.append({
            "title": ax.get_title(), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(),
            "xlim": [float(v) for v in ax.get_xlim()], "ylim": [float(v) for v in ax.get_ylim()],
            "xticks": [t.get_text() for t in ax.get_xticklabels()], "yticks": [t.get_text() for t in ax.get_yticklabels()],
            "legend": [t.get_text() for t in legend.get_texts()] if legend is not None else None,
            "shapes": len(ax.lines) + len(ax.patches) + len(ax.collections), "colors": _colors(ax),
        })
    title = figure.get_suptitle() if hasattr(figure, "get_suptitle") else ""
    return {"title": title, "size": [float(v) for v in figure.get_size_inches()], "subplots": axes}


def figure_reasons(a: dict, b: dict) -> list[str]:
    """The kinds of difference between two figure descriptions, coarsest first; empty: the same description."""
    out = []
    if len(a["subplots"]) != len(b["subplots"]):
        return [f"number of subplots ({len(a['subplots'])} != {len(b['subplots'])})"]
    if a["title"] != b["title"]:
        out.append("title")
    if not np.allclose(a["size"], b["size"], rtol=0, atol=1e-9):
        out.append("figure size")
    names = {"title": "subplot titles", "xlabel": "x axis label", "ylabel": "y axis label", "legend": "legend entries",
             "shapes": "number of drawn shapes", "xlim": "axis limits", "ylim": "axis limits", "xticks": "tick labels",
             "yticks": "tick labels", "colors": "colours"}
    for field, name in names.items():
        pairs = [(x[field], y[field]) for x, y in zip(a["subplots"], b["subplots"], strict=True)]
        if field == "legend" and any(x != y and sorted(x or []) == sorted(y or []) for x, y in pairs):
            out.append("legend order")
            pairs = [(sorted(x or []), sorted(y or [])) for x, y in pairs]
        if name not in out and any(x != y for x, y in pairs):
            out.append(name)
    return out


def read_pixels(path: Path) -> np.ndarray:
    """The RGBA pixels of a PNG as 8-bit integers."""
    from matplotlib.image import imread

    return np.rint(imread(path) * 255).astype(np.uint8)


def diff_pngs(a: Path, b: Path, diff: Path | None = None) -> str:
    """"" for two pictures with the same pixels, else what differs; the differing pixels go to the picture *diff* (red
    on a faded copy of *b*; both sizes are padded to the larger one)."""
    if a.read_bytes() == b.read_bytes():
        return ""
    pa, pb = read_pixels(a), read_pixels(b)
    if pa.shape == pb.shape and np.array_equal(pa, pb):
        return ""                                       # the files differ only in their text chunks
    height, width = max(pa.shape[0], pb.shape[0]), max(pa.shape[1], pb.shape[1])

    def padded(p):
        out = np.full((height, width, 4), 255, dtype=np.uint8)
        out[:p.shape[0], :p.shape[1]] = p
        return out

    qa, qb = padded(pa), padded(pb)
    off = (qa != qb).any(axis=2)
    if diff is not None:
        from matplotlib.image import imsave

        shown = (255 - (255 - qb.astype(int)) // 4).astype(np.uint8)
        shown[off] = (220, 0, 0, 255)
        shown[..., 3] = 255
        diff.parent.mkdir(parents=True, exist_ok=True)
        imsave(diff, shown)
    if pa.shape != pb.shape:
        return f"size {pa.shape[1]}x{pa.shape[0]} != {pb.shape[1]}x{pb.shape[0]}"
    rows, cols = np.nonzero(off)
    return (f"{len(rows)} pixels differ in x {cols.min()}..{cols.max()}, y {rows.min()}..{rows.max()} "
            f"of {width}x{height}")
