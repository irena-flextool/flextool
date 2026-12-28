"""Views of a built polar_high Problem by name (rows, coefficients, bounds, the whole LP), and two LPs compared."""
from __future__ import annotations

import collections
import importlib.util
import sys
from pathlib import Path

FLEXTOOL_ROOT = Path(__file__).resolve().parents[2]


def row_terms(pb, family: str, prefix: str = "") -> dict[str, dict[str, float]]:
    """``{row name: {column name: coefficient}}`` of the rows ``family[prefix…``."""
    m = pb.canonicalise()
    out: dict[str, dict[str, float]] = collections.defaultdict(dict)
    rows = {i: nm for i, nm in enumerate(m.row_names) if nm.startswith(f"{family}[{prefix}")}
    for nm in rows.values():
        out[nm]
    for c in range(m.n_cols):
        for k in range(m.col_ptr[c], m.col_ptr[c + 1]):
            if m.row_idx[k] in rows:
                out[rows[m.row_idx[k]]][m.col_names[c]] = m.val[k]
    return dict(out)


def row_bounds(pb, family: str, prefix: str = "") -> dict[str, tuple[float, float]]:
    """``{row name: (lower, upper)}`` of the rows ``family[prefix…``."""
    m = pb.canonicalise()
    return {nm: (float(m.row_lb[i]), float(m.row_ub[i])) for i, nm in enumerate(m.row_names)
            if nm.startswith(f"{family}[{prefix}")}


def _canonical(model):
    """The canonical LP (before scaling) of a Problem, or of the one built from a FlexData or a step's FlexData."""
    from tests.engine._unit_db import build

    model = getattr(model, "flex_data", model)
    return (model if hasattr(model, "canonicalise") else build(model)).canonicalise()


def lp_by_name(model) -> tuple[dict, dict]:
    """``({row: [lb, ub, {col: coef}]}, {col: (lb, ub, obj)})`` of the LP of a Problem or a FlexData."""
    m = _canonical(model)
    rows = {nm: [float(m.row_lb[i]), float(m.row_ub[i]), {}] for i, nm in enumerate(m.row_names)}
    for c in range(m.n_cols):
        for k in range(m.col_ptr[c], m.col_ptr[c + 1]):
            rows[m.row_names[m.row_idx[k]]][2][m.col_names[c]] = float(m.val[k])
    cols = {m.col_names[c]: (float(m.col_lb[c]), float(m.col_ub[c]), float(m.col_obj[c])) for c in range(m.n_cols)}
    return rows, cols


#: What two LPs must have in common to be the same, order included.
_LP_FIELDS = ("row_names", "col_names", "col_ptr", "row_idx", "val", "row_lb", "row_ub", "sense_char", "col_obj",
              "col_lb", "col_ub", "col_int")


def assert_same_lp(a, b) -> None:
    """The LPs of two steps (or FlexData, or Problems) are the same: names, order, matrix, bounds, costs and integer
    columns."""
    a, b = _canonical(a), _canonical(b)
    for field in _LP_FIELDS:
        assert list(getattr(a, field)) == list(getattr(b, field)), f"{field} differs"


def part_of_lp(model, suffix: str) -> tuple[dict, dict, dict]:
    """The part of an LP (:func:`lp_by_name`, or a step / FlexData / Problem) that belongs to the entities whose names end
    with *suffix*, written ``*``: ``({column: {row: coefficient}}, {column: (lower, upper, cost)}, {row: (lower, upper)})``.
    The first has every term of the system's rows, also one on a column of another entity (under that column's own name,
    with the system's rows only); the second has the system's columns.

    Two entities, or systems of entities, that stand side by side in one model are the same model when their parts are
    equal: ``part_of_lp(step, "_a") == part_of_lp(step, "_b")``."""
    rows, cols = model if isinstance(model, tuple) else lp_by_name(model)

    def star(name: str) -> str | None:
        family, _, index = name.partition("[")
        parts = index.removesuffix("]").split(",")
        if not any(part.endswith(suffix) for part in parts):
            return None
        return f"{family}[{','.join(part.removesuffix(suffix) + '*' if part.endswith(suffix) else part for part in parts)}]"

    own = {name: starred for name in cols if (starred := star(name))}
    columns: dict = {starred: {} for starred in own.values()}
    for row, (_lower, _upper, terms) in rows.items():
        own_row = star(row)
        for col, value in terms.items():
            if col in own or own_row:
                columns.setdefault(own.get(col, col), {})[own_row or row] = value
    return (columns, {starred: cols[name] for name, starred in own.items()},
            {starred: (lower, upper) for row, (lower, upper, _terms) in rows.items() if (starred := star(row))})


def assert_same_part(model, a: str, b: str, *, rel: float | None = None) -> None:
    """:func:`part_of_lp` of the suffixes *a* and *b*, two different ones, is the same and not empty; with *rel*, its
    numbers to that relative tolerance."""
    import pytest

    assert a != b, f"{a!r} is compared with itself"
    lp = model if isinstance(model, tuple) else lp_by_name(model)
    for of_a, of_b in zip(part_of_lp(lp, a), part_of_lp(lp, b)):
        assert of_a and of_a.keys() == of_b.keys(), (a, b)
        for name, value in of_a.items():
            assert value == (of_b[name] if rel is None else pytest.approx(of_b[name], rel=rel)), (name, a, b)


def cost_of_part(step, suffix: str) -> float:
    """The cost in the solution of *step* of the entities whose names end with *suffix*: the objective coefficient times the
    value of every column that names one.  Systems side by side that share no entity add up to the objective."""
    import polars as pl

    columns, total = lp_by_name(step)[1], 0.0
    for var in step.solution._vars:
        for *names, value in step.solution.value(var).with_columns(pl.exclude("value").cast(pl.Utf8)).iter_rows():
            if value and any(name.endswith(suffix) for name in names):
                total += value * columns[f"{var}[{','.join(names)}]"][2]
    return total


def lp_snapshot():
    """``tools/lp_snapshot.py`` as a module (the MPS capture, the canonical LP diff and the patches of its fixtures)."""
    name = "_lp_snapshot_for_tests"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FLEXTOOL_ROOT / "tools" / "lp_snapshot.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def coef(terms: dict[str, float], prefix: str) -> float:
    """The one coefficient whose column name starts with ``prefix``."""
    hit = [v for c, v in terms.items() if c.startswith(prefix)]
    assert len(hit) == 1, (prefix, terms)
    return hit[0]


def step_of(row: str) -> tuple[str, str]:
    """``(d, t)`` — the last two indices of a row or column name."""
    inner = row[row.index("[") + 1:-1].split(",")
    return inner[-2], inner[-1]


def expand_divested_built(pb, terms: dict[str, float]) -> dict[str, float]:
    """``terms`` with each ``v_divested_built_{p,n}[e,d]`` (the model-built capacity retired so far that counts in
    d, one aggregate column) replaced by what its defining row ``divestedBuilt_{p,n}[e,d]`` sets it to, the
    retirement columns ``v_divest_built_{p,n}[e,c,d′]`` it sums: two rows that differ only in using the aggregate or
    its parts are the same constraint."""
    out: dict[str, float] = {}
    for col, value in terms.items():
        if not col.startswith("v_divested_built_"):
            out[col] = out.get(col, 0.0) + value
            continue
        axis = col[len("v_divested_built_")]
        key = col[col.index("["):]
        (row,) = row_terms(pb, f"divestedBuilt_{axis}", key[1:-1]).values()
        own = row[col]
        for part, coefficient in row.items():
            if part != col:
                out[part] = out.get(part, 0.0) - value * coefficient / own
    return out
