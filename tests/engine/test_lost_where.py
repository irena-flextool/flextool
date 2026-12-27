"""The forms of a term that polar-high (up to 3.16.1) builds in the wrong rows, and what to write in their place.

Every test runs under the guard of ``tests/_support/lost_where.py`` (``tests/conftest.py`` installs it).  Here: it stops
each form, and the right ones give the coefficients derived by hand.  When FlexTool asks for a polar-high that builds
these forms right, the guard and this module can go.
"""
from __future__ import annotations

import ast
from pathlib import Path

import polars as pl
import pytest
from polar_high import Param, Problem, Sum, Var, Where

ENGINE = Path(__file__).resolve().parents[2] / "flextool" / "engine"
GRID = pl.DataFrame([(n, d, t) for n in ("a", "b") for d in ("d1", "d2") for t in ("t1", "t2")],
                    schema=["n", "d", "t"], orient="row")
HALF = Param(("n",), pl.DataFrame({"n": ["a", "b"], "value": [0.5, 0.5]}))
KEEP = Param(("n", "d", "t"), GRID.with_columns(value=pl.lit(0.9)))
FIRST = pl.DataFrame({"n": ["a"], "d": ["d1"], "t": ["t1"]})
BOTH = pl.DataFrame({"n": ["a", "a"], "d": ["d1", "d1"], "t": ["t1", "t2"]})


def _built(term, over: pl.DataFrame = GRID, dims: tuple = ("n", "d")) -> dict[str, float]:
    """``{row x column: coefficient}`` of the variable v (over *dims* of GRID) in the constraint c over *over*."""
    pb = Problem()
    pb.declare_dense_axes(("d", "t"))
    v = pb.add_var("v", dims, GRID.select(dims).unique(maintain_order=True))
    z = pb.add_var("z", tuple(over.columns), over)
    pb.add_cstr("c", over=over, sense="==", lhs_terms={"z": z, "start": term(v)}, rhs_terms={})
    m = pb.canonicalise()
    return {f"{m.row_names[m.row_idx[k]]} x {m.col_names[c]}": float(m.val[k]) for c in range(m.n_cols)
            if m.col_names[c].startswith("v[") for k in range(m.col_ptr[c], m.col_ptr[c + 1])}


@pytest.mark.parametrize("term, says", [
    (lambda v: Where(v * HALF, FIRST) * KEEP, r"multiplied in at .*test_lost_where\.py"),
    (lambda v: -(Where(v, FIRST) * KEEP * HALF), r"multiplied in at .*test_lost_where\.py"),
    (lambda v: Where(v * HALF, FIRST) / KEEP, r"multiplied in at .*test_lost_where\.py"),
    (lambda v: Where(Where(v * HALF, BOTH), pl.DataFrame({"t": ["t1"]})), "a Where filters on t"),
], ids=["product", "later factor", "division", "filter on an added dimension"])
def test_a_where_that_would_be_lost_is_stopped(term, says) -> None:
    with pytest.raises(AssertionError, match=f"term 'start' of constraint 'c' in the wrong rows: .*{says}"):
        _built(term)


def _one_column_per_period(v: Var) -> Var:
    """``v`` as a coarse process has it: every step of a period has the column of its first step."""
    first = v.frame.group_by("n", "d", maintain_order=True).agg(pl.col("col_id").first())
    return Var(v.name, v.dims, v.frame.drop("col_id").join(first, on=["n", "d"], maintain_order="left"))


def test_a_filter_after_a_sum_is_stopped_where_steps_share_a_column() -> None:
    """Each node is in both groups, only g1 is asked for: with a column per step polar-high keeps the filter, with a column
    per period it does not (from 100 rows on)."""
    groups = pl.DataFrame([(n, g) for n in ("a", "b") for g in ("g1", "g2")], schema=["n", "g"], orient="row")
    over = pl.DataFrame({"g": ["g1", "g2"]}).join(GRID.select("d", "t").unique(maintain_order=True), how="cross")

    def term(v):
        return Where(Sum(Where(v * HALF, groups), over=("n",)), pl.DataFrame({"g": ["g1"]}))

    own = _built(term, over=over, dims=("n", "d", "t"))
    assert {row.split(",")[0] for row in own} == {"c[g1"} and set(own.values()) == {0.5}
    with pytest.raises(AssertionError, match="a Where filters on g, which an earlier Where added"):
        _built(lambda v: term(_one_column_per_period(v)), over=over, dims=("n", "d", "t"))


def test_a_sum_over_a_dimension_of_the_constraint_is_stopped() -> None:
    with pytest.raises(AssertionError, match="summed over n, which the constraint has too"):
        _built(lambda v: Sum(v * HALF, over=("n",)), over=GRID.filter(pl.col("n") == "a"), dims=("n", "d", "t"))


def test_the_fix_usage_cap_sums_every_step(monkeypatch) -> None:
    """The one row of the engine that sums over its own ``t`` (``lost_where.SUMMED_OVER_THEIR_OWN``): v · 0.5 · Δt of both
    steps of d1 stands in the row at the last one, with polar-high's rebuild for large models on (it starts at 100 rows)."""
    monkeypatch.setenv("POLAR_HIGH_BLOCK_COO_MIN_DENSE", "1")
    hours = Param(("d", "t"), GRID.select("d", "t").unique(maintain_order=True).with_columns(value=pl.lit(2.0)))
    pb = Problem()
    pb.declare_dense_axes(("d", "t"))
    v = pb.add_var("v", ("n", "d", "t"), GRID)
    pb.add_cstr("node_storage_usage_fix_le", over=BOTH.filter(pl.col("t") == "t2").select("d", "t"), sense="<=",
                lhs_terms={"used": Sum(v * HALF * hours, over=("n", "t"))}, rhs_terms={})
    m = pb.canonicalise()
    assert {m.col_names[c]: m.val[k] for c in range(m.n_cols) for k in range(m.col_ptr[c], m.col_ptr[c + 1])} == {
        f"v[{n},d1,{t}]": 1.0 for n in ("a", "b") for t in ("t1", "t2")}


@pytest.mark.parametrize("term, coefficient", [
    (lambda v: Sum(Where(v * HALF, FIRST), over=()) * KEEP, 0.45),
    (lambda v: Where(v * HALF * KEEP, FIRST), 0.45),
    (lambda v: Where(v * HALF, FIRST), 0.5),
], ids=["sum over nothing", "param inside", "no later param"])
def test_the_forms_that_keep_the_rows(term, coefficient) -> None:
    assert _built(term) == {"c[a,d1,t1] x v[a,d1]": pytest.approx(coefficient)}


def test_no_sum_of_the_engine_takes_a_where_frame() -> None:
    """``Sum(expr, over, where=frame)`` loses the frame; the engine filters with ``Where`` inside the ``Sum``."""
    found = [f"{path.relative_to(ENGINE)}:{node.lineno}" for path in sorted(ENGINE.rglob("*.py"))
             for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Sum"
             and (len(node.args) > 2 or any(k.arg == "where" for k in node.keywords))]
    assert found == []
