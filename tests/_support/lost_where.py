"""Fails a test whose model holds a term that polar-high before 3.16.2 built in other rows than it was written for.

polar-high 3.16.2, the oldest version that FlexTool accepts, builds these forms right.  The engine keeps to the forms that
were right before it too, so that its LP does not rest on that correction.

polar-high keeps a term as joined rows and as a recipe (the variable, its Params, the frames of ``Where``) and builds a
constraint from the recipe where it can.  In these forms the recipe lost a step before 3.16.2, without an error:

* **A Param over a dimension that a ``Where`` added.**  ``Where(var * share, rows) * factor``, with ``t`` in ``rows`` and
  ``factor`` only: with two or more Params in the term, it stands in every row that ``factor`` has.  That way a retired
  storage lost its start energy in every hour.  Write ``Sum(Where(var * share, rows), over=()) * factor``: a ``Sum`` takes
  the joined rows, also with nothing to sum.  Around the whole product a ``Sum`` is right too, and so is the objective.
* **A ``Where`` that filters on a dimension that an earlier ``Where`` added**: the filter is lost, or a column is not
  found.  After a ``Sum`` it is lost where several rows of the variable share a column (the flow and reserve of a coarse
  process), from 100 rows on: a reserve group counted its reserve twice.  Join the two frames first.
* **A ``Sum`` over a dimension that the constraint has too**: the columns of the labels without a row are missing (from
  100 rows on, where each row of the variable has a column of its own).  Give the variable's dimension another name.
* ``Sum(..., where=frame)``: the frame is lost (from 100 rows on).  It leaves no trace on the term, so
  ``tests/engine/test_lost_where.py`` looks for it in the source.

:func:`install` raises where such a term enters a constraint, for every model that the tests build (``tests/conftest.py``).
"""
from __future__ import annotations

import traceback
from pathlib import Path


#: Constraints with a term summed over a dimension of their own that is built right all the same.  The fix_usage cap has one
#: row per period, at its last step, and sums the flows of the period; each of its terms has the step duration, a Param
#: with every step, and polar-high takes the joined rows when such a Param has more steps than the rows.
SUMMED_OVER_THEIR_OWN = frozenset({"node_storage_usage_fix_le"})


class _WithoutItsWhere(list):
    """The Params of a term whose ``Where`` was applied by a product; ``site`` = where in the code."""

    site = ""


def _site() -> str:
    """``file:line`` of the product: the innermost frame outside polar-high and this module."""
    frames = [f for f in traceback.extract_stack() if f.filename != __file__ and "polar_high" not in Path(f.filename).parts]
    return f"{frames[-1].filename}:{frames[-1].lineno}" if frames else "?"


def _fault(term, name: str, over, dense: tuple) -> str:
    """What is wrong with *term* in the constraint *name* over the frame *over* (None: one row) of a problem with the dense
    axes *dense*; empty when nothing is."""
    from polar_high import engine

    params, summed = term.param_sources, term.sum_block_meta
    if summed is not None and (not dense or tuple(summed.var_source.dims[-len(dense):]) != dense):
        summed = None           # polar-high takes the joined rows
    own_columns = summed is not None and engine._sum_is_relabel(summed.var_source, summed.reduce_dims)
    if term.var_source is not None and isinstance(params, _WithoutItsWhere) and len(params) > 1:
        return (f"a Param over a dimension that its Where added is multiplied in at {params.site}; write "
                "Sum(Where(term, rows), over=()) * param")
    for recipe in (term, None if own_columns else summed):
        if recipe is None or recipe.where_frames is None or recipe.where_map_frames is None:
            continue
        added = set().union(*(dims for _frame, dims in recipe.where_map_frames))
        if filtered := sorted(added & {c for f in recipe.where_frames for c in f.collect_schema().names()}):
            return f"a Where filters on {', '.join(filtered)}, which an earlier Where added; join the two frames first"
    if own_columns and over is not None and name not in SUMMED_OVER_THEIR_OWN and (both := sorted(set(summed.reduce_dims) & set(over.columns))):
        return f"it is summed over {', '.join(both)}, which the constraint has too; give the variable's dimension another name"
    return ""


def install() -> None:
    """Wrap the products of ``polar_high.Expr`` and ``Problem.add_cstr`` (once per process)."""
    from polar_high import engine

    if getattr(engine.Expr.__mul__, "_marks_lost_where", False):
        return

    def marking(product):
        def wrapped(self, other):
            out = product(self, other)
            if out is NotImplemented or not isinstance(other, engine.Param):
                return out
            for old, new in zip(self.terms, out.terms, strict=True):
                if new.var_source is None or not isinstance(new.param_sources, list):
                    continue
                site = getattr(old.param_sources, "site", "")
                if old.where_map_frames is not None and new.where_map_frames is None:
                    site = _site()
                if site:
                    new.param_sources = _WithoutItsWhere(new.param_sources)
                    new.param_sources.site = site
            return out
        wrapped._marks_lost_where = True
        return wrapped

    engine.Expr.__mul__ = engine.Expr.__rmul__ = marking(engine.Expr.__mul__)
    engine.Expr.__truediv__ = marking(engine.Expr.__truediv__)
    add_cstr = engine.Problem.add_cstr

    def checked(self, name, *, over=None, sense, lhs_terms, rhs_terms=None):
        for key, expr in [*lhs_terms.items(), *(rhs_terms or {}).items()]:
            for term in getattr(expr, "terms", ()):
                if fault := _fault(term, name, over, tuple(self._dense_axes or ())):
                    raise AssertionError(f"polar-high before 3.16.2 built term '{key}' of constraint '{name}' in the wrong "
                                         f"rows: {fault} (tests/_support/lost_where.py).")
        return add_cstr(self, name, over=over, sense=sense, lhs_terms=lhs_terms, rhs_terms=rhs_terms)

    engine.Problem.add_cstr = checked
