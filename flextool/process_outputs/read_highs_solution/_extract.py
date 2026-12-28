"""Extraction of one :class:`VariableSpec` quantity from a solved LP (:func:`extract_variable`)
and its table (:func:`write_variable`).

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

import dataclasses
import functools
import logging
from pathlib import Path
from typing import Mapping, Sequence, TYPE_CHECKING

import numpy as np
import pandas as pd
import polars as pl


if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData
    from flextool.process_outputs.roll_store import RollBlock

from flextool.process_outputs._solve_tables import Cells
from flextool.process_outputs.read_highs_solution._index import (
    _empty_columns,
    _fan_labels,
    _invest_branch_periods,
    _load_canonical_d_order,
    _load_canonical_dt_order,
    _load_realized_invest_periods_list,
    _load_realized_list,
    _row_index_names,
)
from flextool.process_outputs.read_highs_solution._specs import (
    VariableSpec,
    _INV_SCALE_THE_OBJECTIVE,
    _resolve_inv_scale_the_objective,
)

_logger = logging.getLogger(__name__)


def empty_variable_frame(
    solve_name: str,
    col_names: Sequence[str],
    *,
    has_period: bool = True,
    has_time: bool = True,
    realized_dt: "list[tuple[str, str]] | set[tuple[str, str]] | None" = None,
    realized_p: "list[str] | set[str] | None" = None,
) -> pd.DataFrame:
    """Same-shape empty frame: full ``(solve, period[, time])`` row index, zero columns.

    Built so downstream pandas ops (``DataFrame.mul(axis=1, level=0)``)
    don't see a ``(0, 0)`` operand on one side and a populated row index
    on the other.  Construction is a single ``DataFrame`` call — no
    Python loops over rows.

    ``realized_dt`` / ``realized_p`` should be **ordered** (from
    :func:`_load_realized_list` / :func:`_load_realized_periods_list`)
    so the synthesised row order matches the canonical
    ``for {(d, t) in dt_realize_dispatch}`` iteration order.  A ``set``
    is accepted (for back-compat) but yields arbitrary iteration order
    — only safe when the caller doesn't need cross-reader row alignment.
    """
    row_index_names = _row_index_names(has_period=has_period, has_time=has_time)
    empty_cols = _empty_columns(col_names)

    if has_period and has_time and realized_dt is not None:
        rows = pd.MultiIndex.from_tuples(
            [(solve_name, d, t) for (d, t) in realized_dt],
            names=row_index_names,
        )
    elif has_period and not has_time and realized_p is not None:
        rows = pd.MultiIndex.from_tuples(
            [(solve_name, d) for d in realized_p],
            names=row_index_names,
        )
    elif not has_period:
        rows = pd.Index([solve_name], name=row_index_names[0])
    else:
        if len(row_index_names) == 1:
            rows = pd.Index([], name=row_index_names[0])
        else:
            rows = pd.MultiIndex.from_tuples([], names=row_index_names)

    return pd.DataFrame(index=rows, columns=empty_cols, dtype=float)


def _long_frame(sol: "Solution", name: str, source: str) -> "pl.DataFrame | None":
    """``(*index columns, value)`` (Utf8 keys) of the quantity ``source`` of the LP family ``name``, in LP order; None when
    the solve has none."""
    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool` must not load.
    from flextool.engine.output import _solution_frames as frames

    readers = {"col_value": frames.family_values, "col_dual": frames.family_reduced_costs,
               "row_dual": frames.family_duals}
    if source not in readers:
        raise ValueError(f"Unknown source '{source}' — expected one of 'col_value', 'col_dual', 'row_dual'")
    return readers[source](sol, name)


def variable_cells(
    sol: "Solution",
    name: str,
    col_names: Sequence[str],
    *,
    solve_name: str,
    has_time: bool = True,
    has_period: bool = True,
    source: str = "col_value",
    value_scale: float = 1.0,
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    trailing_col_names: Sequence[str] = (),
    flex_data: "FlexData | None" = None,
    provider: "object | None" = None,
    period_source: str = "dispatch",
    coarse_steps: "pl.DataFrame | None" = None,
) -> Cells:
    """Extract one quantity from a solved LP as the cells of a table over the realized rows.

    Parameters mirror :class:`VariableSpec` plus ``solve_name``.
    ``source`` selects the array of the Solution — ``"col_value"``,
    ``"col_dual"`` (the reduced costs) or ``"row_dual"``.  The index
    columns are taken by position: ``col_names``, the period, the time,
    ``trailing_col_names``.  ``value_scale`` is applied once per raw
    value (typically ``1e6`` for dual sources, to undo
    ``scale_the_objective``).

    ``realized_dispatch_csv`` filters (period, time) pairs for time-
    indexed quantities; ``realized_periods_csv`` filters periods for
    period-only quantities.  ``has_period=False`` means the quantity
    has no period index at all — row index collapses to just
    ``(solve,)`` (used for ``maxInvest_entity_total[e]``).

    The variables of coarse entities (``_coarse_flows.COARSE_VARS``: flows,
    units online, start-ups, shut-downs, reserves of coarse processes, the
    angles of coarse-angle nodes, the inertia / non-synchronous slacks of
    averaged group rows) have one LP column per coarse step; a level is
    copied to every fine step of the step, an event stays at its first fine
    step (:mod:`flextool.engine.output._coarse_flows`).  The coarse steps come
    from ``coarse_steps`` (``(key, d, b_first, t)``) or else from
    ``flex_data`` (the variable's own steps).

    Returns
    -------
    Cells
        Rows ``()`` / ``(period,)`` / ``(period, time)`` depending on the has_*
        flags, the keys of the columns in the order of the LP.  Missing
        combinations are 0.0.
    """
    n_rows_dims = (2 if has_time else 1) if has_period else 0
    # Full column-name tuple — leading cols (before period) + trailing
    # cols (after period/time).  Used for the column (Multi)Index and
    # for the empty-frame shape.
    full_col_names = _names(col_names, trailing_col_names)

    cells = _long_frame(sol, name, source)
    if cells is not None and cells.width - 1 != len(full_col_names) + n_rows_dims:
        if source != "row_dual":
            raise ValueError(f"{name} has the index ({', '.join(cells.columns[:-1])}); its output reads "
                             f"{len(full_col_names) + n_rows_dims} index columns: {', '.join(full_col_names)} and "
                             f"{n_rows_dims} for the period and the time")
        # A stochastic investment solve has some limits per scenario leaf (``minInvest_entity_total_path_*``): no output
        # holds those duals.
        _logger.warning("The duals of %s are left out of the results: %d index columns, not %d",
                        name, cells.width - 1, len(full_col_names) + n_rows_dims)
        cells = None

    # Canonical row order: read directly from a CSV that
    # iterates the same set the per-solve parameter CSVs do.  Building
    # the wide frame against this order from the get-go means no
    # post-hoc sort/reindex — both readers produce the exact same row
    # sequence because both ultimately come from the same
    # ``for {s, (d, t) in dt_realize_dispatch}`` iteration.
    if has_period and has_time:
        canonical_rows: list[tuple[str, ...]] | None = (
            _load_canonical_dt_order(solve_name, flex_data=flex_data)
        )
        # Fallback for callers whose ``flex_data.realized_dispatch`` is
        # absent this roll (e.g. a custom-writer call with no ``flex_data``,
        # or a unit test) — the provider-keyed frame at ``realized_dispatch_csv``.
        if canonical_rows is None and realized_dispatch_csv is not None:
            canonical_rows = _load_realized_list(
                realized_dispatch_csv, provider=provider,
            )
    elif has_period:
        canonical_d = _load_canonical_d_order(
            solve_name, flex_data=flex_data,
        )
        if period_source == "invest_dual":
            # The investment duals: the investment axis, except on a stochastic fan solve, which keeps the
            # dispatch axis (its forecast branch reduced costs; no 0 rows at the fan's period labels).
            period_source = "dispatch" if _fan_labels(flex_data) else "invest"
        if period_source in ("invest", "invest_branches"):
            # Investment-axis variables (``v_invest`` / ``v_divest``): a
            # roll that realizes DISPATCH but NO investment (the dispatch
            # children of a nested invest cascade) must emit NO rows.
            # Otherwise the densified column union (8e2de938 / a9058c66)
            # materialises a zero-valued ``(roll, dispatch_period)`` row
            # for every invest-eligible entity, and the ``drop_levels``
            # keep='last' dedup lets that trailing dispatch-roll zero
            # overwrite the invest step's real value for the shared period
            # (zeroing the ``invested`` breakdown in ``unit_capacity__d``).
            #
            # The discriminator is the roll's realized-INVEST set: when it
            # is empty this is a dispatch-only roll → emit nothing; when it
            # is non-empty (the invest-committing step, or a rolling-invest
            # solve) keep the FULL realized-dispatch period axis so periods
            # whose investment is legitimately 0 (e.g. y2020 p2025, no NEW
            # decision) still produce their zero row.  When no realized-
            # invest source is available at all (single-solve fixtures that
            # never emit the set), fall back to the dispatch axis unchanged.
            realized_invest = _load_realized_invest_periods_list(
                realized_periods_csv, provider=provider,
            )
            no_invest = realized_invest is not None and not realized_invest
            # A fan label holds no capacity-margin slack (its forecasts do): no label rows for invest_branches.
            labels = _fan_labels(flex_data) if realized_invest and period_source == "invest" else set()
            if no_invest:
                canonical_d = []
            elif labels or (realized_invest and canonical_d is not None):
                # Every realized-invest period gets its row, also one that is not on the solve's dispatch axis.
                # A stochastic fan solve: a period label of the fan has no dispatch but is where the solve
                # realizes its here-and-now investment (invest_solve_branching_method operations_only; no column
                # when the investments branch, so a 0 row); with a realized branch the realization dispatch solve holds the
                # dispatch of every period, so the stochastic solve has no dispatch axis and its pre-reveal
                # (real-named) investment period had no row (item 258).  Any other solve: its realized-invest
                # periods need not all be realized-dispatch periods (realized_invest_periods not within
                # realized_periods); those had no row either.  A non-fan solve with NO dispatch axis keeps the
                # solution-order fallback (None) -- the invest-only steps of a cascade rely on it.
                base = list(canonical_d or [])
                canonical_d = base + [p for p in realized_invest if p not in base]
            if period_source == "invest_branches" and realized_invest:
                # The forecast branch periods b ≠ d of the realized-invest periods d (period_branch_full): a
                # fan's planning slack has one value per forecast, and no dispatch axis holds them.  The output
                # tables keep them where the run realizes them (drop_levels._drop_unrealized_forecast_periods).
                branches = _invest_branch_periods(flex_data, realized_invest)
                if branches:
                    base = list(canonical_d or [])
                    canonical_d = base + [p for p in branches if p not in base]
        canonical_rows = [(d,) for d in canonical_d] if canonical_d is not None else None
    else:
        canonical_rows = [()]  # one row: just (solve,)

    # No cells: the rows without columns, so that a sum with a parameter table keeps its rows.
    if cells is None:
        return Cells(_levels(canonical_rows or [], n_rows_dims), [], [], np.zeros((0, len(canonical_rows or []))))

    # Index columns r0, r1 (the output's row: period, time) and c0, c1, ... (its column), in the order of the LP index.
    row_dims = [f"r{i}" for i in range(n_rows_dims)]
    col_dims = [f"c{i}" for i in range(len(full_col_names))]
    index = [*col_dims[:len(col_names)], *row_dims, *col_dims[len(col_names):]]
    # ``__first``: the position of the first cell of the same output column, so its distinct values are the columns in the
    # order of the LP, also those without a realized cell.  One lazy query: a small LP has many tables of a few cells.
    row_labels = [c for c, i in zip(cells.columns, index) if i in row_dims]
    col_labels = [c for c, i in zip(cells.columns, index) if i in col_dims]
    placed = cells.lazy().with_row_index("__first").select(
        *(pl.col(c).alias(i) for c, i in zip(cells.columns, index)), pl.col("value") * value_scale,
        pl.col("__first").first().over(col_labels))

    from flextool.engine.output import _coarse_flows

    steps = None
    if name in _coarse_flows.COARSE_VARS and has_period and has_time:
        steps = coarse_steps if coarse_steps is not None else _coarse_flows.coarse_steps(flex_data, name)
    if steps is not None and steps.height > 0:
        placed = _coarse_flows.expand_steps(placed.collect(), steps, mode=_coarse_flows.COARSE_VARS[name],
                                            p="c0", d="r0", t="r1").lazy()

    if canonical_rows is None:
        # No canonical source: the rows in the order of the LP, then those the coarse steps add.
        lp_rows = cells.select(pl.col(c).alias(r) for c, r in zip(row_labels, row_dims))
        canonical_rows = pl.concat([lp_rows, placed.select(row_dims).collect()]).unique(maintain_order=True).rows()

    if row_dims:
        position = {row: i for i, row in enumerate(canonical_rows)}
        rows = pl.LazyFrame([(*row, i) for row, i in position.items()],
                            schema={**dict.fromkeys(row_dims, pl.Utf8), "__row": pl.UInt32}, orient="row")
        # The inner join drops the cells of a row that is not in the output (e.g. a look-ahead step).  LP order is kept:
        # where a process and a storage node share a name, the table's one cell takes the last value, the storage's.
        realized = placed.join(rows, on=row_dims, how="inner", maintain_order="left").select("__row", "__first", "value")
    else:
        realized = placed.select("__first", "value", __row=pl.lit(0, dtype=pl.UInt32))
    firsts, realized = pl.collect_all([placed.select(pl.col("__first").unique().sort()), realized])
    first = firsts["__first"].to_numpy()
    matrix = np.zeros((len(first), len(canonical_rows)), dtype=float)
    matrix[np.searchsorted(first, realized["__first"].to_numpy()), realized["__row"].to_numpy()] = (
        realized["value"].to_numpy())
    # Normalise IEEE negative zeros to positive zero — HiGHS occasionally
    # returns ``-0.0`` for variables pinned at the lower bound, and pandas
    # ``assert_frame_equal`` distinguishes ``-0.0`` from ``0.0``.
    matrix += 0.0

    keys = list(zip(*(cells[c].gather(first).to_list() for c in col_labels)))
    return Cells(_levels(canonical_rows, n_rows_dims), keys, ["str"] * len(full_col_names), matrix)


def _levels(rows: Sequence[tuple], n: int) -> list[list]:
    """The *n* levels of *rows*, one list each."""
    return [list(level) for level in zip(*rows)] if rows else [[] for _ in range(n)]


def _names(col_names: Sequence[str], trailing_col_names: Sequence[str] = ()) -> tuple[str, ...]:
    """The names of the column levels: the index columns before the period and those after the time."""
    return (*col_names, *trailing_col_names)


def extract_variable(
    sol: "Solution",
    name: str,
    col_names: Sequence[str],
    *,
    solve_name: str,
    has_time: bool = True,
    has_period: bool = True,
    trailing_col_names: Sequence[str] = (),
    **options,
) -> pd.DataFrame:
    """:func:`variable_cells` (which takes *options*) as a wide DataFrame: row index ``(solve,)`` / ``(solve, period)`` /
    ``(solve, period, time)`` depending on the has_* flags, column MultiIndex for several names, a single-level ``Index``
    otherwise."""
    cells = variable_cells(sol, name, col_names, solve_name=solve_name, has_time=has_time, has_period=has_period,
                           trailing_col_names=trailing_col_names, **options)
    return _wide(cells, _names(col_names, trailing_col_names), solve_name, has_period=has_period, has_time=has_time)


def _wide(cells: Cells, col_names: tuple[str, ...], solve_name: str, *, has_period: bool, has_time: bool) -> pd.DataFrame:
    row_names = _row_index_names(has_period=has_period, has_time=has_time)
    solves = [solve_name] * cells.values.shape[1]
    rows = (pd.MultiIndex.from_arrays([solves, *cells.rows], names=row_names) if has_period
            else pd.Index(solves, name=row_names[0]))
    if not cells.keys:
        columns = _empty_columns(col_names)
    elif len(col_names) >= 2:
        columns = pd.MultiIndex.from_tuples(cells.keys, names=list(col_names))
    else:
        columns = pd.Index([key[0] for key in cells.keys], name=col_names[0])
    return pd.DataFrame(cells.values.T, index=rows, columns=columns, dtype=float)


def write_variable(
    sol: "Solution",
    spec: VariableSpec,
    *,
    solve_name: str,
    block: "RollBlock",
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
    realized_shares: "Mapping[tuple[str, str, str], float] | None" = None,
) -> None:
    """Extract the quantity described by *spec* and add it to *block* as ``spec.output_name or spec.name``."""
    output = spec.output_name or spec.name
    # When the spec uses ``_INV_SCALE_THE_OBJECTIVE`` as a
    # sentinel default (value_scale == 1e6, matching the legacy 1e-6
    # hardcoded objective scalar), substitute the live reciprocal of the
    # current solve's ``scale_the_objective``.  Specs with an explicit
    # non-sentinel ``value_scale`` (e.g. ``-1e6`` for node balance duals)
    # still honour that — see :func:`write_v_dual_node_balance`.
    effective_scale = spec.value_scale
    if spec.value_scale == _INV_SCALE_THE_OBJECTIVE:
        effective_scale = _resolve_inv_scale_the_objective(
            scale_the_objective=scale_the_objective,
        )
    names = _names(spec.col_names, spec.trailing_col_names)
    rows = _row_index_names(has_period=spec.has_period, has_time=spec.has_time)
    sources = [variable_cells(
        sol, source, spec.col_names,
        solve_name=solve_name,
        has_time=spec.has_time,
        has_period=spec.has_period,
        source=spec.source,
        value_scale=effective_scale,
        realized_dispatch_csv=realized_dispatch_csv,
        realized_periods_csv=realized_periods_csv,
        trailing_col_names=spec.trailing_col_names,
        flex_data=flex_data,
        provider=provider,
        period_source=spec.period_source,
    ) for source in spec.derived_from or (spec.name,)]
    # An output quantity that is the sum of several LP families (e.g. a two-tier slack): the sources have the same rows; a
    # column of only one of them is that one's.  The columns are in the order of their names, also when only one family has
    # rows in this solve.
    found = [cells for cells in sources if cells.keys] or sources[:1]
    if len(found) > 1:
        frames = [_wide(cells, names, solve_name, has_period=spec.has_period, has_time=spec.has_time) for cells in found]
        block.variable(output, functools.reduce(lambda a, b: a.add(b, fill_value=0.0), frames))
        return
    (cells,) = found
    if len(sources) > 1:
        order = sorted(range(len(cells.keys)), key=cells.keys.__getitem__)
        cells = dataclasses.replace(cells, keys=[cells.keys[i] for i in order], values=cells.values[order])
    if spec.realized_part and realized_shares is not None:
        cells.values *= _realized_part(cells, names, realized_shares)
    block.variable_cells(output, rows, names, cells)


def _realized_part(cells: Cells, names: tuple[str, ...], shares: "Mapping[tuple[str, str, str], float]") -> np.ndarray:
    """The solve's realized part of each purchase of *cells*, ``(commodity, node, ...)`` × period
    (``VariableSpec.realized_part``, ``shares`` keyed ``(commodity, node, period)``); 0 for one it realizes none of."""
    c, n = names.index("commodity"), names.index("node")
    return np.array([[shares.get((key[c], key[n], d), 0.0) for d in cells.rows[0]] for key in cells.keys]).reshape(
        cells.values.shape)
