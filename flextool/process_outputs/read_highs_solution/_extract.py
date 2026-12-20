"""Extraction of one :class:`VariableSpec` quantity from a solved HiGHS instance (:func:`extract_variable`),
its parquet (:func:`write_variable_parquet`) and the row-scaler un-scaling.

Part of :mod:`flextool.process_outputs.read_highs_solution` (see the package docstring).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping, Sequence, TYPE_CHECKING

import numpy as np
import pandas as pd

from flextool.lean_parquet import write_lean_parquet

if TYPE_CHECKING:
    import highspy

    from flextool.engine.preprocess.flex_data import FlexData

from flextool.process_outputs.read_highs_solution._index import (
    _empty_columns,
    _fan_labels,
    _invest_branch_periods,
    _load_canonical_d_order,
    _load_canonical_dt_order,
    _load_realized_invest_periods_list,
    _load_realized_list,
    _name_regex,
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


def handle_col_dual(h: "object", solution: "object | None" = None) -> "object":
    """The reduced costs of the solve on ``h``, in the model's own units.

    After an autoscale Layer-2 unscale, HiGHS's ``getSolution().col_dual``
    is in scaled coordinates (``setSolution`` recomputes it from the
    handle's scaled cost and matrix), so the unscale keeps the true values
    on the handle as ``_flextool_unscaled_col_dual`` (item 239).  They are
    used while the handle has not been solved again since (model status
    ``kNotset``, which ``setSolution`` leaves and a ``run`` replaces).
    ``solution`` is an already fetched ``h.getSolution()``.
    """
    sol = solution if solution is not None else h.getSolution()
    stashed = getattr(h, "_flextool_unscaled_col_dual", None)
    if stashed is not None:
        # Only the in-process HiGHS handle carries the stash (the unscale sets it there only).
        import highspy

        if h.getModelStatus() == highspy.HighsModelStatus.kNotset and len(stashed) == len(sol.col_dual):
            return stashed
    return sol.col_dual


def extract_variable(
    h: "highspy.Highs",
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
    col_names_cache: Sequence[str] | None = None,
    row_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
    col_dual: "object | None" = None,
    row_dual: "object | None" = None,
    period_source: str = "dispatch",
    coarse_steps: "object | None" = None,
) -> pd.DataFrame:
    """Extract one quantity from a solved HiGHS instance as a wide DataFrame.

    Parameters mirror :class:`VariableSpec` plus ``solve_name`` (tag
    inserted into the row MultiIndex — typically the current solve name).
    ``source`` selects which aligned array HiGHS exposes —
    ``"col_value"``, ``"col_dual"`` (both keyed by
    ``allVariableNames()``) or ``"row_dual"`` (keyed by
    ``getLp().row_names_``).  ``value_scale`` is applied once per raw
    value (typically ``1e6`` for dual sources, to undo
    ``scale_the_objective``).

    ``realized_dispatch_csv`` filters (period, time) pairs for time-
    indexed quantities; ``realized_periods_csv`` filters periods for
    period-only quantities.  ``has_period=False`` means the quantity
    has no period index at all — row index collapses to just
    ``(solve,)`` (used for ``co2_max_total[g]``).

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
    DataFrame
        Wide layout — row index ``(solve,)`` / ``(solve, period)`` /
        ``(solve, period, time)`` depending on the has_* flags.  Column
        MultiIndex when ``len(col_names) >= 2``, a single-level ``Index``
        otherwise.  Missing combinations are filled with 0.0.
    """
    # Cached arrays (hoisted out of the per-spec loop by
    # ``write_all_variables``) are used when provided; otherwise fall
    # back to fetching from the live HiGHS instance so the standalone /
    # single-spec code path keeps working unchanged.
    if source == "row_dual":
        # Constraint names are stored on the LP struct, not exposed via
        # a bulk getter on Highs itself — ``getLp().row_names_`` is the
        # fast path (no per-row Python call).
        names = row_names_cache if row_names_cache is not None else h.getLp().row_names_
        values = row_dual if row_dual is not None else h.getSolution().row_dual
    elif source == "col_dual":
        names = col_names_cache if col_names_cache is not None else h.allVariableNames()
        values = col_dual if col_dual is not None else handle_col_dual(h)
    elif source == "col_value":
        names = col_names_cache if col_names_cache is not None else h.allVariableNames()
        values = col_value if col_value is not None else h.getSolution().col_value
    else:
        raise ValueError(
            f"Unknown source '{source}' — expected one of "
            "'col_value', 'col_dual', 'row_dual'"
        )
    if len(names) != len(values):
        raise RuntimeError(
            f"HiGHS name / value length mismatch for '{name}' "
            f"(source={source}): {len(names)} names vs {len(values)} values"
        )

    prefix = f"{name}["
    pattern = _name_regex(name)
    trailing = (2 if has_time else 1) if has_period else 0
    n_trailing_cols = len(trailing_col_names)
    expected_arity = len(col_names) + trailing + n_trailing_cols
    row_index_names = _row_index_names(has_period=has_period, has_time=has_time)
    # Full column-name tuple — leading cols (before period) + trailing
    # cols (after period/time).  Used for the column (Multi)Index and
    # for the empty-frame shape.
    full_col_names: tuple[str, ...] = tuple(col_names) + tuple(trailing_col_names)

    # Canonical row order: read directly from a phase-1 printf CSV that
    # iterates the same set the per-solve parameter CSVs do.  Building
    # the wide frame against this order from the get-go means no
    # post-hoc sort/reindex — both readers produce the exact same row
    # sequence because both ultimately come from the same phase-1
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

    # Single pass over HiGHS: dict ``(d[, t], *col_vals) → value`` plus
    # first-appearance unique col_vals tracking.
    values_by_key: dict[tuple[str, ...], float] = {}
    seen_cols_set: set[tuple[str, ...]] = set()
    seen_cols: list[tuple[str, ...]] = []

    for item_name, val in zip(names, values):
        if not item_name.startswith(prefix):
            continue
        m = pattern.match(item_name)
        if not m:
            _logger.warning("Unrecognised %s name: %s", name, item_name)
            continue
        # GLPSOL/MPS quoting: any symbolic name containing a colon (e.g.
        # ISO 8601 timestamps like ``2050-01-01T00:00:00``) is wrapped in
        # single quotes when written to the .mps and HiGHS preserves
        # those quotes verbatim in ``allVariableNames()``.  The canonical
        # row order (read from ``solve_data/p_step_duration.csv``) has
        # bare timestamps, so without stripping here every time-indexed
        # row_key would silently miss the canonical lookup at line ~773
        # and the resulting parquet would be filled with zeros.
        parts = [p.strip("'") for p in m.group(1).split(",")]
        if len(parts) != expected_arity:
            _logger.warning(
                "Unexpected %s arity (%d, expected %d): %s",
                name, len(parts), expected_arity, item_name,
            )
            continue
        col_end = len(col_names)
        leading_col_vals = tuple(parts[:col_end])
        if has_period and has_time:
            row_key: tuple[str, ...] = (parts[col_end], parts[col_end + 1])
            row_len = 2
        elif has_period:
            row_key = (parts[col_end],)
            row_len = 1
        else:
            row_key = ()
            row_len = 0
        trailing_start = col_end + row_len
        trailing_col_vals = tuple(
            parts[trailing_start:trailing_start + n_trailing_cols]
        )
        col_vals = leading_col_vals + trailing_col_vals
        if col_vals not in seen_cols_set:
            seen_cols.append(col_vals)
            seen_cols_set.add(col_vals)
        values_by_key[row_key + col_vals] = float(val) * value_scale

    # Imported here: flextool.engine pulls in polar_high and its solver backends, which `import flextool`
    # must not load.
    from flextool.engine.output import _coarse_flows

    if name in _coarse_flows.COARSE_VARS and has_period and has_time:
        steps = coarse_steps if coarse_steps is not None else _coarse_flows.coarse_steps(flex_data, name)
        _coarse_flows.expand_value_keys(values_by_key, steps, mode=_coarse_flows.COARSE_VARS[name])

    # No variable values matched — produce the same N_rows × 0-cols
    # frame phase-3 CSV writers would have produced (with the canonical
    # row index), so downstream ``DataFrame.mul(axis=1, level=0)``
    # against a populated parameter frame doesn't get an empty operand.
    if not seen_cols:
        return empty_variable_frame(
            solve_name, full_col_names,
            has_period=has_period, has_time=has_time,
            realized_dt=canonical_rows if (has_period and has_time) else None,
            realized_p=(
                [r[0] for r in canonical_rows]
                if (has_period and not has_time and canonical_rows is not None)
                else None
            ),
        )

    # Build the wide matrix by canonical row × first-appearance col
    # position lookup.  Single dict iteration; the lookup itself is
    # O(1) per entry.
    n_cols_total = len(full_col_names)
    if canonical_rows is None:
        # Defensive: no canonical source available — fall back to
        # first-appearance row order from the HiGHS scan.
        seen_rows_set: set[tuple[str, ...]] = set()
        canonical_rows = []
        for k in values_by_key:
            row_key = k[: -n_cols_total] if n_cols_total else k
            if row_key not in seen_rows_set:
                canonical_rows.append(row_key)
                seen_rows_set.add(row_key)

    row_pos = {r: i for i, r in enumerate(canonical_rows)}
    col_pos = {c: j for j, c in enumerate(seen_cols)}
    matrix = np.zeros((len(canonical_rows), len(seen_cols)), dtype=float)
    for key, val in values_by_key.items():
        if n_cols_total:
            row_key = key[: -n_cols_total]
            col_key = key[-n_cols_total:]
        else:
            row_key = key
            col_key = ()
        i = row_pos.get(row_key)
        if i is None:
            continue  # row not in canonical (e.g. storage-reference timestep)
        matrix[i, col_pos[col_key]] = val
    # Normalise IEEE negative zeros to positive zero — HiGHS occasionally
    # returns ``-0.0`` for variables pinned at the lower bound, and pandas
    # ``assert_frame_equal`` distinguishes ``-0.0`` from ``0.0``.
    matrix += 0.0

    if n_cols_total >= 2:
        col_idx: pd.Index = pd.MultiIndex.from_tuples(
            seen_cols, names=list(full_col_names),
        )
    else:
        col_idx = pd.Index(
            [c[0] for c in seen_cols], name=full_col_names[0],
        )

    if not has_period:
        row_idx: pd.Index = pd.Index([solve_name], name=row_index_names[0])
    else:
        row_idx = pd.MultiIndex.from_tuples(
            [(solve_name, *r) for r in canonical_rows], names=row_index_names,
        )
    return pd.DataFrame(matrix, index=row_idx, columns=col_idx)


def write_variable_parquet(
    h: "highspy.Highs",
    spec: VariableSpec,
    *,
    solve_name: str,
    output_dir: Path | str,
    realized_dispatch_csv: Path | str | None = None,
    realized_periods_csv: Path | str | None = None,
    file_name: str | None = None,
    flex_data: "FlexData | None" = None,
    scale_the_objective: float | None = None,
    provider: "object | None" = None,
    col_names_cache: Sequence[str] | None = None,
    row_names_cache: Sequence[str] | None = None,
    col_value: "object | None" = None,
    col_dual: "object | None" = None,
    row_dual: "object | None" = None,
    realized_shares: "Mapping[tuple[str, str, str], float] | None" = None,
) -> Path:
    """Extract the quantity described by *spec* and write a per-solve parquet.

    File name defaults to ``{spec.output_name or spec.name}__{solve}.parquet``
    so parallel / rolling / nested solves don't collide.  Merging
    per-solve files into a single ``{output_name}.parquet`` is a cheap
    post-processing step (one ``pd.concat``).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Agent 12: when the spec uses ``_INV_SCALE_THE_OBJECTIVE`` as a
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
    # Multi-source fan-out: when the output quantity is the sum of two or
    # more HiGHS variables (e.g. two-tier slack), extract each source and
    # add them.  Per-source frames share the same index shape, so
    # ``DataFrame.add(fill_value=0.0)`` is safe and correct: columns that
    # appear only in one source contribute that source's value plus 0.
    if spec.derived_from:
        df: pd.DataFrame | None = None
        for src_name in spec.derived_from:
            src_df = extract_variable(
                h, src_name, spec.col_names,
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
                col_names_cache=col_names_cache,
                row_names_cache=row_names_cache,
                col_value=col_value,
                col_dual=col_dual,
                row_dual=row_dual,
                period_source=spec.period_source,
            )
            df = src_df if df is None else df.add(src_df, fill_value=0.0)
        assert df is not None  # guaranteed: derived_from is non-empty
    else:
        df = extract_variable(
            h, spec.name, spec.col_names,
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
            col_names_cache=col_names_cache,
            row_names_cache=row_names_cache,
            col_value=col_value,
            col_dual=col_dual,
            row_dual=row_dual,
            period_source=spec.period_source,
        )
    # Agent 9 — row-scaling un-scaling applied at the output boundary.
    # Item 163: the scaler comes from ``flex_data`` only (no work-folder CSV).
    if spec.unscale_by is not None:
        df = _apply_unscale(df, spec.unscale_by, solve_name, flex_data=flex_data)
    if spec.realized_part and realized_shares is not None and not df.empty:
        df = _realized_part(df, realized_shares)
    if file_name is None:
        file_name = f"{spec.output_name or spec.name}__{solve_name}.parquet"
    path = output_dir / file_name
    write_lean_parquet(df, path)
    _logger.debug(
        "Wrote %s for solve '%s' -> %s (shape %s)",
        spec.output_name or spec.name, solve_name, path, df.shape,
    )
    return path


def _realized_part(df: pd.DataFrame, shares: "Mapping[tuple[str, str, str], float]") -> pd.DataFrame:
    """The ``(solve, period)`` × ``(commodity, node, ...)`` cells of *df* times the solve's realized part of that
    purchase (``VariableSpec.realized_part``, ``shares`` keyed ``(commodity, node, period)``); 0 for one it realizes
    none of."""
    periods = [str(d) for d in df.index.get_level_values("period")]
    commodities = [str(c) for c in df.columns.get_level_values("commodity")]
    nodes = [str(n) for n in df.columns.get_level_values("node")]
    factor = np.array([[shares.get((c, n, d), 0.0) for c, n in zip(commodities, nodes)] for d in periods])
    return df * factor


# ---------------------------------------------------------------------------
# Row-scaler (Agent 9)
# ---------------------------------------------------------------------------


def _load_row_scaler(
    kind: str,
    solve_name: str,
    *,
    flex_data: "FlexData | None" = None,
) -> pd.DataFrame | None:
    """The sub-solve's ``p_{node,group}_capacity_for_scaling`` Param, from ``flex_data`` only.

    Phase G — prefers ``flex_data.p_{node,group}_capacity_for_scaling``
    Returns ``None`` when ``flex_data`` is absent or carries no such Param —
    callers then treat the scaler as 1 everywhere (no-op); this is every
    fresh run today (Mode A — the DB-level row scaling was removed).

    ``kind`` is ``"node"`` or ``"group"``.
    """
    if flex_data is None:
        return None
    attr = f"p_{kind}_capacity_for_scaling"
    param = getattr(flex_data, attr, None)
    if param is None:
        return None
    try:
        # Param frame: columns (entity, "d", "value").  Pivot to
        # wide ``(solve, period)``-row × entity-column shape used
        # downstream.  ``solve`` is the active solve_name.
        f = param.frame
        cols = f.columns
        # Drop value column from the pivot index set.
        if "value" not in cols:
            return None
        entity_col = cols[0]
        period_col = cols[1]
        wide = f.pivot(
            on=entity_col, index=period_col, values="value",
        )
        pdf = wide.to_pandas()
        pdf = pdf.set_index(period_col)
        pdf.index = pd.MultiIndex.from_tuples(
            [(str(solve_name), str(p)) for p in pdf.index],
            names=["solve", "period"],
        )
        pdf = pdf.apply(pd.to_numeric, errors="coerce")
        return pdf
    except Exception:  # noqa: BLE001
        return None


def _apply_unscale(
    df: pd.DataFrame,
    unscale_by: str,
    solve_name: str,
    *,
    flex_data: "FlexData | None" = None,
) -> pd.DataFrame:
    """Multiply *df* by the row scaler identified by *unscale_by*.

    Handles two scaler kinds, both sourced from ``flex_data`` (item 163 —
    no work-folder CSV):

    * ``"node_cap"`` — ``flex_data.p_node_capacity_for_scaling``, keyed
      by (period, node).  ``df`` row index is ``(solve, period[, time])``
      and columns are node names; we broadcast the period row of the
      scaler across the time dimension.
    * ``"group_cap"`` — ``flex_data.p_group_capacity_for_scaling``, keyed
      by (period, group).  Columns = group names.  Same
      period-broadcast for time-indexed frames; for the no-t case (only
      ``vq_capacity_margin`` today) the row index is just ``(solve,
      period)`` and the element-wise multiply aligns directly.

    A missing Param / unknown columns / Mode A (scaler = 1) all collapse to
    a safe no-op: rows without a matching scaler are unchanged.
    """
    if df.empty or df.shape[1] == 0:
        return df
    kind = {"node_cap": "node", "group_cap": "group"}.get(unscale_by)
    if kind is None:
        return df
    scaler = _load_row_scaler(kind, solve_name, flex_data=flex_data)
    if scaler is None or scaler.empty:
        return df

    # Re-key the scaler by period alone (drop the solve level — we already
    # filtered on solve_name).  Columns = entity.
    scaler_by_period = scaler.droplevel("solve") if "solve" in (scaler.index.names or []) else scaler

    # Build an aligned multiplier with the same shape as ``df``.
    # 1) Keep only columns of ``scaler_by_period`` that appear in ``df``.
    #    Data column name is the entity — for MultiIndex column frames
    #    the first level holds the entity name used in the CSV header.
    entity_level = 0  # col_names[0] by construction for unscaled slacks
    if isinstance(df.columns, pd.MultiIndex):
        entity_names = df.columns.get_level_values(entity_level).astype(str).tolist()
    else:
        entity_names = df.columns.astype(str).tolist()
    present = [e for e in entity_names if e in scaler_by_period.columns]
    if not present:
        return df

    # 2) For each row of ``df``, fetch the scaler row for that period.
    #    Rows whose period has no scaler row get multiplier = 1
    #    (no-op).  Time-indexed df: broadcast the same period row across
    #    all timesteps of that period.
    if isinstance(df.index, pd.MultiIndex) and "period" in (df.index.names or []):
        periods = df.index.get_level_values("period").astype(str)
    else:
        # Shouldn't happen for un-scaled slacks (all have period at least),
        # but guard for the no-period edge.
        return df

    # Construct the multiplier frame: same rows as df, columns = entity_names
    # order.  Use reindex on scaler_by_period to align columns → NaN for
    # missing entities → fill with 1 so they remain unchanged.
    mult = scaler_by_period.reindex(columns=entity_names).astype(float)
    mult = mult.reindex(periods.astype(str)).fillna(1.0)
    mult.index = df.index
    # Preserve the df column index (could be MultiIndex); numpy-level
    # multiply keeps the dtype and index.
    mult.columns = df.columns

    return df * mult
