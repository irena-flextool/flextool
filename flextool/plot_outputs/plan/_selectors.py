"""Row / column selectors of a plan's subplots: encoded by the planners, decoded when a figure is built
(and when ``load_plot_plan`` backfills y-ranges)."""

from __future__ import annotations

import pandas as pd


# ---------------------------------------------------------------------------
#  _select_bar_rows / _select_time_columns
# ---------------------------------------------------------------------------

def _select_bar_rows(df: pd.DataFrame, selector: list) -> pd.DataFrame:
    """Select rows from a bar DataFrame using the stored index labels."""
    if not selector:
        return df
    # Reconstruct tuples for MultiIndex row selection
    if isinstance(df.index, pd.MultiIndex):
        idx_labels = [tuple(s) if isinstance(s, list) else s for s in selector]
        mask = df.index.isin(idx_labels)
        return df.loc[mask]
    # Unwrap single-element lists that originate from a single-level MultiIndex
    # encoded via _encode_row_selector then JSON-roundtripped.
    flat_sel = [s[0] if isinstance(s, list) and len(s) == 1 else s for s in selector]
    return df.loc[df.index.isin(flat_sel)]


def _select_time_columns(df: pd.DataFrame, selector: list) -> pd.DataFrame:
    """Select columns from a time-series DataFrame using stored column labels."""
    if selector is None or len(selector) == 0:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        col_tuples = [tuple(c) if isinstance(c, list) else c for c in selector]
        try:
            mask = df.columns.isin(col_tuples)
        except (AssertionError, ValueError):
            # MultiIndex nlevels mismatch — fall back to string matching
            col_strs = {str(c) for c in col_tuples}
            mask = pd.array([str(c) in col_strs for c in df.columns], dtype=bool)
        if mask.any():
            return df.loc[:, mask]
        # Fallback: try matching as strings
        col_strs = [str(c) for c in col_tuples]
        str_cols = [str(c) for c in df.columns]
        mask2 = pd.Index(str_cols).isin(col_strs)
        if mask2.any():
            return df.loc[:, mask2]
        return df  # no match at all — return full DataFrame rather than empty
    # Non-MultiIndex columns: unwrap single-element lists from JSON round-trip
    flat_sel = []
    for s in selector:
        if isinstance(s, list):
            flat_sel.append(s[0] if len(s) == 1 else tuple(s))
        else:
            flat_sel.append(s)
    valid = [s for s in flat_sel if s in df.columns]
    return df[valid] if valid else df



# ---------------------------------------------------------------------------
#  _encode_column_selector / _encode_row_selector
# ---------------------------------------------------------------------------

def _encode_column_selector(
    df_sub: pd.DataFrame,
    df_full: pd.DataFrame,
    sub_levels: list[int] | None = None,
    sub_value=None,
) -> list:
    """Encode columns of df_sub as a JSON-serializable selector list.

    The selector must be usable with ``df_full.columns.isin(...)`` at
    reconstruction time. ``_extract_subplot_data`` applies ``xs`` to
    df_full, which drops the sub-levels, so df_sub's column tuples are
    NARROWER than df_full's. When *sub_levels* and *sub_value* are
    provided, we reinsert the sub values at the correct level positions
    so the stored selector matches df_full's full-width tuples.
    """
    if not isinstance(df_full.columns, pd.MultiIndex):
        return df_sub.columns.tolist()
    if not sub_levels or sub_value is None:
        # Nothing was dropped (or caller didn't ask) — df_sub already
        # matches df_full's level count.
        return [list(c) if isinstance(c, tuple) else [c] for c in df_sub.columns]
    sub_vals = sub_value if isinstance(sub_value, tuple) else (sub_value,)
    if len(sub_vals) != len(sub_levels):
        # Mismatch — best effort, fall back to reduced form.
        return [list(c) if isinstance(c, tuple) else [c] for c in df_sub.columns]
    sub_positions = dict(zip(sub_levels, sub_vals))
    full_width = df_full.columns.nlevels
    result: list[list] = []
    for c in df_sub.columns:
        reduced = list(c) if isinstance(c, tuple) else [c]
        full: list = [None] * full_width
        for lvl, val in sub_positions.items():
            if 0 <= lvl < full_width:
                full[lvl] = val
        r_iter = iter(reduced)
        for i in range(full_width):
            if full[i] is None:
                try:
                    full[i] = next(r_iter)
                except StopIteration:
                    break
        result.append(full)
    return result


def _encode_row_selector(df_sub: pd.DataFrame) -> list:
    """Encode the row index labels of df_sub for bar charts."""
    if isinstance(df_sub.index, pd.MultiIndex):
        return [list(idx) for idx in df_sub.index]
    return df_sub.index.tolist()
