"""The periods of the run as a limit that is a total up to the end of a period counts them (``model._run_totals``): in which
order they come, and which part of the years behind each total is reached (``_period_reach`` tells it per period)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl

from flextool.engine.preprocess import _provider_keys as K


def solve_periods(provider) -> list[list[str]]:
    """The periods of each complete solve of the run, in the order of the solve (``solve_data/run_solve_periods``)."""
    if provider is None or not provider.has(K.SOLVE_DATA_RUN_SOLVE_PERIODS):
        return []
    out: dict[str, list[str]] = {}
    for solve, period in provider.get(K.SOLVE_DATA_RUN_SOLVE_PERIODS).select("solve", "period").iter_rows():
        out.setdefault(solve, []).append(period)
    return list(out.values())


def listed_periods(provider, commodity: str) -> list[str]:
    """The periods of the cumulative ladder of *commodity* in the order of its own map (the provider frame keeps it, the
    database reader sorts its rows); none for a ladder without periods."""
    ladder = provider.get("input/commodity_ladder_cumulative")
    periods = ladder.filter((pl.col("commodity") == commodity) & pl.col("period").is_not_null())["period"]
    return periods.unique(maintain_order=True).to_list()


def co2_totals_given(provider) -> dict[str, dict["str | None", float]]:
    """``{group: {period: co2_max_cumulative}}`` of the input, the period None for one number; a map keeps its own order (the
    input frames do, the database reader sorts its rows)."""
    out: dict[str, dict[str | None, float]] = {}
    for key, value, period in (("input/p_group", "p_group", None), ("input/pdt_group", "pt_group", "time")):
        if provider is None or not provider.has(key):
            continue
        rows = provider.get(key).filter(pl.col("groupParam") == "co2_max_cumulative")
        name = pl.lit(None, dtype=pl.Utf8) if period is None else pl.col(period).cast(pl.Utf8)
        for group, at, total in rows.select(pl.col("group").cast(pl.Utf8), at=name, total=pl.col(value).cast(pl.Float64)).iter_rows():
            out.setdefault(group, {})[at] = total
    return out


def stretch_shares(ends: Sequence[int], periods: Sequence[str], years: Mapping[str, float],
                   reached: Mapping[str, float]) -> list[float]:
    """``[F_j]`` for totals at the positions *ends* of *periods*: of the years between the total before it and itself, the
    part that is reached; 1 when there are none.  *reached*: per period (``_period_reach.share_reached``)."""
    out, start = [], 0
    for k in ends:
        stretch, start = periods[start:k + 1], k + 1
        length = sum(years[p] for p in stretch)
        out.append(sum(years[p] * reached[p] for p in stretch) / length if length > 0.0 else 1.0)
    return out
