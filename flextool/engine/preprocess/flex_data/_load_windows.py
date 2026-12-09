"""Loaders of the time-window inputs of a sub-solve: the step clock, the roll's horizon and the carried window starts
(``model/_windows.py``, ``model/core/_storage_windows.py``)."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess import _provider_keys as K
from flextool.engine.preprocess.flex_data._readers import _provider_has, _provider_read

#: The columns of the carried window starts (``SolveHandoff.window_start_state``).
WINDOW_START_COLUMNS: tuple[str, ...] = ("kind", "entity", "period", "start", "value")
#: The columns of the carried realised window parts (``SolveHandoff.window_realized``).
WINDOW_REALIZED_COLUMNS: tuple[str, ...] = ("kind", "entity", "period", "start", "value", "hours", "limit")
#: The columns of the carried holding-time history (``SolveHandoff.holding_history``).
HOLDING_HISTORY_COLUMNS: tuple[str, ...] = ("node", "period", "start", "duration", "q_in", "q_out", "baseline")


def _load_step_clock(sd: Path, *, provider: "object | None" = None) -> pl.DataFrame | None:
    """``solve_data/step_clock`` as ``(d, t, hour, duration, calendar, piece_start, piece_end)`` (Utf8 keys, Float64
    values); None when the cascade wrote none (a FlexData built without the cascade)."""
    if not _provider_has(provider, K.SOLVE_DATA_STEP_CLOCK, sd / "step_clock.csv"):
        return None
    raw = _provider_read(provider, K.SOLVE_DATA_STEP_CLOCK, sd / "step_clock.csv")
    if raw.height == 0:
        return None
    return raw.select(pl.col("period").cast(pl.Utf8).alias("d"), pl.col("step").cast(pl.Utf8).alias("t"),
                      *(pl.col(c).cast(pl.Float64, strict=False)
                        for c in ("hour", "duration", "calendar", "piece_start", "piece_end")))


def _load_roll_closes(sd: Path, *, provider: "object | None" = None) -> bool:
    """Whether the sub-solve is a roll whose horizon holds the last step of its rolling solve instance
    (``solve_data/roll_closes``); False for every other sub-solve."""
    if not _provider_has(provider, K.SOLVE_DATA_ROLL_CLOSES, sd / "roll_closes.csv"):
        return False
    raw = _provider_read(provider, K.SOLVE_DATA_ROLL_CLOSES, sd / "roll_closes.csv")
    if raw.height == 0 or raw["value"][0] is None:
        return False
    value = raw["value"][0]
    return value if isinstance(value, bool) else str(value).strip().lower() in ("true", "1")


def _load_window_start_state(provider: "object | None") -> pl.DataFrame | None:
    """``handoff/window_start_state``: the carried state at the start of each window an earlier solve began
    (``(kind, entity, period, start, value)``, Utf8 keys, Float64 ``start`` and ``value``); None without one."""
    if provider is None:
        return None
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    raw = read_handoff_frame(provider, K.HANDOFF_WINDOW_START_STATE)
    if raw is None or raw.height == 0:
        return None
    return raw.select(*(pl.col(c).cast(pl.Utf8) for c in WINDOW_START_COLUMNS[:3]),
                      *(pl.col(c).cast(pl.Float64, strict=False) for c in WINDOW_START_COLUMNS[3:]))


def _load_window_realized(provider: "object | None") -> pl.DataFrame | None:
    """``handoff/window_realized``: the realised part of each window an earlier solve began (``(kind, entity, period,
    start, value, hours, limit)``, Utf8 keys, Float64 numbers); None without one."""
    if provider is None:
        return None
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    raw = read_handoff_frame(provider, K.HANDOFF_WINDOW_REALIZED)
    if raw is None or raw.height == 0:
        return None
    return raw.select(*(pl.col(c).cast(pl.Utf8) for c in WINDOW_REALIZED_COLUMNS[:3]),
                      *(pl.col(c).cast(pl.Float64, strict=False) for c in WINDOW_REALIZED_COLUMNS[3:]))


def _load_holding_history(provider: "object | None") -> pl.DataFrame | None:
    """``handoff/holding_history``: what entered and left each holding-time storage node in the realised steps of
    earlier solves (``(node, period, start, duration, q_in, q_out)``, Utf8 keys, Float64 hours and MWh); None
    without one."""
    if provider is None:
        return None
    from flextool.engine.preprocess._provider_translators import read_handoff_frame

    raw = read_handoff_frame(provider, K.HANDOFF_HOLDING_HISTORY)
    if raw is None or raw.height == 0:
        return None
    return raw.select(*(pl.col(c).cast(pl.Utf8) for c in HOLDING_HISTORY_COLUMNS[:2]),
                      *(pl.col(c).cast(pl.Float64, strict=False) for c in HOLDING_HISTORY_COLUMNS[2:]))
