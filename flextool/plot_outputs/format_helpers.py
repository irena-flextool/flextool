"""Value formatting and filename utilities for plot_outputs."""
from __future__ import annotations

import csv
import logging
import math
import os
import re
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from decimal import Decimal, InvalidOperation
from matplotlib.ticker import Formatter, FuncFormatter

from flextool.lean_parquet import read_lean_parquet
from flextool.process_outputs._timeline_breaks import BREAK_LEVELS as _BREAK_LEVELS, empty_breaks
from flextool.safe_names import safe_file_component


# ── superscript digits for nice exponent display (single source) ──
_SUPERSCRIPTS = str.maketrans('0123456789-', '⁰¹²³⁴⁵⁶⁷⁸⁹⁻')


def _sig_figs_fmt(x, pos, n: int = 5) -> str:
    """Format x with n significant figures, plain notation, no trailing zeros."""
    if x == 0:
        return '0'
    try:
        d = Decimal(str(x))
        rounded = d.quantize(Decimal(10) ** (d.adjusted() - n + 1))
        result = f'{rounded:f}'
        if '.' in result:
            result = result.rstrip('0').rstrip('.')
        return result
    except (InvalidOperation, ValueError):
        return str(x)


class DynamicFormatter(Formatter):
    """Value-axis formatter that adapts to the data range.

    Determines precision from the maximum tick value (2 significant digits):
    - max >= 1,000: commas, no decimals  (e.g. "1,200,000")
    - max >= 10:    no decimals           (e.g. "45")
    - max >= 1:     1 decimal             (e.g. "4.7")
    - max >= 0.1:   2 decimals            (e.g. "0.46")
    - smaller:      more decimals as needed

    Switches to engineering notation (exponent multiple of 3) when
    |max value| > 990,000,000  (e.g. "1.5e9").
    """

    # ── superscript digits for nice exponent display ──
    # Alias to the module-level single source so tick formatting and the
    # value-label formatter share one table.
    _SUPERSCRIPTS = _SUPERSCRIPTS

    def format_ticks(self, values):
        if len(values) == 0:
            return []

        finite = [v for v in values if math.isfinite(v)]
        if not finite:
            return [str(v) for v in values]

        max_abs = max(abs(v) for v in finite)
        if max_abs == 0:
            return ['0' for _ in values]

        # Engineering notation for very large values
        if max_abs > 990_000_000:
            return self._eng_format(values, max_abs)

        # Number of decimals: show ~2 significant digits
        # decimals = max(0, 1 - floor(log10(max_abs)))
        log_max = math.floor(math.log10(max_abs))
        decimals = max(0, 1 - log_max)

        # Commas for thousands and above
        if max_abs >= 1_000:
            fmt_spec = f',.{decimals}f'
        else:
            fmt_spec = f'.{decimals}f'

        return [format(v, fmt_spec) for v in values]

    def _eng_format(self, values, max_abs):
        """Format with engineering notation (exponent as multiple of 3)."""
        exp = 3 * (math.floor(math.log10(max_abs)) // 3)
        divisor = 10 ** exp

        # Determine decimals for the divided values (2 sig digits)
        max_divided = max_abs / divisor
        log_div = math.floor(math.log10(max_divided)) if max_divided > 0 else 0
        decimals = max(0, 1 - log_div)

        fmt_spec = f',.{decimals}f' if max_divided >= 1_000 else f'.{decimals}f'
        exp_str = str(exp).translate(self._SUPERSCRIPTS)

        result = []
        for v in values:
            if not math.isfinite(v):
                result.append(str(v))
            elif v == 0:
                result.append('0')
            else:
                divided = v / divisor
                formatted = format(divided, fmt_spec)
                result.append(f'{formatted}×10{exp_str}')
        return result

    def __call__(self, x, pos=None):
        """Fallback for individual tick formatting (cursor display, width estimates)."""
        if not math.isfinite(x):
            return str(x)
        if x == 0:
            return '0'
        max_abs = abs(x)
        if max_abs > 990_000_000:
            exp = 3 * (math.floor(math.log10(max_abs)) // 3)
            divisor = 10 ** exp
            divided = x / divisor
            log_div = math.floor(math.log10(abs(divided))) if divided != 0 else 0
            dec = max(0, 1 - log_div)
            exp_str = str(exp).translate(self._SUPERSCRIPTS)
            return f'{format(divided, f".{dec}f")}×10{exp_str}'
        log_max = math.floor(math.log10(max_abs))
        decimals = max(0, 1 - log_max)
        if max_abs >= 1_000:
            return format(x, f',.{decimals}f')
        return format(x, f'.{decimals}f')


# Module-level instance reused only to delegate the small-value (< 1e6)
# comma-formatting path of format_value_label, so small value labels render
# exactly as the dynamic tick path would. This does NOT affect tick labels.
_VALUE_LABEL_DELEGATE = DynamicFormatter()


def format_value_label(x) -> str:
    """Format a bar value label (the ``'dynamic'`` value-label path only).

    For ``abs(x) >= 1_000_000`` produce compact engineering notation in the
    ×10⁶ / ×10⁹ / ×10¹² style with 5 significant figures on the mantissa
    (trailing zeros and a trailing '.' stripped), e.g. ``16_701_871`` →
    ``"16.701×10⁶"``. Below 1e6 (and for non-finite / zero values) delegate
    to the existing dynamic comma formatting so small labels are unchanged.

    Note: this is for *value labels on bars only*. Axis tick labels keep going
    through DynamicFormatter / _get_value_formatter and must not call this.
    """
    if not math.isfinite(x) or x == 0:
        return _VALUE_LABEL_DELEGATE(x, None)
    abs_x = abs(x)
    if abs_x < 1_000_000:
        return _VALUE_LABEL_DELEGATE(x, None)

    # Engineering exponent (multiple of 3); for abs_x >= 1e6 this is >= 6.
    exp = 3 * (math.floor(math.log10(abs_x)) // 3)
    mantissa = x / 10 ** exp
    # 5 significant figures: |mantissa| lies in [1, 1000).
    decimals = max(0, 4 - math.floor(math.log10(abs(mantissa))))
    mantissa_str = format(mantissa, f'.{decimals}f')
    if '.' in mantissa_str:
        mantissa_str = mantissa_str.rstrip('0').rstrip('.')
    exp_str = str(exp).translate(_SUPERSCRIPTS)
    return f'{mantissa_str}×10{exp_str}'


def _get_value_formatter(axis_tick_format, idx: int):
    """Return a tick formatter for subplot idx.

    axis_tick_format can be:
      None           → sig-figs FuncFormatter (default, 5 sig figs, plain notation)
      'dynamic'      → DynamicFormatter (adapts to data range)
      ',.0f'         → StrMethodFormatter applied to all subplots
      [',.0f', '.2%'] → per-subplot StrMethodFormatter; sig-figs default beyond list length
    The format spec is a standard Python format spec (without braces), e.g. ',.0f', '.2%'.
    """
    if axis_tick_format is None:
        return FuncFormatter(_sig_figs_fmt)
    if isinstance(axis_tick_format, str):
        spec = axis_tick_format
    elif isinstance(axis_tick_format, list):
        entry = axis_tick_format[idx] if idx < len(axis_tick_format) else None
        if entry is None:
            return FuncFormatter(_sig_figs_fmt)
        spec = entry
    else:
        return FuncFormatter(_sig_figs_fmt)
    if spec == 'dynamic':
        return DynamicFormatter()
    return SpecFormatter(str(spec))


class SpecFormatter(Formatter):
    """Value-axis formatter of a format spec (``axis_tick_format``, e.g. ``',.0f'``, ``'.0%'``).

    A spec with a fixed precision (``.<n>f`` / ``.<n>%``) gets more decimals where it would hide the values: ticks
    of different values that would read alike (``0``, ``0``, ``0`` for 0, 1e-6, 2e-6) get the fewest decimals that
    tell them apart, and a single nonzero value that would read as zero gets two significant digits.  Values the
    spec shows apart keep it unchanged.
    """

    _MAX_EXTRA_DECIMALS = 15

    def __init__(self, spec: str):
        self.spec = spec
        match = re.fullmatch(r'(.*\.)(\d+)([f%])', spec)
        self._parts = (match.group(1), int(match.group(2)), match.group(3)) if match else None

    def _format(self, x, decimals: int | None = None) -> str:
        spec = self.spec if decimals is None else f'{self._parts[0]}{decimals}{self._parts[2]}'
        try:
            return format(x, spec)
        except (ValueError, TypeError) as e:
            logging.error(f"axis_tick_format: cannot format value {x!r} with spec {spec!r}: {e}")
            return str(x)

    def __call__(self, x, pos=None) -> str:
        label = self._format(x)
        if self._parts is None or not isinstance(x, (int, float)) or not math.isfinite(x) or x == 0:
            return label
        base = self._parts[1]
        for decimals in range(base, base + self._MAX_EXTRA_DECIMALS + 1):
            label = self._format(x, decimals)
            digits = label.lstrip('-+ ').replace(',', '').replace('.', '').rstrip('%').lstrip('0')
            if len(digits) >= 2 or (digits and decimals == base):
                return label
        return label

    def format_ticks(self, values):
        labels = [self._format(v) for v in values]
        if self._parts is None:
            return labels
        finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
        distinct = len(set(finite))
        base = self._parts[1]
        decimals = base
        while (len({self._format(v, decimals) for v in finite}) < distinct
               and decimals < base + self._MAX_EXTRA_DECIMALS):
            decimals += 1
        if decimals == base:
            return labels
        return [self._format(v, decimals) for v in values]


def generate_split_filename(
    base_name: str,
    plot_dir: str,
    extension: str,
    file_idx: int | None = None,
    needs_split: bool = False,
    file_member: str | None = None,
) -> str:
    """Generate filename with appropriate suffix based on splitting needs.

    - No splitting: base_name.extension
    - With file_member only: base_name_member.extension
    - With splitting: base_name_01.extension, base_name_02.extension, ...
    - With both: base_name_member_01.extension, base_name_member_02.extension, ...

    File index uses leading zeros for numbers < 10 (e.g., _01, _02, ..., _09, _10).
    The name parts come from plot settings and the input data: a ``/``, ``\\``, ``:`` or control character in
    them becomes ``_`` (:func:`flextool.safe_names.safe_file_component`; ``:`` only on Windows), so the file stays
    in *plot_dir*.
    """
    name = safe_file_component(base_name)
    if file_member is not None:
        name = f'{name}_{safe_file_component(file_member)}'
    if not needs_split:
        return f'{plot_dir}/{name}.{extension}'
    else:
        idx_str = f'{file_idx:02d}'
        return f'{plot_dir}/{name}_{idx_str}.{extension}'


# ---------------------------------------------------------------------------
#  Timeline breaks
# ---------------------------------------------------------------------------

TIMELINE_BREAKS_FILE = 'timeline_breaks.parquet'
_PERIOD_NAMES = ('period', 'd')
_TIME_NAMES = ('time', 't')

logger = logging.getLogger(__name__)


def write_timeline_breaks(parquet_dir: str | os.PathLike, breaks: pd.MultiIndex) -> None:
    """Write the ``(period, time)`` break steps to ``<parquet_dir>/timeline_breaks.parquet``.

    Two Utf8 columns ``period`` and ``time``; written also when there are no breaks, so a replay knows the
    scenario has none.
    """
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table(
        {lv: pa.array([str(v) for v in breaks.get_level_values(lv)], type=pa.string()) for lv in _BREAK_LEVELS})
    table = table.replace_schema_metadata({b'flextool': json.dumps({}).encode()})
    pq.write_table(table, os.path.join(str(parquet_dir), TIMELINE_BREAKS_FILE))


def load_timeline_breaks(*parquet_dirs: str | os.PathLike) -> pd.MultiIndex:
    """The union of the ``(period, time)`` break steps in ``timeline_breaks.parquet`` of each directory.

    A missing file, or a file of an earlier format (without both a ``period`` and a ``time`` column), contributes
    no breaks: such results are drawn without gaps until the scenario is run again.  Returns an empty
    ``(period, time)`` index when nothing is found.
    """
    frames = []
    for d in parquet_dirs:
        path = os.path.join(str(d), TIMELINE_BREAKS_FILE)
        if not os.path.exists(path):
            continue
        try:
            df = read_lean_parquet(path)
        except Exception:  # noqa: BLE001
            logger.debug("Could not read timeline breaks %s", path, exc_info=True)
            continue
        if not set(_BREAK_LEVELS) <= set(df.columns):
            logger.debug("Timeline breaks %s are in an earlier format (no period and time columns); ignored", path)
            continue
        frames.append(df[_BREAK_LEVELS].astype(str))
    if not frames:
        return empty_breaks()
    out = pd.concat(frames, ignore_index=True).drop_duplicates()
    return pd.MultiIndex.from_frame(out, names=_BREAK_LEVELS)


def has_timeline_breaks(breaks: pd.MultiIndex | None) -> bool:
    """True when ``breaks`` holds at least one break step."""
    return breaks is not None and len(breaks) > 0


def _level_position(names, candidates: tuple[str, ...]) -> int | None:
    for i, name in enumerate(names):
        if name is not None and str(name).lower() in candidates:
            return i
    return None


def break_pairs(breaks: Iterable[tuple] | None) -> frozenset[tuple[str, str]]:
    """The ``(period, step)`` break steps of *breaks* (a break index, ``None`` for none) as text pairs."""
    return frozenset((str(d), str(t)) for d, t in breaks) if breaks is not None else frozenset()


def break_positions(
    breaks: Collection[tuple[str, str]], times: Sequence[str] | None, periods: Sequence[str] | None,
    shown_periods: Sequence[str] | None = None,
) -> np.ndarray:
    """The row positions at which one of the ``(period, step)`` pairs *breaks* starts a new line (sorted, never 0).

    *times* and *periods* are the step and the period of each row.  Rows without a step level (*times* ``None``) have
    no breaks.  Rows without a period level match on the step alone, within the periods their values belong to
    (*shown_periods*: the period of the file, or those of a subplot or line per period).  That applies only when these
    periods share one set of break steps (when the periods are not known, when the breaks are all in one period);
    otherwise there are no breaks, since the rows are shared.
    """
    none = np.empty(0, dtype=np.intp)
    if not breaks:
        return none
    if times is None:
        logger.debug("Timeline breaks not applied: the rows have no time level")
        return none
    if periods is not None:
        found = [pair in breaks for pair in zip(periods, times, strict=True)]
    else:
        by_period: dict[str, set[str]] = {p: set() for p in shown_periods or ()}
        for d, t in breaks:
            if shown_periods is None or d in by_period:
                by_period.setdefault(d, set()).add(t)
        steps = next(iter(by_period.values()), set())
        if any(other != steps for other in by_period.values()) or (shown_periods is None and len(by_period) != 1):
            logger.debug("Timeline breaks not applied: periods %s on shared time rows", sorted(by_period))
            return none
        found = [t in steps for t in times]
    pos = np.flatnonzero(found)
    return pos[pos > 0]


def gap_rows_before(positions: np.ndarray, gap_rows: int, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """``(take, is gap)`` to put *gap_rows* gap rows before each of the *positions* of a table with *n_rows* rows: the
    row each new row is a copy of (a gap row: the row before the break) and whether it is a gap row."""
    at = np.repeat(positions, gap_rows)
    return (np.insert(np.arange(n_rows), at, np.repeat(positions - 1, gap_rows)),
            np.insert(np.zeros(n_rows, dtype=bool), at, True))


def _frame_break_positions(df: pd.DataFrame, breaks: pd.MultiIndex) -> np.ndarray:
    """:func:`break_positions` of the rows of a dispatch or ramp frame *df* (of one scenario, without a period among
    its columns)."""
    names = list(df.index.names)

    def labels(candidates: tuple[str, ...]) -> list[str] | None:
        level = _level_position(names, candidates)
        return None if level is None else [str(v) for v in df.index.get_level_values(level)]

    return break_positions(break_pairs(breaks), labels(_TIME_NAMES), labels(_PERIOD_NAMES))


def insert_timeline_breaks(df: pd.DataFrame, breaks: pd.MultiIndex | None, gap_rows: int = 3) -> pd.DataFrame:
    """The dispatch or ramp frame *df* with *gap_rows* empty (NaN) rows before each timeline break, so that the gap shows
    in the plot; the gap rows carry the index label of the row before them."""
    if not has_timeline_breaks(breaks) or df.empty:
        return df
    pos = _frame_break_positions(df, breaks)
    if len(pos) == 0:
        return df
    take, is_gap = gap_rows_before(pos, gap_rows, len(df))
    out = df.iloc[take]
    labels = out.index
    out = out.reset_index(drop=True).where(np.broadcast_to(~is_gap[:, None], out.shape))
    out.index = labels
    return out


# ---------------------------------------------------------------------------
#  Plotted data as CSV
# ---------------------------------------------------------------------------

class DrawnTable(NamedTuple):
    """The data drawn in one subplot: its *title*, the names of the row levels, a label tuple per row, the series names,
    and one list of values per series (``None`` / NaN = empty)."""

    title: str | None
    row_levels: list[str]
    rows: list[tuple]
    series: list[str]
    values: list[list]


def frame_table(title: str | None, frame: pd.DataFrame) -> DrawnTable:
    """The :class:`DrawnTable` of a pandas *frame* (bars, dispatch and ramp plots); the values of a column key are
    joined by ``" | "``."""
    multi = isinstance(frame.index, pd.MultiIndex)
    names = [str(n) if n is not None else f"level_{i}" if multi else "index" for i, n in enumerate(frame.index.names)]
    columns = ([" | ".join(str(v) for v in c) for c in frame.columns] if isinstance(frame.columns, pd.MultiIndex)
               else [str(c) for c in frame.columns])
    return DrawnTable(title, names, list(frame.index) if multi else [(v,) for v in frame.index], columns,
                      [frame.iloc[:, i].tolist() for i in range(frame.shape[1])])


def unique_series_names(columns: list[str], taken: set[str]) -> list[str]:
    """*columns* with each name that is already in *taken* (an index column, ``subplot``) or earlier in the list
    renamed to ``<name> (series)``, then ``<name> (series) 2``, ...; so the CSV header never repeats a name."""
    used = set(taken)
    out = []
    for name in columns:
        unique, n = name, 1
        while unique in used:
            unique = f'{name} (series)' if n == 1 else f'{name} (series) {n}'
            n += 1
        used.add(unique)
        out.append(unique)
    return out


def _is_empty(value) -> bool:
    return value is None or value != value


def _cell(value) -> str:
    if _is_empty(value):
        return ''
    return '%.8g' % value if isinstance(value, float) else str(value)


def plot_data_rows(batch: list[DrawnTable]) -> list[list[str]]:
    """The data drawn in one plot file as the rows of its CSV, the header first.

    Rows are the x axis (time steps or bar categories), columns the plotted series.  A leading ``subplot`` column names
    the subplot when the file has more than one; a series that a subplot does not have is empty there.  A series whose
    name is already an index column (an entity called ``time``) or ``subplot`` is written as ``<name> (series)``.  The gap
    rows of the timeline breaks (all empty, repeating the previous row's label) are dropped; a row that is empty in the
    data itself stays.  Empty cells stay empty.
    """
    lead = ['subplot'] if len(batch) > 1 else []
    index: dict[str, None] = dict.fromkeys(name for table in batch for name in table.row_levels)
    names = [unique_series_names(table.series, {*table.row_levels, *lead}) for table in batch]
    series = [name for name in dict.fromkeys(n for part in names for n in part) if name not in index]
    out = [[*lead, *index, *series]]
    for table, own in zip(batch, names, strict=True):
        at_level = {name: i for i, name in enumerate(table.row_levels)}
        values = dict(zip(own, table.values, strict=True))
        columns = [values.get(name) for name in series]
        seen: set[tuple] = set()
        for i, label in enumerate(table.rows):
            if label in seen and all(_is_empty(column[i]) for column in table.values):
                continue
            seen.add(label)
            out.append([*([table.title or ''] if lead else []),
                        *(_cell(label[at_level[name]]) if name in at_level else '' for name in index),
                        *('' if column is None else _cell(column[i]) for column in columns)])
    return out


def write_plot_data_csv(fig, image_path: str | os.PathLike) -> None:
    """Write the data drawn in *fig* next to its image file: same stem, ``.csv``.

    Builders store the :class:`DrawnTable` of each subplot as ``fig.flextool_plot_batch`` only when asked to keep the plot
    data; a figure without it writes nothing.  A failure is logged as a warning naming the file and does not stop the
    plotting.
    """
    batch = getattr(fig, 'flextool_plot_batch', None)
    if batch is None:
        return
    csv_path = Path(image_path).with_suffix('.csv')
    try:
        rows = plot_data_rows(batch)
        with open(csv_path, 'w', encoding='utf-8', newline='') as f:
            csv.writer(f, lineterminator=os.linesep).writerows(rows)
    except Exception as exc:  # an opt-in side output must never stop the plotting
        logger.warning("Plot data CSV %s not written: %s", csv_path, exc)
