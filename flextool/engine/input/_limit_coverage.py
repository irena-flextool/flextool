"""Limits read through the parameter shapes (:mod:`flextool.engine.input._param_shapes`): a period map must cover
the periods of the solve (:class:`PeriodNeed`, :func:`require_period_coverage`), a time series every time step
(:func:`require_time_coverage`), and the values that mean "no limit" (``inf`` / ``-inf``,
:func:`no_limit_value`, :func:`check_limit_values`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._param_shapes import (
    _resolve_entity_dim_aliases,
    broadcast_to_period,
    broadcast_to_period_time,
)
from flextool.engine.input._solve_state import FlexToolConfigError

if TYPE_CHECKING:
    from flextool.engine.input._param_shapes import ResolvedShape


# ---------------------------------------------------------------------------
# Period coverage — a period map must give a value for every period of the solve
# ---------------------------------------------------------------------------

#: The periods a :class:`PeriodNeed` lists, by ``kind``: the noun of the error message and the closing rule.
_PERIOD_NEED_WORDING: dict[str, tuple[str, str]] = {
    "solve": ("period(s) {periods} used by {solve} (including look-ahead periods)",
              "every period of the solve, including its look-ahead periods"),
    "invest": ("investment period(s) {periods} of {solve}",
               "every investment period of the solve"),
    "online": ("period(s) {periods} in which investments of {solve} start to operate (construction lead time)",
               "every period in which an investment of the solve starts to operate"),
}


@dataclass(frozen=True)
class PeriodNeed:
    """The periods a limit's period map must cover in one solve (:func:`require_period_coverage`).

    * ``periods`` — one set for every entity, or ``{entity label: periods}`` when the periods differ per entity
      (an entity missing from the mapping needs none);
    * ``kind`` — what the periods are, for the error message: ``"solve"`` (every period of the solve, look-ahead
      included), ``"invest"`` (the investment periods) or ``"online"`` (the periods in which investments start
      to operate, with a construction lead time);
    * ``solve`` — the name of the active solve (a roll ``<solve>_roll_<n>`` is named as solve and roll), or
      ``None`` when not known.

    Falsy when no entity needs a period, which skips the check.
    """

    periods: "frozenset[str] | dict[str, frozenset[str]]"
    kind: str = "solve"
    solve: "str | None" = None

    def __post_init__(self) -> None:
        if self.kind not in _PERIOD_NEED_WORDING:
            raise ValueError(f"PeriodNeed.kind must be one of {sorted(_PERIOD_NEED_WORDING)}, not {self.kind!r}")

    def __bool__(self) -> bool:
        if isinstance(self.periods, dict):
            return any(self.periods.values())
        return bool(self.periods)

    def of(self, entity: str) -> "frozenset[str]":
        """The periods ``entity`` (an entity label) must cover."""
        if isinstance(self.periods, dict):
            return self.periods.get(entity, frozenset())
        return self.periods

    def solve_words(self) -> str:
        """``"solve 'a'"``, ``"solve 'a', roll 3"`` or ``"this solve"``."""
        return _solve_words(self.solve)


def _period_coverage_problems(
    resolved: ResolvedShape,
    out: "Param | None",
    entity_keys: "tuple[str, ...]",
    period_filter: pl.DataFrame,
    *,
    need: PeriodNeed,
    active: "set[str] | None",
) -> "list[tuple[str, list[str], list[str]]]":
    """``[(entity, missing periods, periods without a time step)]`` of the entities whose period map leaves out
    a needed period.

        need[k]    = { d ∈ period_filter.d : d ∈ need.of(k) }                  (period_filter order)
        mapped     = { k : resolved has a row of k with a non-null period } ∩ active
        stepped[k] = { d : a (period, time) map of k has a number in period d }
        have[k]    = { d : out[k, d(, t)] is not null and not NaN }
        lacking[k] = need[k] − have[k]                                          ∀ k ∈ mapped, lacking[k] ≠ ∅
        missing[k] = lacking[k] − stepped[k];  no_step[k] = lacking[k] ∩ stepped[k]

    ``no_step`` is a period a (period, time) map gives but none of whose time steps is in the solve.  A
    constant (a null-period row) applies to every period and is never checked.  ``out`` is the broadcast
    without the zero filter, so an authored 0 counts as a value.  Entity labels are the entity's dim values
    joined with ``", "`` (the bare name for a 0-dim class); ``active`` holds the same labels.
    """
    if resolved.frame is None or resolved.period_index_column is None:
        return []
    order = [str(d) for d in period_filter.get_column("d").cast(pl.Utf8).unique(maintain_order=True).to_list()]
    ent_cols = list(resolved.entity_dim_columns)
    label = pl.concat_str([pl.col(c).cast(pl.Utf8) for c in ent_cols], separator=", ").alias("__k")
    mapped = set(resolved.frame.filter(pl.col(resolved.period_index_column).is_not_null())
                 .select(label).get_column("__k").to_list())
    if active is not None:
        mapped &= set(active)
    mapped = {k for k in mapped if need.of(k)}
    if not mapped:
        return []
    # A period a (period, time) map gives with a number in it, but at none of the solve's time steps.
    stepped: dict[str, set[str]] = {}
    if resolved.time_index_column is not None and "value" in resolved.frame.columns:
        num = pl.col("value").cast(pl.Float64, strict=False)
        for k, d in (resolved.frame.filter(pl.col(resolved.period_index_column).is_not_null()
                                           & num.is_not_null() & num.is_not_nan())
                     .select(label, pl.col(resolved.period_index_column).cast(pl.Utf8).alias("__d"))
                     .iter_rows()):
            stepped.setdefault(k, set()).add(d)
    have: dict[str, set[str]] = {}
    if out is not None and "d" in out.dims:
        value = pl.col("value").cast(pl.Float64, strict=False)
        rows = (out.lazy
                .filter(value.is_not_null() & value.is_not_nan())
                .select(pl.concat_str([pl.col(c).cast(pl.Utf8) for c in entity_keys], separator=", ").alias("__k"),
                        pl.col("d").cast(pl.Utf8))
                .unique()
                .collect())
        for k, d in rows.iter_rows():
            have.setdefault(k, set()).add(d)
    problems = []
    for k in sorted(mapped):
        wanted = need.of(k)
        lacking = [d for d in order if d in wanted and d not in have.get(k, set())]
        if lacking:
            given = stepped.get(k, set())
            problems.append((k, [d for d in lacking if d not in given], [d for d in lacking if d in given]))
    return problems


def _raise_period_coverage(problems: "list[tuple[str, list[str], list[str]]]", *, entity_class: str,
                           parameter_name: str, need: PeriodNeed) -> None:
    """Raise one :class:`FlexToolConfigError` listing every entity of ``problems`` (no-op when empty).

    The message names the class, the entity, the parameter, the missing periods with what they are
    (``need.kind``) and the solve (and roll)."""
    if not problems:
        return
    noun, rule = _PERIOD_NEED_WORDING[need.kind]
    solve = need.solve_words()
    parts = []
    for k, missing, no_step in problems:
        what = []
        if missing:
            what.append("the period map has no value for " + noun.format(periods=", ".join(missing), solve=solve))
        if no_step:
            what.append(f"the period map gives period(s) {', '.join(no_step)} but none of their time steps is in "
                        f"{solve}")
        parts.append(f"{entity_class} '{k}', parameter '{parameter_name}': " + "; ".join(what))
    raise FlexToolConfigError(
        "; ".join(parts) + f". A period map must give a value for {rule} (a constant applies to all periods).")


def _drop_zero_rows(out: "Param | None") -> "Param | None":
    """``out`` without its rows of value 0 (None stays None)."""
    if out is None:
        return None
    return Param(out.dims, out.lazy.filter(pl.col("value") != 0.0))


# ---------------------------------------------------------------------------
# Limit values — ``inf`` is "no limit", a huge finite stand-in is warned about
# ---------------------------------------------------------------------------

#: A finite limit value at least this large in absolute value looks like a stand-in for "no limit" (e.g. 1e18): it
#: reaches the LP as a right-hand side and spoils the scaling, so the reader warns and suggests ``inf``.
HUGE_LIMIT_VALUE = 1e15

#: How many periods (or time steps) a limit-value message names.
_LIMIT_VALUES_SHOWN = 5


def no_limit_value(side: str) -> float:
    """The value that means "no limit": ``inf`` for an upper limit (``side = "upper"``), ``-inf`` for a lower one."""
    if side not in ("upper", "lower"):
        raise ValueError(f"limit side must be 'upper' or 'lower', not {side!r}")
    return float("inf") if side == "upper" else float("-inf")


def _limit_rows(out: "Param", entity_keys: "tuple[str, ...]", condition: pl.Expr) -> "dict[str, list[str]]":
    """``{entity label: [period(/time) labels]}`` of the rows of ``out`` where ``condition`` holds (on the Float64
    ``value``), in first-appearance order; the label is ``period``, ``period/time`` or ``time`` by the dims of
    ``out``, ``constant`` without either."""
    place = [c for c in ("d", "t") if c in out.dims]
    rows = (out.lazy
            .filter(condition)
            .select(pl.concat_str([pl.col(c).cast(pl.Utf8) for c in entity_keys], separator=", ").alias("__k"),
                    (pl.concat_str([pl.col(c).cast(pl.Utf8).fill_null("") for c in place], separator="/")
                     if place else pl.lit("constant")).alias("__at"),
                    pl.col("value").cast(pl.Float64).alias("__v"))
            .collect())
    found: dict[str, list[str]] = {}
    for k, at, v in rows.iter_rows():
        found.setdefault(k, []).append(f"{at.strip('/') or 'constant'} ({v:g})")
    return found


def check_limit_values(out: "Param | None", entity_keys: "tuple[str, ...]", *, entity_class: str,
                       parameter_name: str, side: str) -> None:
    """Refuse an infinite limit on the wrong side and warn about a huge finite one.

        v = out[k, d(, t)]                                       ∀ row of out
        raise FlexToolConfigError   if v = −inf and side = upper, or v = +inf and side = lower
        warn once per (entity_class, parameter_name, k)          if v is finite and |v| ≥ HUGE_LIMIT_VALUE

    ``inf`` on an upper limit (``-inf`` on a lower one) means no limit in that period; the opposite infinity is a
    limit no solution can meet.  A finite value of 1e15 or more is kept as given (the limit applies), but such a
    value is mostly meant as "no limit" and, as a right-hand side, spoils the numerical scaling: the warning names
    the parameter, the entity, the periods and the value and suggests ``inf``.  Rolls and repeated solves of a run
    warn once per entity and parameter (W-0514, ``run_warnings.warn_grouped(..., per_run=True)``).
    """
    if out is None:
        return
    value = pl.col("value").cast(pl.Float64, strict=False)
    wrong = no_limit_value("lower" if side == "upper" else "upper")
    bad = _limit_rows(out, entity_keys, value == wrong)
    if bad:
        what, use = (("an upper limit of -inf", "inf") if side == "upper"
                     else ("a lower limit of inf", "-inf"))
        parts = [f"{entity_class} '{k}', parameter '{parameter_name}': "
                 + ", ".join(at[:_LIMIT_VALUES_SHOWN]) + (" …" if len(at) > _LIMIT_VALUES_SHOWN else "")
                 for k, at in sorted(bad.items())]
        raise FlexToolConfigError(
            "; ".join(parts) + f". This is {what}, which no solution can meet. For no limit in a period, give "
            f"{use} there.")
    huge = _limit_rows(out, entity_keys, value.is_finite() & (value.abs() >= HUGE_LIMIT_VALUE))
    if not huge:
        return
    from flextool import run_warnings

    found = {(f"{entity_class} {k}", parameter_name): ", ".join(at[:_LIMIT_VALUES_SHOWN]) + (
             f" and {len(at) - _LIMIT_VALUES_SHOWN} more" if len(at) > _LIMIT_VALUES_SHOWN else "")
             for k, at in sorted(huge.items())}
    run_warnings.warn_grouped("W-0514", list(found), per_run=True, details=found)


def drop_no_limit_rows(out: "Param | None", side: str) -> "Param | None":
    """``out`` without its rows of value :func:`no_limit_value` (``inf`` / ``-inf``); None stays None."""
    if out is None:
        return None
    return Param(out.dims, out.lazy.filter(pl.col("value").cast(pl.Float64, strict=False) != no_limit_value(side)))


def no_limit_keys(param: "Param | None", side: str) -> "pl.DataFrame | None":
    """The dims of the rows of ``param`` whose value is :func:`no_limit_value` (``inf`` for ``side = "upper"``,
    ``-inf`` for ``"lower"``), as Utf8 columns; None when there are none."""
    if param is None:
        return None
    keys = (param.lazy
            .filter(pl.col("value").cast(pl.Float64, strict=False) == no_limit_value(side))
            .select(*(pl.col(c).cast(pl.Utf8) for c in param.dims))
            .unique(maintain_order=True)
            .collect())
    return keys if keys.height > 0 else None


def without_no_limit_rows(frame: "pl.DataFrame", param: "Param | None", side: str) -> "pl.DataFrame":
    """``frame`` (a row domain) without the rows a no-limit value of ``param`` covers.

        drop = { r ∈ frame : ∃ k ∈ no_limit_keys(param, side), r[c] = k[c] ∀ c ∈ dims(param) ∩ columns(frame) }

    A dim of ``param`` that ``frame`` lacks is not compared (a constant ``inf`` covers every period of the entity;
    a ``(g, t)`` limit every period of that time step).  Order and dtypes of ``frame`` are kept; without any no-limit
    row ``frame`` is returned as is."""
    keys = no_limit_keys(param, side)
    if keys is None or frame is None or frame.height == 0:
        return frame
    on = [c for c in keys.columns if c in frame.columns]
    if not on:
        return frame
    sep = "\x1f"
    key_of = pl.concat_str([pl.col(c).cast(pl.Utf8) for c in on], separator=sep)
    drop = keys.select(key_of.alias("__k")).get_column("__k").unique()
    return frame.filter(~key_of.is_in(drop.implode()))


def _limit_tail(out: "Param | None", resolved: "ResolvedShape | None", entity_dim_aliases, helper: str, *,
                entity_class: str, parameter_name: str, limit_side: "str | None", filter_zero: bool,
                drop_no_limit: bool) -> "Param | None":
    """The common end of :func:`require_period_coverage` / :func:`require_period_coverage_time`: the limit-value
    check (:func:`check_limit_values`, with ``limit_side``) on the unfiltered broadcast, then the zero filter, then
    the no-limit filter (``drop_no_limit``: a ``inf`` / ``-inf`` row is left out, for a limit whose missing row
    already means no limit)."""
    if limit_side is not None and out is not None and resolved is not None and resolved.frame is not None:
        _rename, keys = _resolve_entity_dim_aliases(resolved, entity_dim_aliases, helper)
        check_limit_values(out, keys, entity_class=entity_class, parameter_name=parameter_name, side=limit_side)
    if filter_zero:
        out = _drop_zero_rows(out)
    if drop_no_limit:
        if limit_side is None:
            raise ValueError(f"{helper}: drop_no_limit needs limit_side")
        out = drop_no_limit_rows(out, limit_side)
    return out


def require_period_coverage(
    resolved: "ResolvedShape | None",
    entity_dim_aliases: "str | dict[str, str]",
    period_filter: "pl.DataFrame | None",
    *,
    entity_class: str,
    parameter_name: str,
    need_periods: "PeriodNeed | None",
    active: "set[str] | None" = None,
    filter_zero: bool = False,
    limit_side: "str | None" = None,
    drop_no_limit: bool = False,
) -> "Param | None":
    """:func:`broadcast_to_period`, after checking that every period map covers the periods it must.

        out        = broadcast_to_period(resolved, aliases, period_filter, filter_zero=False)
        missing[k] = (need_periods.of(k) ∩ period_filter.d) − { d : out[k, d] is a number }
                     ∀ entity k with a period map (∩ active)
        raise FlexToolConfigError naming entity_class, k, parameter_name, missing[k] and the solve
                                                                                    if any missing[k] ≠ ∅
        return out, without the rows of value 0 when filter_zero

    A period a limit applies to but its period map leaves out would otherwise get no row, or a null that a
    consumer reads as 0, so it is an error.  A constant applies to every period and is never checked.  A
    stochastic branch period without a value of its own inherits the value of its anchor in the broadcast
    (:func:`_with_branch_periods`), so it counts as covered.  The zero filter runs after the check, so an
    authored 0 is never read as a missing period.  ``need_periods`` (:class:`PeriodNeed`) is intersected with
    ``period_filter``'s periods, because the broadcast only keeps those; None or an empty need skips the check
    (e.g. a solve with no investment periods).  ``active`` (entity labels, see
    :func:`_period_coverage_problems`) limits the check to the entities whose limit is switched on; None
    checks every entity.  Pure: the caller works out the period sets, the gate and the solve name.

    ``limit_side`` (``"upper"`` / ``"lower"``) marks a limit: ``inf`` (``-inf`` for a lower limit) means no limit in
    that period and passes the check, the opposite infinity is refused and a huge finite value is warned about
    (:func:`check_limit_values`).  ``drop_no_limit`` then leaves the no-limit rows out, for a limit whose missing
    row already means no limit; without it they stay, and the consumer leaves the row of that period out.
    """
    checked = bool(need_periods) and period_filter is not None and period_filter.height > 0
    # Without a check the zero filter runs in the broadcast (an authored 0 needs no telling apart from a gap).
    out = broadcast_to_period(resolved, entity_dim_aliases, period_filter, filter_zero=filter_zero and not checked)
    if checked and resolved is not None and resolved.frame is not None:
        _rename, keys = _resolve_entity_dim_aliases(resolved, entity_dim_aliases, "require_period_coverage")
        _raise_period_coverage(
            _period_coverage_problems(resolved, out, keys, period_filter, need=need_periods, active=active),
            entity_class=entity_class, parameter_name=parameter_name, need=need_periods)
    return _limit_tail(out, resolved, entity_dim_aliases, "require_period_coverage", entity_class=entity_class,
                       parameter_name=parameter_name, limit_side=limit_side, filter_zero=filter_zero and checked,
                       drop_no_limit=drop_no_limit)


def require_period_coverage_time(
    resolved: "ResolvedShape | None",
    entity_dim_aliases: "str | dict[str, str]",
    period_filter: "pl.DataFrame | None",
    *,
    entity_class: str,
    parameter_name: str,
    need_periods: "PeriodNeed | None",
    active: "set[str] | None" = None,
    filter_zero: bool = False,
    limit_side: "str | None" = None,
    drop_no_limit: bool = False,
) -> "Param | None":
    """:func:`broadcast_to_period_time` with the period check of :func:`require_period_coverage`.

    Only the entities with a period level (a period map, or the period level of a period + time map) are
    checked, and only against the periods: a time map, a constant and the time steps inside a period are
    not.  The value of a (period, time) map covers a period when it has at least one number in it; a period
    the map gives but with none of the solve's time steps is reported as such.  ``limit_side`` /
    ``drop_no_limit`` as in :func:`require_period_coverage`, per (period, time) row.
    """
    checked = bool(need_periods) and period_filter is not None and period_filter.height > 0
    out = broadcast_to_period_time(resolved, entity_dim_aliases, period_filter,
                                   filter_zero=filter_zero and not checked)
    if checked and resolved is not None and resolved.frame is not None:
        _rename, keys = _resolve_entity_dim_aliases(resolved, entity_dim_aliases, "require_period_coverage_time")
        _raise_period_coverage(
            _period_coverage_problems(resolved, out, keys, period_filter, need=need_periods, active=active),
            entity_class=entity_class, parameter_name=parameter_name, need=need_periods)
    return _limit_tail(out, resolved, entity_dim_aliases, "require_period_coverage_time",
                       entity_class=entity_class, parameter_name=parameter_name, limit_side=limit_side,
                       filter_zero=filter_zero and checked, drop_no_limit=drop_no_limit)


# ---------------------------------------------------------------------------
# Time coverage — a time map must give a value for every time step of the solve
# ---------------------------------------------------------------------------

#: How many missing time steps an error message names (the rest are counted).
_TIME_COVERAGE_SHOWN = 5


def _solve_words(solve: "str | None") -> str:
    """``"solve 'a'"``, ``"solve 'a', roll 3"`` or ``"this solve"``."""
    if not solve:
        return "this solve"
    base, sep, roll = solve.rpartition("_roll_")
    if sep and base and roll.isdigit():
        return f"solve '{base}', roll {roll}"
    return f"solve '{solve}'"


def _time_coverage_problems(
    resolved: "ResolvedShape | None",
    steps: "pl.DataFrame | None",
    *,
    active: "set[str] | None",
) -> "list[tuple[str, list[str]]]":
    """``[(entity, missing steps)]`` of the entities whose time map leaves out a time step of ``steps``.

        need       = the (d, t) pairs of steps                                   (steps order)
        timed      = { k : resolved has a row of k with a time step } ∩ active
        miss[k]    = { t : (d, t) ∈ need } − { t : k's time map has a number at t }      k has a time map
                   = { (d, t) ∈ need : k's map gives d } − { (d, t) : a number at (d, t) }  period + time map
        ∀ k ∈ timed, miss[k] ≠ ∅

    A constant and a period map have no time level and are never checked.  A period that a period + time map
    does not give at all is left to the period check (:func:`require_period_coverage_time`, where a stochastic
    branch period inherits its anchor's value).  An authored 0 counts as a value, a null or NaN does not.
    ``steps`` are the original time steps (a solve with ``new_stepduration`` lists the time steps its solve
    steps combine).  A missing pair of a period + time map is named ``period/time``.  The time steps of a period
    that a period + time map does not give are not checked here (the inner join on ``d``): a stochastic branch
    period it leaves out has its anchor's time steps, which the anchor's own entry covers.
    """
    if (resolved is None or resolved.frame is None or resolved.time_index_column is None
            or steps is None or steps.height == 0):
        return []
    frame = resolved.frame
    tcol, pcol = resolved.time_index_column, resolved.period_index_column
    label = pl.concat_str([pl.col(c).cast(pl.Utf8) for c in resolved.entity_dim_columns], separator=", ")
    num = pl.col("value").cast(pl.Float64, strict=False) if "value" in frame.columns else pl.lit(None, pl.Float64)
    rows = (frame.filter(pl.col(tcol).is_not_null())
            .select(label.alias("__k"),
                    (pl.col(pcol).cast(pl.Utf8) if pcol is not None else pl.lit(None, pl.Utf8)).alias("__d"),
                    pl.col(tcol).cast(pl.Utf8).alias("__t"),
                    num.alias("__v")))
    if active is not None:
        rows = rows.filter(pl.col("__k").is_in(sorted(active)))
    if rows.height == 0:
        return []
    need = (steps.select(pl.col("d").cast(pl.Utf8).alias("__d"), pl.col("t").cast(pl.Utf8).alias("__t"))
            .unique(maintain_order=True).with_row_index("__i"))
    given = rows.filter(pl.col("__v").is_not_null() & pl.col("__v").is_not_nan())
    time_only = rows.filter(pl.col("__d").is_null()).select("__k").unique()
    missing_t = (time_only.join(need.select("__i", "__t"), how="cross")
                 .join(given.filter(pl.col("__d").is_null()).select("__k", "__t").unique(), on=["__k", "__t"],
                       how="anti")
                 .group_by("__k", "__t").agg(pl.col("__i").min())
                 .select("__k", "__i", pl.col("__t").alias("__what")))
    periods = rows.filter(pl.col("__d").is_not_null()).select("__k", "__d").unique()
    missing_dt = (periods.join(need, on="__d", how="inner")
                  .join(given.filter(pl.col("__d").is_not_null()).select("__k", "__d", "__t").unique(),
                        on=["__k", "__d", "__t"], how="anti")
                  .select("__k", "__i", pl.concat_str(["__d", "__t"], separator="/").alias("__what")))
    missing = pl.concat([missing_t, missing_dt]).sort("__k", "__i")
    return [(k, list(group.get_column("__what")))
            for (k,), group in missing.group_by("__k", maintain_order=True)]


def require_time_coverage(
    resolved: "ResolvedShape | None",
    steps: "pl.DataFrame | None",
    *,
    entity_class: str,
    parameter_name: str,
    active: "set[str] | None" = None,
    solve: "str | None" = None,
    hint: str = "",
) -> None:
    """Raise :class:`FlexToolConfigError` when a time map (or the time level of a period + time map) leaves out a
    time step of ``steps`` (``(d, t)``, the original time steps the solve uses; :func:`_time_coverage_problems`).

    The message names the class, each entity, the parameter, the first missing time steps with their count and
    the solve (``solve``: the solve or roll name, None for "this solve").  ``active`` (entity labels) limits the
    check to the entities whose limit is switched on; None checks every entity.  ``hint``: an extra clause of the
    message (what to give for a time step without a limit).  Pure: the caller works out the
    steps, the gate and the solve name.
    """
    problems = _time_coverage_problems(resolved, steps, active=active)
    if not problems:
        return
    where = _solve_words(solve)
    parts = []
    for k, missing in problems:
        shown = ", ".join(missing[:_TIME_COVERAGE_SHOWN])
        more = f" and {len(missing) - _TIME_COVERAGE_SHOWN} more" if len(missing) > _TIME_COVERAGE_SHOWN else ""
        parts.append(f"{entity_class} '{k}', parameter '{parameter_name}': the map has no value for "
                     f"{len(missing)} time step(s) used by {where}: {shown}{more}")
    raise FlexToolConfigError(
        "; ".join(parts) + ". A time map (or the time level of a period+time map) must give a value for every "
        "time step of the solve, look-ahead included (a constant applies to every time step"
        + (f"; {hint}" if hint else "") + ").")
