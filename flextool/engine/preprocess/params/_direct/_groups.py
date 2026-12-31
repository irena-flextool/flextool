"""Group limits: capacity margin, inertia and non-synchronous limits (with their time-coverage check and the
``reduce_system_detail_method`` context), and the flow-group cumulative and instant flow limits and their fees.

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

import contextlib
import contextvars
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import get_global_axis_enums, rename_to_axis
from flextool.engine.input._param_shapes import (
    PARAM_ALLOWED_SHAPES,
    allowed_shapes_in_words,
    broadcast_to_period,
    fill_default_over_grid,
    resolve_param_shape,
)
from flextool.engine.input._limit_coverage import (
    PeriodNeed,
    require_period_coverage,
    require_period_coverage_time,
    require_time_coverage,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._solve_step_aggregation import active_base_steps, base_steps_of
from flextool.engine.preprocess.params._projection import (
    groupCapacityMarginAbsolute,
    groupCapacityMarginRelative,
    groupInertia,
    groupNonSync,
)
from flextool.engine.preprocess.params._direct._common import _gate_needed, _group_names, _g_scalar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from flextool.engine.input._input_source import InputSource
    from flextool.engine.input._param_shapes import ResolvedShape


#: The compliance fees of the flow-group limits: ``parameter -> whether a time series is allowed`` (the instant-flow
#: rows are per time step, the cumulative ones per period).  Each is read into ``p_flowgroup_<parameter>`` and
#: ``p_flowgroup_<parameter>_quantity`` (:func:`apply_flowgroup_fees`).
FLOWGROUP_FEE_PARAMS: dict[str, bool] = {
    "fee_above_max_cumulative_flow": False, "fee_below_min_cumulative_flow": False,
    "fee_above_max_instant_flow": True, "fee_below_min_instant_flow": True,
}


def apply_flowgroup_fees(source: "InputSource", flex_data: object, dt: "pl.DataFrame | None") -> None:
    """``flowGroup.fee_*_flow`` (:data:`FLOWGROUP_FEE_PARAMS`) → ``p_flowgroup_<parameter>`` and ``..._quantity``
    (:func:`params._fees.fee_from_source`, keyed ``g``; None without a fee); a time series on a cumulative-flow fee
    is an error.  Both fee'd sides are hard by default, so a fee of 0 on an unlimited tier makes the limit free there:
    warning W-0653.  ``flowgroup_cumulative_fee_groups`` ``(g, side)``: the groups that give a cumulative-flow fee on
    that side at all (any period, ``inf`` included), whose whole-solve row is left out on that side in every solve."""
    from flextool.engine.preprocess.params._fees import fee_from_source, free_tier_keys

    free: list[tuple[str, str]] = []
    authored: list[tuple[str, str]] = []
    for name, allow_time in FLOWGROUP_FEE_PARAMS.items():
        if not allow_time:
            # Every entity with a value of any shape (a number or a ladder: the label paths list them all).
            paths = getattr(source, "parameter_entity_label_paths", None)
            try:
                names = sorted(str(ent[0]) for ent in paths("flowGroup", name)) if paths is not None else []
            except KeyError:
                names = []
            side = "above" if name.startswith("fee_above") else "below"
            authored += [(g, side) for g in names]
        fee = fee_from_source(source, "flowGroup", name, "g", dt, allow_time=allow_time)
        setattr(flex_data, f"p_flowgroup_{name}", None if fee is None else fee[0])
        setattr(flex_data, f"p_flowgroup_{name}_quantity", None if fee is None else fee[1])
        if fee is None:
            continue
        free += [(g, name) for g in free_tier_keys(fee, ["g"]).get_column("g").to_list()]
    flex_data.flowgroup_cumulative_fee_groups = (
        pl.DataFrame(authored, schema={"g": pl.Utf8, "side": pl.Utf8}, orient="row") if authored else None)
    if free:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0653", sorted({g for g, _name in free}), per_run=True,
                                  details={g: f"{name} 0" for g, name in free})


# §1.16 — pdGroup_* (1d_map period) — dropping zeros and nulls
#
# Silent-default index: a reader that keys the scalar/explicit branch off
# ``"period" not in cols`` breaks when the source DB authored the Map
# without ``index_name`` (spinedb_api's silent default ``"x"``): it falls
# into the scalar branch and cross-joins the Map's rows against the period
# filter — producing ``N_map_rows × N_periods`` duplicate (g, d) keys per
# entity and destroying the period → value association.
#
# These helpers instead use ``resolve_param_shape``, which reads the DB-side shape
# (with silent-default disambiguation via ``_infer_silent_default_labels``
# — the {SCALAR, MAP_PERIOD} allow-list resolves the silent default
# structurally at depth 1) and ``broadcast_to_period`` produces the
# (entity, d) Param.  ``filter_zero=True`` is supported natively by
# ``broadcast_to_period``, mirroring the CSV path's
# ``filter_null=True, filter_zero=True`` semantic.
def _only_groups(param: "Param | None", groups: set[str], *, keep: bool = True) -> "Param | None":
    """``param`` (g, d) restricted to the groups ``groups`` (``keep=False``: without them); None when no row is
    left."""
    if param is None:
        return None
    frame = param.frame
    member = pl.col("g").cast(pl.Utf8).is_in(sorted(groups))
    frame = frame.filter(member if keep else ~member)
    return Param(param.dims, frame) if frame.height > 0 else None


def pdGroup_capacity_margin_from_source(source: "InputSource",
                                         period_filter: pl.DataFrame | None = None,
                                         *,
                                         need_periods: "PeriodNeed | None" = None,
                                         ) -> Param | None:
    """``group.capacity_margin_absolute`` → ``Param(("g","d"))`` [MW]: the margin of the groups with
    ``capacity_margin_method = absolute``.

    Uses :func:`._param_shapes.resolve_param_shape`.
    Allowed shapes: scalar / 1d_map[period].  CSV path drops zero
    rows; we mirror via ``filter_zero=True``.  A period map of an absolute group must cover ``need_periods`` (the
    solve's investment periods; :func:`require_period_coverage`).  The value of a group with another method is
    not the margin of a ``relative_of_peak_demand`` group (that is ``capacity_margin_relative``; the validators warn that it is
    ignored), so those rows are left out.
    """
    resolved = resolve_param_shape(
        source, "group", "capacity_margin_absolute", period_filter=period_filter)
    if resolved is None or resolved.frame is None:
        return None
    active = _group_names(groupCapacityMarginAbsolute(source)) if _gate_needed(need_periods, resolved) else None
    out = require_period_coverage(
        resolved, "g", period_filter, entity_class="group", parameter_name="capacity_margin_absolute",
        need_periods=need_periods, active=active, filter_zero=True, limit_side="lower")
    share = _group_names(groupCapacityMarginRelative(source))
    return _only_groups(out, share, keep=False) if share else out


def pdGroup_capacity_margin_relative_from_source(source: "InputSource",
                                               period_filter: pl.DataFrame | None = None,
                                               *,
                                               need_periods: "PeriodNeed | None" = None,
                                               ) -> Param | None:
    """``group.capacity_margin_relative`` → ``Param(("g","d"))`` [share] of the groups with ``capacity_margin_method =
    relative_of_peak_demand``; the margin is the share times the group's peak demand
    (:func:`flextool.engine.model._group_slack.resolve_capacity_margin`).

    Scalar or 1d_map[period] (:func:`resolve_param_shape` / :func:`require_period_coverage`, invariant #2); zero
    rows dropped (margin 0).  A period map must cover ``need_periods`` (the solve's investment periods).
    """
    resolved = resolve_param_shape(
        source, "group", "capacity_margin_relative", period_filter=period_filter)
    if resolved is None or resolved.frame is None:
        return None
    share = _group_names(groupCapacityMarginRelative(source))
    out = require_period_coverage(
        resolved, "g", period_filter, entity_class="group", parameter_name="capacity_margin_relative",
        need_periods=need_periods, active=share if _gate_needed(need_periods, resolved) else None,
        filter_zero=True, limit_side="lower")
    return _only_groups(out, share)


def _group_penalty_from_source(source: "InputSource", parameter_name: str,
                               period_filter: pl.DataFrame | None) -> Param | None:
    """``group.<parameter_name>`` → ``Param(("g", "d"))`` on every group and active period.

        penalty[g, d] = authored value of g at d         scalar or period map
                      = schema default (5000)            g has no value, or its map leaves out d
        ∀ g ∈ group, d ∈ period_filter;  rows with penalty 0 are dropped (no slack term)

    ``_try_parameter_frame`` returns the explicit rows only once any group authors a value, so without the
    fill a group with a limit but no penalty of its own had a free slack (the objective term is an
    inner-join product).  The zero filter runs after the fill: an explicit 0 stays "no term" (free
    slack, the authored meaning) instead of becoming the default.  Without a period filter the authored
    rows are returned as before (no grid to fill).
    """
    resolved = resolve_param_shape(source, "group", parameter_name, period_filter=period_filter)
    if period_filter is None or period_filter.height == 0:
        return broadcast_to_period(resolved, "g", period_filter, filter_zero=True)
    authored = broadcast_to_period(resolved, "g", period_filter)
    groups = source.entities("group").lazy().pipe(rename_to_axis, {"name": "g"}).select("g").collect()
    filled = fill_default_over_grid(authored, groups, period_filter.select("d"),
                                    source.parameter_default("group", parameter_name),
                                    name=f"group.{parameter_name}")
    if filled is None:
        return None
    out = filled.frame.filter(pl.col("value") != 0.0)
    if out.height == 0:
        return None
    return Param(("g", "d"), out)


def pdGroup_penalty_capacity_margin_from_source(source: "InputSource",
                                                 period_filter: pl.DataFrame | None = None,
                                                 ) -> Param | None:
    """``group.penalty_capacity_margin`` → ``Param(("g","d"))``: authored value, else the schema default; zero rows
    dropped.  See :func:`_group_penalty_from_source`.
    """
    return _group_penalty_from_source(source, "penalty_capacity_margin", period_filter)


#: The group limits whose time map must cover every time step of the solve: (parameter, the groups it applies to,
#: the ``reduce_system_detail_method`` part that leaves the limit out of a solve).
GROUP_TIME_LIMITS: tuple[tuple[str, "Callable[[InputSource], pl.DataFrame]", str], ...] = (
    ("inertia_limit", groupInertia, "inertia"),
    ("non_synchronous_limit", groupNonSync, "non_synchronous"),
)


#: What a time map gives for a time step without a limit (the hint of the coverage error).
_TIME_LIMIT_HINT: dict[str, str] = {
    "inertia_limit": "give 0 for a time step without a requirement",
    "non_synchronous_limit": "give 1 for a time step without a limit",
}


#: The ``reduce_system_detail_method`` parts of the solve being loaded (:func:`reduced_system_parts`): a solve that
#: leaves a group limit out does not need its time map to cover the solve's steps.
_REDUCED_SYSTEM_PARTS: "contextvars.ContextVar[frozenset[str]]" = contextvars.ContextVar(
    "flextool_reduced_system_parts", default=frozenset())


@contextlib.contextmanager
def reduced_system_parts(parts: "frozenset[str]") -> "Iterator[None]":
    """Arm the ``reduce_system_detail_method`` parts of the solve being loaded for the per-solve time-coverage check
    (:func:`_require_solve_time_coverage`) while the block runs."""
    token = _REDUCED_SYSTEM_PARTS.set(frozenset(parts))
    try:
        yield
    finally:
        _REDUCED_SYSTEM_PARTS.reset(token)


def _require_solve_time_coverage(source: "InputSource", resolved: "ResolvedShape | None",
                                 period_filter: "pl.DataFrame | None", parameter_name: str,
                                 flagged: "Callable[[InputSource], pl.DataFrame]", part: str,
                                 solve: "str | None") -> None:
    """A group limit's time map must give a value for every time step of this solve (:func:`require_time_coverage`).

        steps = { (d, t) ∈ period_filter }                             without new_stepduration
              = { (d, b) : (d, s) ∈ period_filter, b a base step of s }  with it (the original time steps)

    Only the groups ``flagged`` switches on are checked, and nothing when the solve leaves the limit out
    (``part`` in its armed :func:`reduced_system_parts`).  The run checks every solve's time steps once before its
    first solve (:func:`check_group_limit_time_coverage`); this per-solve check covers a load outside a run.
    """
    if (part in _REDUCED_SYSTEM_PARTS.get()
            or resolved is None or resolved.frame is None or resolved.time_index_column is None
            or period_filter is None or period_filter.height == 0
            or not resolved.frame.get_column(resolved.time_index_column).is_not_null().any()):
        return
    steps = period_filter.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8))
    base = active_base_steps()
    if base is not None:
        base_of = base_steps_of(base, steps.get_column("t")).select(
            pl.col("new_step").cast(pl.Utf8).alias("t"), pl.col("time").cast(pl.Utf8).alias("__b"))
        steps = steps.join(base_of, on="t", how="inner", maintain_order="left").select("d", pl.col("__b").alias("t"))
    require_time_coverage(resolved, steps, entity_class="group", parameter_name=parameter_name,
                          active=_group_names(flagged(source)), solve=solve,
                          hint=_TIME_LIMIT_HINT.get(parameter_name, ""))


def _authored_map_names(source: "InputSource", parameter_name: str) -> set[str]:
    """The groups that author ``parameter_name`` as a map (a row with an index key and a value)."""
    try:
        df = source.parameter_explicit("group", parameter_name)
    except (KeyError, AttributeError):
        return set()
    if df is None or df.height == 0 or "value" not in df.columns or "name" not in df.columns:
        return set()
    index = [c for c in df.columns if c not in ("name", "value")]
    if not index:
        return set()
    keyed = pl.any_horizontal([pl.col(c).is_not_null() for c in index])
    return set(df.filter(keyed & pl.col("value").is_not_null()).get_column("name").cast(pl.Utf8).to_list())


def check_group_limit_time_coverage(source: "InputSource",
                                    steps_of_run: "Callable[[], dict[str, pl.DataFrame]]",
                                    reduced_parts_of: "Callable[[str], frozenset[str]] | None" = None) -> None:
    """Before the first solve of a run: every group limit of :data:`GROUP_TIME_LIMITS` given as a time map (or a
    period + time map) must give a value for every time step that the run's solves use.

        run      = ∪_s steps[s]
        resolved = resolve_param_shape(parameter, period_filter=run)                    once per parameter
        ∀ solve s with part ∉ reduced_parts_of(s):  require_time_coverage(resolved, steps[s])

    ``steps_of_run()``: solve name -> ``(d, t)`` of the original time steps of all its sub-solves (every roll,
    look-ahead included; a ``new_stepduration`` step lists the time steps it combines); called only when a group
    authors one of the limits as a map.  ``reduced_parts_of(s)``: the ``reduce_system_detail_method`` parts of
    solve ``s``; a solve that leaves a limit out is not checked for it.  The first gap raises
    :class:`FlexToolConfigError` (:func:`require_time_coverage`), so a rolling run stops before its first roll
    instead of at the roll that reaches the gap.

    The shape is resolved against the steps of the whole run, not per solve, so a map with Spine's silent ``x``
    index is read the same way in every solve: keys that are periods make a period map (not checked here), keys
    that are time steps a time map, and a solve whose steps hold none of its keys is a gap, not "no value".  A
    flagged group whose map has no key that is a period or a time step of the run raises as well.
    """
    limits = [(p, flagged, part) for p, flagged, part in GROUP_TIME_LIMITS if _authored_map_names(source, p)]
    if not limits:
        return
    steps_by_solve = {s: f for s, f in steps_of_run().items() if f is not None and f.height > 0}
    if not steps_by_solve:
        return
    run = pl.concat(list(steps_by_solve.values())).unique(maintain_order=True)
    for parameter_name, flagged, part in limits:
        solves = [s for s in steps_by_solve if reduced_parts_of is None or part not in reduced_parts_of(s)]
        active = _group_names(flagged(source)) if solves else set()
        if not active:
            continue
        resolved = resolve_param_shape(source, "group", parameter_name, period_filter=run)
        kept = set()
        if resolved is not None and resolved.frame is not None and resolved.frame.height > 0:
            label = pl.concat_str([pl.col(c).cast(pl.Utf8) for c in resolved.entity_dim_columns], separator=", ")
            kept = set(resolved.frame.select(label.alias("__k")).get_column("__k").to_list())
        lost = sorted((_authored_map_names(source, parameter_name) & active) - kept
                      - set(getattr(resolved, "stochastic_entities", None) or ()))
        if lost:
            raise FlexToolConfigError(
                "; ".join(f"group '{g}', parameter '{parameter_name}'" for g in lost)
                + ": the map has no key that is a period or a time step of the run's solves. Give a value for "
                  "every period or time step the solves use (and name the map's index 'period' or 'time').")
        if (resolved is None or resolved.frame is None or resolved.time_index_column is None
                or not resolved.frame.get_column(resolved.time_index_column).is_not_null().any()):
            continue
        for solve in solves:
            require_time_coverage(resolved, steps_by_solve[solve], entity_class="group",
                                  parameter_name=parameter_name, active=active, solve=solve,
                                  hint=_TIME_LIMIT_HINT.get(parameter_name, ""))


def pdtGroup_inertia_limit_from_source(source: "InputSource",
                                        period_filter: pl.DataFrame | None = None,
                                        *,
                                        need_periods: "PeriodNeed | None" = None,
                                        ) -> Param | None:
    """``group.inertia_limit`` → ``Param`` with the authored dims ⊆ ``(g, d, t)``.

    Constant, period, time or period + time map (:func:`resolve_param_shape` →
    :func:`broadcast_to_period_time`); zero rows dropped (an authored 0 is no requirement).  A period map, or the
    period level of a period + time map, of a group with ``has_inertia = yes`` must cover ``need_periods``
    (:func:`require_period_coverage_time`), and a time map, or the time level of a period + time map, every
    time step of ``period_filter`` (:func:`_require_solve_time_coverage`).
    """
    resolved = resolve_param_shape(
        source, "group", "inertia_limit", period_filter=period_filter)
    _require_solve_time_coverage(source, resolved, period_filter, "inertia_limit", groupInertia, "inertia",
                                 need_periods.solve if need_periods is not None else None)
    active = _group_names(groupInertia(source)) if _gate_needed(need_periods, resolved) else None
    return require_period_coverage_time(
        resolved, "g", period_filter, entity_class="group", parameter_name="inertia_limit",
        need_periods=need_periods, active=active, filter_zero=True, limit_side="lower", drop_no_limit=True)


def pdGroup_penalty_inertia_from_source(source: "InputSource",
                                         period_filter: pl.DataFrame | None = None,
                                         ) -> Param | None:
    """``group.penalty_inertia`` → ``Param(("g","d"))``: authored value, else the schema default; zero rows
    dropped.  See :func:`_group_penalty_from_source`.
    """
    return _group_penalty_from_source(source, "penalty_inertia", period_filter)


def pdGroup_penalty_n_1_overload_from_source(source: "InputSource",
                                             period_filter: pl.DataFrame | None = None,
                                             ) -> Param | None:
    """``group.penalty_n_1_overload`` → ``Param(("g","d"))``: authored value, else the schema default; zero rows
    dropped.  See :func:`_group_penalty_from_source`.
    """
    return _group_penalty_from_source(source, "penalty_n_1_overload", period_filter)


def pdtGroup_non_synchronous_limit_from_source(source: "InputSource",
                                                period_filter: pl.DataFrame | None = None,
                                                *,
                                                need_periods: "PeriodNeed | None" = None,
                                                ) -> Param | None:
    """``group.non_synchronous_limit`` → ``Param`` with the authored dims ⊆ ``(g, d, t)``.

    Constant, period, time or period + time map (:func:`resolve_param_shape` →
    :func:`broadcast_to_period_time`).  Zero rows are kept: an authored 0 is a limit of 0.  A period map, or the
    period level of a period + time map, of a group with ``has_non_synchronous = yes`` must cover
    ``need_periods`` (:func:`require_period_coverage_time`), and a time map, or the time level of a period + time
    map, every time step of ``period_filter`` (:func:`_require_solve_time_coverage`).
    """
    resolved = resolve_param_shape(
        source, "group", "non_synchronous_limit",
        period_filter=period_filter)
    _require_solve_time_coverage(source, resolved, period_filter, "non_synchronous_limit", groupNonSync,
                                 "non_synchronous",
                                 need_periods.solve if need_periods is not None else None)
    active = _group_names(groupNonSync(source)) if _gate_needed(need_periods, resolved) else None
    return require_period_coverage_time(
        resolved, "g", period_filter, entity_class="group", parameter_name="non_synchronous_limit",
        need_periods=need_periods, active=active, filter_zero=False, limit_side="upper")


def check_energy_margin_adder_shape(source: "InputSource", period_filter: pl.DataFrame | None) -> None:
    """Refuse a ``node.energy_margin_adder`` shape outside :data:`PARAM_ALLOWED_SHAPES` (a constant, a period map or
    a period + time map), raising :class:`FlexToolConfigError` that names the nodes and the allowed shapes.

    :func:`resolve_param_shape` refuses a map whose index levels are named outside the allow-list (a ``time`` map).
    A one-level map with Spine's silent label reads as a period map (the only one-level shape); its keys show
    what it is: a node whose keys hold a time step of the model (``period_filter`` or the axis vocabulary) and
    no period is a time map.  The values themselves are applied by the per-solve emit
    (``emit/_energy_margin_adder.py``), where a time map has no ingestion spec and was silently ignored.
    """
    resolved = resolve_param_shape(source, "node", "energy_margin_adder", period_filter=period_filter)
    if resolved is None or resolved.frame is None or resolved.period_index_column is None:
        return
    if resolved.time_index_column is not None and resolved.frame.get_column(resolved.time_index_column).is_not_null().any():
        return
    periods: set[str] = set()
    times: set[str] = set()
    if period_filter is not None and {"d", "t"} <= set(period_filter.columns):
        periods |= set(period_filter.get_column("d").cast(pl.Utf8).to_list())
        times |= set(period_filter.get_column("t").cast(pl.Utf8).to_list())
    enums = get_global_axis_enums() or {}
    if "d" in enums:
        periods |= set(enums["d"].categories.to_list())
    if "t" in enums:
        times |= set(enums["t"].categories.to_list())
    ent = resolved.entity_dim_columns[0]
    keys = (resolved.frame.select(pl.col(ent).cast(pl.Utf8).alias("name"),
                                  pl.col(resolved.period_index_column).cast(pl.Utf8).alias("k"))
            .filter(pl.col("k").is_not_null())
            .group_by("name", maintain_order=True)
            .agg(timed=pl.col("k").is_in(list(times)).any(), periodic=pl.col("k").is_in(list(periods)).any()))
    bad = sorted(keys.filter(pl.col("timed") & ~pl.col("periodic")).get_column("name").to_list())
    if bad:
        raise FlexToolConfigError(
            f"node {', '.join(repr(b) for b in bad[:5])}, parameter 'energy_margin_adder': the value is a map over "
            f"time steps (its keys are time steps, not periods). This parameter takes "
            f"{allowed_shapes_in_words(PARAM_ALLOWED_SHAPES[('node', 'energy_margin_adder')])}; name the map's "
            f"index levels 'period' / 'time'.")


def pdGroup_penalty_non_synchronous_from_source(source: "InputSource",
                                                 period_filter: pl.DataFrame | None = None,
                                                 ) -> Param | None:
    """``group.penalty_non_synchronous`` → ``Param(("g","d"))``: authored value, else the schema default; zero rows
    dropped.  See :func:`_group_penalty_from_source`.
    """
    return _group_penalty_from_source(source, "penalty_non_synchronous", period_filter)


def pd_max_cumulative_flow_from_source(source: "InputSource",
                                         period_filter: pl.DataFrame | None = None,
                                         *,
                                         need_periods: "PeriodNeed | None" = None,
                                         ) -> Param | None:
    """``flowGroup.max_cumulative_flow`` → ``Param(("g","d"))``.
    Uses ``resolve_param_shape`` + ``broadcast_to_period``.

    Zero rows are kept: the net flow into a flowGroup is signed, so an explicit 0
    is a limit (no net import / export), not "no limit".  A period map must cover
    ``need_periods`` (the solve's periods; :func:`require_period_coverage`).
    """
    resolved = resolve_param_shape(
        source, "flowGroup", "max_cumulative_flow",
        period_filter=period_filter)
    return require_period_coverage(
        resolved, "g", period_filter, entity_class="flowGroup", parameter_name="max_cumulative_flow",
        need_periods=need_periods, limit_side="upper", drop_no_limit=True)


def pd_min_cumulative_flow_from_source(source: "InputSource",
                                         period_filter: pl.DataFrame | None = None,
                                         *,
                                         need_periods: "PeriodNeed | None" = None,
                                         ) -> Param | None:
    """``flowGroup.min_cumulative_flow`` → ``Param(("g","d"))``.
    Uses ``resolve_param_shape`` + ``broadcast_to_period``.

    Zero rows are kept: the net flow into a flowGroup is signed, so an explicit 0
    is a limit (no net import / export), not "no limit".  A period map must cover
    ``need_periods`` (the solve's periods; :func:`require_period_coverage`).
    """
    resolved = resolve_param_shape(
        source, "flowGroup", "min_cumulative_flow",
        period_filter=period_filter)
    return require_period_coverage(
        resolved, "g", period_filter, entity_class="flowGroup", parameter_name="min_cumulative_flow",
        need_periods=need_periods, limit_side="lower", drop_no_limit=True)


def p_group_max_cumulative_flow_from_source(source: "InputSource") -> Param | None:
    """Zero rows are kept (``filter_zero=False``): an explicit 0 is a limit, see
    :func:`pd_max_cumulative_flow_from_source`."""
    return _g_scalar(source, "max_cumulative_flow", entity_class="flowGroup", filter_zero=False,
                     limit_side="upper")


def p_group_min_cumulative_flow_from_source(source: "InputSource") -> Param | None:
    """Zero rows are kept (``filter_zero=False``), see :func:`pd_min_cumulative_flow_from_source`."""
    return _g_scalar(source, "min_cumulative_flow", entity_class="flowGroup", filter_zero=False,
                     limit_side="lower")


# §1.16 — pdtGroup (Map period→time) instant flow caps
def pdt_max_instant_flow_from_source(source: "InputSource",
                                      period_filter: pl.DataFrame | None = None,
                                      *,
                                      need_periods: "PeriodNeed | None" = None,
                                      ) -> Param | None:
    """``flowGroup.max_instant_flow`` → ``Param(("g", "d", "t"))``.

    Uses :func:`._param_shapes.resolve_param_shape`.  Allowed
    shapes: scalar / 1d_map[period] / 1d_map[time] / 2d_map[period,time].
    Zero rows are kept: an explicit 0 (also one time step of a time map) is a
    limit of 0.  A period map, or the period level of a period + time map, must
    cover ``need_periods`` (:func:`require_period_coverage_time`).
    """
    resolved = resolve_param_shape(
        source, "flowGroup", "max_instant_flow", period_filter=period_filter)
    return require_period_coverage_time(
        resolved, "g", period_filter, entity_class="flowGroup", parameter_name="max_instant_flow",
        need_periods=need_periods, limit_side="upper", drop_no_limit=True)


def pdt_min_instant_flow_from_source(source: "InputSource",
                                      period_filter: pl.DataFrame | None = None,
                                      *,
                                      need_periods: "PeriodNeed | None" = None,
                                      ) -> Param | None:
    """``flowGroup.min_instant_flow`` → ``Param(("g", "d", "t"))``.

    Uses :func:`._param_shapes.resolve_param_shape`.  Allowed
    shapes: scalar / 1d_map[period] / 1d_map[time] / 2d_map[period,time].
    Zero rows are kept: an explicit 0 (also one time step of a time map) is a
    limit of 0.  A period map, or the period level of a period + time map, must
    cover ``need_periods`` (:func:`require_period_coverage_time`).
    """
    resolved = resolve_param_shape(
        source, "flowGroup", "min_instant_flow", period_filter=period_filter)
    return require_period_coverage_time(
        resolved, "g", period_filter, entity_class="flowGroup", parameter_name="min_instant_flow",
        need_periods=need_periods, limit_side="lower", drop_no_limit=True)
