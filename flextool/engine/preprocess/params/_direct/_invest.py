"""Investment and retirement limits: per entity (totals, per period, cumulative capacity) and per group, the
investment universe of an entity, and the period-coverage check of the per-period limits.

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._param_shapes import resolve_param_shape
from flextool.engine.input._limit_coverage import PeriodNeed, require_period_coverage
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.params._existing import (
    DIVEST_NOT_ALLOWED,
    INVEST_NOT_ALLOWED,
    _DIVEST_PERIOD_METHODS,
    _INVEST_PERIOD_METHODS,
    _construction_lag_configured,
)
from flextool.engine.preprocess.params._projection import _CUMULATIVE_METHODS, group_entity
from flextool.engine.preprocess.params._direct._common import _periods_of, _gate_needed, _names_with_method, _g_scalar

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


def _entity_methods_pairs(source: "InputSource") -> set[tuple[str, str]]:
    """Mirror ``entity__invest_method.csv`` — return ``{(e, method)}``.

    Spine source: ``unit/node/connection.invest_method``.  Empty when
    no entity has an explicit method.
    """
    out: set[tuple[str, str]] = set()
    for cls in ("unit", "node", "connection"):
        try:
            df = source.parameter(cls, "invest_method")
        except KeyError:
            continue
        if df.height == 0:
            continue
        for e, m in df.select("name", "value").iter_rows():
            out.add((str(e), str(m)))
    return out


# The invest/retire method lists live once in params/_existing.py.
_INVEST_METHOD_NOT_ALLOWED = INVEST_NOT_ALLOWED


_DIVEST_METHOD_NOT_ALLOWED = DIVEST_NOT_ALLOWED


def _entity_invest_universe(source: "InputSource",
                              kind: str = "invest") -> list[str]:
    """Return ``entityInvest`` (or ``entityDivest``) — entities whose
    invest_method is NOT in the not-allowed set.  Ordered by class
    encounter (unit → node → connection), deduplicated, matching
    ``invest_method_sets.py:30-46``.
    """
    not_allowed = (_INVEST_METHOD_NOT_ALLOWED if kind == "invest"
                   else _DIVEST_METHOD_NOT_ALLOWED)
    seen: dict[str, None] = {}
    for cls in ("unit", "node", "connection"):
        try:
            df = source.parameter(cls, "invest_method")
        except KeyError:
            continue
        if df.height == 0:
            continue
        for e, m in df.select("name", "value").iter_rows():
            if str(m) not in not_allowed:
                seen.setdefault(str(e), None)
    return list(seen.keys())


def _e_total_param(source: "InputSource", parameter_name: str,
                    kind: str = "invest",
                    filter_zero: bool = False) -> Param | None:
    """Per-entity scalar parameter (e.g. ``invest_max_total``) keyed on
    ``entityInvest`` (or ``entityDivest`` for divest variants), with 0
    default for entities with no explicit row.

    Mirrors flextool's ``entity_total_caps.py:_compute_entity_total`` —
    a row is emitted for every entity in ``entityInvest`` (resp.
    ``entityDivest``), value defaults to 0 when neither
    ``unit/node/connection`` carries an explicit row.

    When ``filter_zero=True``, rows with ``value == 0`` are dropped
    (mirrors the former ``_read_e_param`` of the flex_data loaders for ``invest_min_total`` /
    ``retire_min_total`` which use a different reader that filters
    zeros).  Returns ``None`` when no rows survive (or
    ``entityInvest`` is empty).
    """
    keys = _entity_invest_universe(source, kind=kind)
    if not keys:
        return None
    explicit: dict[str, float] = {}
    for cls in ("unit", "node", "connection"):
        try:
            df = source.parameter_explicit(cls, parameter_name)
        except (KeyError, AttributeError):
            try:
                df = source.parameter(cls, parameter_name)
            except KeyError:
                continue
        if df is None or df.height == 0:
            continue
        for e, v in df.select("name", "value").iter_rows():
            explicit[str(e)] = float(v) if v is not None else 0.0
    rows = [(e, explicit.get(e, 0.0)) for e in keys]
    if filter_zero:
        rows = [(e, v) for e, v in rows if v != 0.0]
    if not rows:
        return None
    out = pl.DataFrame(rows, schema=["e", "value"], orient="row").sort("e")
    return Param(("e",), out)


# §1.16 — group invest/divest 1d_map(period) — drop zeros to match CSV
def _group_invest_period_limit(source: "InputSource", resolved, parameter_name: str,
                               methods: "frozenset[str]", period_filter: pl.DataFrame | None,
                               need_periods: "PeriodNeed | None", *, filter_zero: bool,
                               limit_side: str) -> Param | None:
    """A group investment limit per period: a period map of a group whose ``invest_method`` is one of
    ``methods`` must cover ``need_periods`` (the solve's investment periods;
    :func:`require_period_coverage`).  ``limit_side``: a maximum (``"upper"``) keeps its ``inf`` rows (the row of
    that period is left out in the model); a minimum (``"lower"``, zero rows dropped) drops its ``-inf`` rows,
    which set no floor, as 0 does."""
    active = (_names_with_method(source, "group", "invest_method", methods)
              if _gate_needed(need_periods, resolved) else None)
    return require_period_coverage(
        resolved, "g", period_filter, entity_class="group", parameter_name=parameter_name,
        need_periods=need_periods, active=active, filter_zero=filter_zero, limit_side=limit_side,
        drop_no_limit=limit_side == "lower")


def p_group_invest_max_period_from_source(source: "InputSource",
                                            period_filter: pl.DataFrame | None = None,
                                            *,
                                            need_periods: "PeriodNeed | None" = None,
                                            ) -> Param | None:
    """``group.invest_max_period`` → ``Param(("g","d"))``.
    Δ.17c-Tier1 — uses ``resolve_param_shape`` + ``broadcast_to_period``.

    Zero rows are kept (``filter_zero=False``) — an explicit 0 is a given value
    (it binds, forbidding investment that period); a group whose ``invest_method`` reads the limit has a value
    (a missing one is an input error, ``validate_basic_sanity``).
    """
    resolved = resolve_param_shape(
        source, "group", "invest_max_period", period_filter=period_filter)
    return _group_invest_period_limit(source, resolved, "invest_max_period", _INVEST_PERIOD_METHODS, period_filter,
                                      need_periods, filter_zero=False, limit_side="upper")


def p_group_invest_min_period_from_source(source: "InputSource",
                                            period_filter: pl.DataFrame | None = None,
                                            *,
                                            need_periods: "PeriodNeed | None" = None,
                                            ) -> Param | None:
    """``group.invest_min_period`` → ``Param(("g","d"))``.
    Δ.17c-Tier1 — uses ``resolve_param_shape`` + ``broadcast_to_period``.
    """
    resolved = resolve_param_shape(
        source, "group", "invest_min_period", period_filter=period_filter)
    return _group_invest_period_limit(source, resolved, "invest_min_period", _INVEST_PERIOD_METHODS, period_filter,
                                      need_periods, filter_zero=True, limit_side="lower")


def p_group_retire_max_period_from_source(source: "InputSource",
                                            period_filter: pl.DataFrame | None = None,
                                            *,
                                            need_periods: "PeriodNeed | None" = None,
                                            ) -> Param | None:
    """``group.retire_max_period`` → ``Param(("g","d"))``.
    Δ.17c-Tier1 — uses ``resolve_param_shape`` + ``broadcast_to_period``.

    Zero rows are kept (``filter_zero=False``) — see
    :func:`p_group_invest_max_period_from_source`.
    """
    resolved = resolve_param_shape(
        source, "group", "retire_max_period", period_filter=period_filter)
    return _group_invest_period_limit(source, resolved, "retire_max_period", _DIVEST_PERIOD_METHODS, period_filter,
                                      need_periods, filter_zero=False, limit_side="upper")


def p_group_retire_min_period_from_source(source: "InputSource",
                                            period_filter: pl.DataFrame | None = None,
                                            *,
                                            need_periods: "PeriodNeed | None" = None,
                                            ) -> Param | None:
    """``group.retire_min_period`` → ``Param(("g","d"))``.
    Δ.17c-Tier1 — uses ``resolve_param_shape`` + ``broadcast_to_period``.
    """
    resolved = resolve_param_shape(
        source, "group", "retire_min_period", period_filter=period_filter)
    return _group_invest_period_limit(source, resolved, "retire_min_period", _DIVEST_PERIOD_METHODS, period_filter,
                                      need_periods, filter_zero=True, limit_side="lower")


# §1.16 — group scalar Direct Params (no period dimension)
def p_group_invest_max_total_from_source(source: "InputSource") -> Param | None:
    """``filter_zero=False`` — see
    :func:`p_group_invest_max_period_from_source`; same reasoning for the total side."""
    return _g_scalar(source, "invest_max_total", filter_zero=False)


def p_group_invest_min_total_from_source(source: "InputSource") -> Param | None:
    return _g_scalar(source, "invest_min_total")


def p_group_retire_max_total_from_source(source: "InputSource") -> Param | None:
    """``filter_zero=False`` — see
    :func:`p_group_invest_max_period_from_source`; same reasoning for the total side."""
    return _g_scalar(source, "retire_max_total", filter_zero=False)


def p_group_retire_min_total_from_source(source: "InputSource") -> Param | None:
    return _g_scalar(source, "retire_min_total")


def pd_group_cumulative_max_capacity_from_source(source: "InputSource",
                                                   period_filter: pl.DataFrame | None = None,
                                                   *,
                                                   need_periods: "PeriodNeed | None" = None,
                                                   ) -> Param | None:
    """``group.cumulative_max_capacity`` → ``Param(("g","d"))`` (#5: the schema parameter, not the
    off-schema ``invest_max_cumulative`` the engine used to read).  Zero rows are kept
    (``filter_zero=False``, same reasoning as the entity reader): an
    explicit 0 (a phase-out year) must bind, not read back as "no limit".
    """
    resolved = resolve_param_shape(
        source, "group", "cumulative_max_capacity", period_filter=period_filter)
    return _group_invest_period_limit(source, resolved, "cumulative_max_capacity", _CUMULATIVE_METHODS,
                                      period_filter, need_periods, filter_zero=False, limit_side="upper")


def pd_group_cumulative_min_capacity_from_source(source: "InputSource",
                                                   period_filter: pl.DataFrame | None = None,
                                                   *,
                                                   need_periods: "PeriodNeed | None" = None,
                                                   ) -> Param | None:
    """``group.cumulative_min_capacity`` → ``Param(("g","d"))`` (#5).  Zero rows dropped (a min of 0
    is no floor, as capacity is never negative; same as the entity reader).  A period map must cover
    ``need_periods`` (checked before the zero filter, so an explicit 0 is a value).
    """
    resolved = resolve_param_shape(
        source, "group", "cumulative_min_capacity", period_filter=period_filter)
    return _group_invest_period_limit(source, resolved, "cumulative_min_capacity", _CUMULATIVE_METHODS,
                                      period_filter, need_periods, filter_zero=True, limit_side="lower")


# ---------------------------------------------------------------------------
# Multi-class union helpers — params declared on each of unit/node/connection
# (or unit/connection) and merged into one frame keyed on the generic
# ``e`` (entity) or ``p`` (process) dim.

def _e_period_param_union(source: "InputSource",
                            parameter_name: str,
                            *,
                            classes: tuple[str, ...] = ("unit", "node",
                                                          "connection"),
                            filter_zero: bool = False,
                            period_filter: pl.DataFrame | None = None,
                            need_periods: "PeriodNeed | None" = None,
                            methods: "frozenset[str] | None" = None,
                            limit_side: str | None = None,
                            ) -> Param | None:
    """Union ``parameter_name`` across the supplied entity classes into a
    single ``Param(("e", "d"), [...])`` frame.

    Δ.17c-Tier2 — each per-class call routes through
    :func:`._param_shapes.resolve_param_shape` +
    :func:`._param_shapes.broadcast_to_period`.  This:

    * carries silent-default ``index_name`` disambiguation
      (spinedb_api's ``"x"`` resolves structurally via the
      ``{SCALAR, MAP_PERIOD}`` allow-list at depth 1; value-domain
      probing kicks in if the labels are still ambiguous), and
    * promotes scalar-authored parameters to ``(e, d)`` via the
      period filter (the pre-migration path silently dropped these
      because ``period_col`` was ``None``).

    Each per-class ``broadcast_to_period`` call aliases the source's
    ``name`` column to the union ``e`` axis (``cast_frame_axes``
    resolves ``"e"`` to the entity-union Enum), so the per-class
    Param frames concat cleanly along the union vocabulary.

    ``period_filter`` is REQUIRED for scalar-authored sources (the
    SCALAR branch in :func:`broadcast_to_period` cross-joins with the
    period axis to emit ``(e, d)``).  Callers that don't have a period
    filter on hand should default to passing the active solve's ``dt``
    frame, mirroring Phase 1's pdGroup pattern.

    With ``need_periods``, a period map of an entity whose ``invest_method``
    is one of ``methods`` must cover those periods (the solve's investment
    periods).  The check runs per class, so the error names the right class
    (:func:`require_period_coverage`).

    ``limit_side`` marks the limit (:func:`check_limit_values`): a maximum (``"upper"``) keeps its ``inf`` rows (the
    model leaves the row of that period out and the variable bound reads no limit), a minimum (``"lower"``, zero
    rows dropped) drops its ``-inf`` rows, which set no floor, as 0 does.
    """
    parts: list[pl.LazyFrame] = []
    for cls in classes:
        resolved = resolve_param_shape(
            source, cls, parameter_name, period_filter=period_filter)
        active = (_names_with_method(source, cls, "invest_method", methods)
                  if methods is not None and _gate_needed(need_periods, resolved) else None)
        part = require_period_coverage(
            resolved, "e", period_filter, entity_class=cls, parameter_name=parameter_name,
            need_periods=need_periods, active=active, filter_zero=filter_zero, limit_side=limit_side,
            drop_no_limit=limit_side == "lower")
        if part is None:
            continue
        # ``broadcast_to_period`` returns a Param whose dims are either
        # ``(e, d)`` (MAP_PERIOD or SCALAR-broadcast) or ``(e,)`` (SCALAR
        # with no period_filter — guarded against above).  For the
        # Tier-2 union we require the (e, d) shape; the SCALAR-without-
        # period-filter case is caller error (helpers below always pass
        # period_filter=dt).
        if part.dims != ("e", "d"):
            raise FlexToolConfigError(
                f"_e_period_param_union expected ('e', 'd') dims from "
                f"class {cls!r} on parameter {parameter_name!r}; got "
                f"{part.dims}.  Pass a non-empty period_filter when "
                "calling the ed_* helpers."
            )
        lf = part.frame
        if not isinstance(lf, pl.LazyFrame):
            lf = lf.lazy()
        parts.append(lf.select("e", "d", "value"))
    if not parts:
        return None
    out = pl.concat(parts).collect()
    if out.height == 0:
        return None
    return Param(("e", "d"), out.lazy().sort("e", "d"))


def ed_invest_max_period_from_source(source: "InputSource",
                                       period_filter: pl.DataFrame | None = None,
                                       *,
                                       need_periods: "PeriodNeed | None" = None,
                                       ) -> Param | None:
    """``unit/node/connection.invest_max_period`` 1d_map(period) →
    ``Param(("e", "d"))``.  CSV path keeps zero rows (per
    ``_read_period_cap``); we preserve that.

    Δ.17c-Tier2 — uses ``resolve_param_shape`` + ``broadcast_to_period``
    per class via :func:`_e_period_param_union`.
    """
    return _e_period_param_union(source, "invest_max_period",
                                    filter_zero=False,
                                    period_filter=period_filter,
                                    need_periods=need_periods,
                                    methods=_INVEST_PERIOD_METHODS,
                                    limit_side="upper")


def ed_divest_max_period_from_source(source: "InputSource",
                                       period_filter: pl.DataFrame | None = None,
                                       *,
                                       need_periods: "PeriodNeed | None" = None,
                                       ) -> Param | None:
    """Δ.17c-Tier2 — see :func:`ed_invest_max_period_from_source`."""
    return _e_period_param_union(source, "retire_max_period",
                                    filter_zero=False,
                                    period_filter=period_filter,
                                    need_periods=need_periods,
                                    methods=_DIVEST_PERIOD_METHODS,
                                    limit_side="upper")


def ed_invest_min_period_from_source(source: "InputSource",
                                       period_filter: pl.DataFrame | None = None,
                                       *,
                                       need_periods: "PeriodNeed | None" = None,
                                       ) -> Param | None:
    """CSV path drops zero rows (``_read_e_d_param``).
    Δ.17c-Tier2 — see :func:`ed_invest_max_period_from_source`.
    """
    return _e_period_param_union(source, "invest_min_period",
                                    filter_zero=True,
                                    period_filter=period_filter,
                                    need_periods=need_periods,
                                    methods=_INVEST_PERIOD_METHODS,
                                    limit_side="lower")


def ed_divest_min_period_from_source(source: "InputSource",
                                       period_filter: pl.DataFrame | None = None,
                                       *,
                                       need_periods: "PeriodNeed | None" = None,
                                       ) -> Param | None:
    """Δ.17c-Tier2 — see :func:`ed_invest_max_period_from_source`."""
    return _e_period_param_union(source, "retire_min_period",
                                    filter_zero=True,
                                    period_filter=period_filter,
                                    need_periods=need_periods,
                                    methods=_DIVEST_PERIOD_METHODS,
                                    limit_side="lower")


def ed_cumulative_max_capacity_from_source(source: "InputSource",
                                             period_filter: pl.DataFrame | None = None,
                                             *,
                                             need_periods: "PeriodNeed | None" = None,
                                             ) -> Param | None:
    """An explicit ``cumulative_max_capacity = 0`` (a phase-out year) must bind, so zero rows are kept
    (``filter_zero=False``); ``check_max_cap`` (FA-12) then tells a genuinely
    missing period apart from an authored zero.  See :func:`ed_invest_max_period_from_source`."""
    return _e_period_param_union(source, "cumulative_max_capacity",
                                    filter_zero=False,
                                    period_filter=period_filter,
                                    need_periods=need_periods,
                                    methods=_CUMULATIVE_METHODS,
                                    limit_side="upper")


def ed_cumulative_min_capacity_from_source(source: "InputSource",
                                             period_filter: pl.DataFrame | None = None,
                                             *,
                                             need_periods: "PeriodNeed | None" = None,
                                             ) -> Param | None:
    """Δ.17c-Tier2 — see :func:`ed_invest_max_period_from_source`."""
    return _e_period_param_union(source, "cumulative_min_capacity",
                                    filter_zero=True,
                                    period_filter=period_filter,
                                    need_periods=need_periods,
                                    methods=_CUMULATIVE_METHODS,
                                    limit_side="lower")


def _with_label_steps(dt: "pl.DataFrame | None", label_steps: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """``dt`` plus the ``(d, t)`` rows of the period labels (cast to ``dt``'s dtypes); ``dt`` without labels."""
    if dt is None or label_steps is None or label_steps.height == 0:
        return dt
    base = dt.select("d", "t")
    extra = label_steps.select(pl.col("d").cast(pl.Utf8).cast(base.schema["d"], strict=False),
                               pl.col("t").cast(pl.Utf8).cast(base.schema["t"], strict=False))
    return pl.concat([base, extra]).unique(maintain_order=True)


def _invest_period_need(flex_data: object, dt: "pl.DataFrame | None", dt_invest: "pl.DataFrame | None",
                        active_solve: str | None) -> PeriodNeed:
    """The investment periods of the solve (``flex_data.period_invest``, with the branch periods) that the
    period filter of the investment limits (``dt_invest``) keeps; empty without investment periods and in a roll
    (it builds no investment and no capacity margin, ``_group_slack._capacity_margin_periods``)."""
    period_invest = getattr(flex_data, "period_invest", None)
    invest_periods = (_periods_of(period_invest)
                      if period_invest is not None and not getattr(flex_data, "solve_is_rolling", False) else set())
    return PeriodNeed(frozenset(invest_periods & _periods_of(dt_invest)), "invest", active_solve)


def require_invest_period_coverage(source: "InputSource", flex_data: object, active_solve: str | None) -> None:
    """The period check of ``invest_max_period`` / ``invest_min_period`` (unit, node, connection and group) of
    a model with a construction lead time, once the solve's lead-time sets are built.

        online[e] = { d ∈ dt_invest.d : (e, o, d) ∈ edd_invest_commission }        (e an entity)
        online[g] = ∪_{e : (g, e) ∈ group_entity} online[e]                     (g a group)

    A per-period investment limit applies in the period ``d`` in which an investment starts to operate
    (``model/_lead_time.period_limit``, ``_cumulative_invest._group_period_limit_online``: the rows are the
    ``d`` of ``edd_invest_commission``, ``(e, o, o)`` for a decision without a lead time), so a period map must
    cover ``online`` and not the decision periods.  Without lead-time rows in the solve (no decision of it has
    a lead time) the rows are the investment periods, as checked in pass 1b of a model without a lead time.
    No-op for a model without a lead time (pass 1b checked it) or a solve without investment periods.
    """
    if not _construction_lag_configured(source):
        return
    dt = getattr(flex_data, "dt", None)
    dt_invest = _with_label_steps(dt, getattr(flex_data, "label_steps", None))
    need_invest = _invest_period_need(flex_data, dt, dt_invest, active_solve)
    if not need_invest:
        return
    commission = getattr(flex_data, "edd_invest_commission", None)
    if commission is None or commission.height == 0:
        need_e = need_g = need_invest
    else:
        keep = _periods_of(dt_invest)
        online: dict[str, set[str]] = {}
        for e, d in commission.select(pl.col("e").cast(pl.Utf8), pl.col("d").cast(pl.Utf8)).unique().iter_rows():
            if d in keep:
                online.setdefault(e, set()).add(d)
        groups: dict[str, set[str]] = {}
        members = group_entity(source)
        if members.height > 0:
            for g, e in members.select(pl.col("g").cast(pl.Utf8), pl.col("e").cast(pl.Utf8)).iter_rows():
                if e in online:
                    groups.setdefault(g, set()).update(online[e])
        need_e = PeriodNeed({e: frozenset(v) for e, v in online.items()}, "online", active_solve)
        need_g = PeriodNeed({g: frozenset(v) for g, v in groups.items()}, "online", active_solve)
    ed_invest_max_period_from_source(source, period_filter=dt_invest, need_periods=need_e)
    ed_invest_min_period_from_source(source, period_filter=dt_invest, need_periods=need_e)
    p_group_invest_max_period_from_source(source, period_filter=dt_invest, need_periods=need_g)
    p_group_invest_min_period_from_source(source, period_filter=dt_invest, need_periods=need_g)
