"""User constraints: the constant (and its no-limit rows), the fees, the period-total method, the sense and the
per-(node | process, constraint) coefficients.

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._param_shapes import Shape, resolve_param_shape
from flextool.engine.input._limit_coverage import (
    check_limit_values,
    no_limit_keys,
    without_no_limit_rows,
    PeriodNeed,
    require_period_coverage,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess.params._direct._common import _periods_of

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


def p_constraint_constant_from_source(source: "InputSource",
                                      period_filter: pl.DataFrame | None = None,
                                      *,
                                      active_solve: str | None = None,
                                      ) -> Param | None:
    """``constraint.constant`` → ``Param(("cn",))`` when every constraint has a
    constant, else ``Param(("cn", "d"))``.

    Default ``0.0`` — broadcast to every constraint via the source.  A period
    map is resolved per constraint (``resolve_param_shape`` keeps the spread
    scalar default of the other constraints as null-period rows, which
    ``broadcast_to_period`` repeats over the solve's periods).  A period map
    must cover every period of ``period_filter``; a missing period is an
    error, as a user constraint has no other right-hand side for it
    (:func:`require_period_coverage`).

    The constraint axis uses the column name ``cn`` (not ``c``) to avoid
    collision with the commodity axis — see
    ``schemas/flextool_axis_contract.json`` review note ``c_collision``.

    The constraints with ``constraint_period_method`` window_total are read on their own (their constant may be a
    time series: ``params/_window_limits``); here their values are left out, and a time series on another
    constraint is an error naming it.
    """
    from flextool.engine.input._param_shapes import _view_without
    from flextool.engine.preprocess.params._window_limits import window_total_constraints

    window_cns = window_total_constraints(source)
    _check_constant_time_series(source, window_cns)
    if window_cns:
        source = _view_without(source, "constraint", "constant", frozenset((cn,) for cn in window_cns),
                               "window_total_others")
    resolved = resolve_param_shape(source, "constraint", "constant", period_filter=period_filter,
                                   shapes=frozenset({Shape.SCALAR, Shape.MAP_PERIOD}))
    if resolved is None or resolved.frame is None or resolved.frame.height == 0:
        return None
    if resolved.shape == Shape.SCALAR:
        df = source.parameter("constraint", "constant")
        return Param(("cn",),
                     df.lazy().rename({"name": "cn"}).select("cn", "value"))
    out = require_period_coverage(resolved, "cn", period_filter, entity_class="constraint",
                                  parameter_name="constant",
                                  need_periods=PeriodNeed(frozenset(_periods_of(period_filter)), "solve",
                                                          active_solve))
    if out is None or period_filter is None or period_filter.height == 0:
        return out
    frame = out.frame.collect() if isinstance(out.frame, pl.LazyFrame) else out.frame
    return Param(("cn", "d"), frame.lazy())


def _check_constant_time_series(source: "InputSource", window_cns: list[str]) -> None:
    """A ``constraint.constant`` with a ``time`` level on a constraint whose constraint_period_method is not
    window_total: error naming the constraints (their rows have no window whose first step picks the value)."""
    paths = getattr(source, "parameter_entity_label_paths", None)
    if paths is None:
        return
    try:
        labelled = paths("constraint", "constant")
    except KeyError:
        return
    bad = sorted(ent[0] for ent, path in labelled.items()
                 if ent[0] not in window_cns and any(str(lbl).strip().lower() == "time" for lbl in path))
    if bad:
        raise FlexToolConfigError(
            f"constraint {', '.join(repr(cn) for cn in bad)}: the constant is a time series, which only a constraint "
            "with constraint_period_method window_total takes (the value at each window's first step). Give a "
            "constant or a period map.")


def apply_constraint_no_limit(source: "InputSource", flex_data: object) -> None:
    """A user constraint whose constant is ``inf`` (``less_than``) or ``-inf`` (``greater_than``) in a period has no
    row in that period: the period leaves ``cdt_le`` / ``cdt_ge`` and the constant.

        side(cn) = upper  if sense(cn) = less_than;   lower  if greater_than;   none  if equal (or no sense)
        drop     = { (cn, d) : constant[cn(, d)] = no_limit_value(side(cn)) }       removed from cdt_le / cdt_ge
                                                                                     and p_constraint_constant
        raise FlexToolConfigError   if constant[cn(, d)] = ±inf otherwise (an equal constraint, the other
                                    infinity): such a row can never hold
        warn (check_limit_values)   if a less_than / greater_than constant is finite with |v| ≥ 1e15

    A constant (no period) applies to every period, so an infinite one leaves the constraint out of the solve.
    """
    const = getattr(flex_data, "p_constraint_constant", None)
    if const is None:
        return
    frame = const.frame.collect() if isinstance(const.frame, pl.LazyFrame) else const.frame
    senses = dict(constraint_sense_from_source(source).select(pl.col("cn").cast(pl.Utf8),
                                                              pl.col("sense").cast(pl.Utf8)).iter_rows())
    side_of = {"less_than": "upper", "greater_than": "lower"}
    cn_u = pl.col("cn").cast(pl.Utf8)
    value = pl.col("value").cast(pl.Float64, strict=False)
    for sense, side in side_of.items():
        cns = sorted(cn for cn, x in senses.items() if x == sense)
        if cns:
            check_limit_values(Param(const.dims, frame.filter(cn_u.is_in(cns)).lazy()), ("cn",),
                               entity_class="constraint", parameter_name="constant", side=side)
    inf_rows = frame.filter(value.is_infinite())
    if inf_rows.height == 0:
        return
    bad = sorted({str(cn) for cn, v in inf_rows.select(cn_u, value).iter_rows()
                  if side_of.get(senses.get(str(cn), "")) is None})
    if bad:
        raise FlexToolConfigError(
            "; ".join(f"constraint '{cn}', parameter 'constant'" for cn in bad)
            + f": the constant is inf or -inf, but the constraint's sense is "
              f"{', '.join(sorted({senses.get(cn, 'not given') for cn in bad}))}. An infinite constant means no "
              "limit only for a less_than (inf) or greater_than (-inf) constraint.")
    drop: list[pl.DataFrame] = []
    for sense, side in side_of.items():
        cns = sorted(cn for cn, x in senses.items() if x == sense)
        part = Param(const.dims, frame.filter(cn_u.is_in(cns)).lazy())
        keys = no_limit_keys(part, side)
        if keys is not None:
            drop.append(keys)
        field = "cdt_le" if sense == "less_than" else "cdt_ge"
        rows = getattr(flex_data, field, None)
        if rows is not None:
            setattr(flex_data, field, without_no_limit_rows(rows, part, side))
    if drop:
        dropped = Param(const.dims, pl.concat(drop).with_columns(value=pl.lit(float("inf"))).lazy())
        kept = without_no_limit_rows(frame, dropped, "upper")
        # Kept also when empty: the user-constraint feature needs the field while it has other data.
        flex_data.p_constraint_constant = Param(const.dims, kept.lazy())


#: The sides of a user constraint that its sense makes hard (the others are free): a fee makes a side priced.
CONSTRAINT_HARD_SIDES: dict[str, tuple[str, ...]] = {
    "equal": ("above", "below"), "less_than": ("above",), "greater_than": ("below",),
}


def apply_constraint_fees(source: "InputSource", flex_data: object, dt: "pl.DataFrame | None") -> None:
    """``constraint.fee_above`` / ``fee_below`` → ``p_constraint_fee_<side>`` and ``..._quantity``
    (:func:`params._fees.fee_from_source`; None without a fee on that side).  A fee of 0 on an unlimited tier of a
    side the constraint's sense makes hard (``CONSTRAINT_HARD_SIDES``) makes the limit free there: warning W-0597."""
    from flextool.engine.preprocess.params._fees import fee_from_source, free_tier_keys

    senses = dict(constraint_sense_from_source(source).select(pl.col("cn").cast(pl.Utf8),
                                                              pl.col("sense").cast(pl.Utf8)).iter_rows())
    free: list[tuple[str, str]] = []
    for side in ("above", "below"):
        fee = fee_from_source(source, "constraint", f"fee_{side}", "cn", dt)
        setattr(flex_data, f"p_constraint_fee_{side}", None if fee is None else fee[0])
        setattr(flex_data, f"p_constraint_fee_{side}_quantity", None if fee is None else fee[1])
        if fee is None:
            continue
        free += [(cn, side) for cn in free_tier_keys(fee, ["cn"]).get_column("cn").to_list()
                 if side in CONSTRAINT_HARD_SIDES.get(senses.get(cn, "equal"), ())]
    if free:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0597", [cn for cn, _side in free], per_run=True,
                                  details={cn: f"fee_{side} 0" for cn, side in free})


def constraint_period_total_from_source(source: "InputSource") -> pl.DataFrame | None:
    """``constraint.constraint_period_method`` → the ``(cn,)`` set of the constraints with ``period_total`` (one
    annualised row per period, ``_eq_user_constraints``); None when no constraint has it (the default
    ``per_timestep`` everywhere)."""
    df = source.parameter("constraint", "constraint_period_method")
    if df.height == 0:
        return None
    out = (df.filter(pl.col("value").cast(pl.Utf8) == "period_total")
           .select(pl.col("name").cast(pl.Utf8).alias("cn")).unique(maintain_order=True))
    return out if out.height > 0 else None


def check_period_total_state_terms(period_total: pl.DataFrame | None, state_coef: "Param | None") -> None:
    """Raise when a ``period_total`` constraint has a ``constraint_state_coeff``: a storage state summed over the
    period's time steps (MWh·h) has no meaning next to the period's energy (MWh per year)."""
    if period_total is None or state_coef is None:
        return
    frame = state_coef.frame.collect() if isinstance(state_coef.frame, pl.LazyFrame) else state_coef.frame
    bad = (frame.select(pl.col("cn").cast(pl.Utf8), pl.col("n").cast(pl.Utf8))
           .join(period_total, on="cn", how="semi").sort("cn", "n"))
    if bad.height:
        pairs = ", ".join(f"{cn} (node {n})" for cn, n in bad.iter_rows())
        raise FlexToolConfigError(
            f"User constraints with constraint_period_method period_total cannot have a constraint_state_coeff: "
            f"{pairs}. A storage state summed over the time steps of a period is not an energy. Use "
            "constraint_period_method per_timestep for a constraint on storage states.")


def constraint_sense_from_source(source: "InputSource") -> pl.DataFrame:
    """Return the constraint sense set as ``[cn, sense]``.  Empty frame
    if no constraints carry a ``sense`` value (None-default policy).
    """
    df = source.parameter("constraint", "sense")
    if df.height == 0:
        return pl.DataFrame(schema={"cn": pl.Utf8, "sense": pl.Utf8})
    return df.lazy().rename({"name": "cn", "value": "sense"}).select("cn", "sense").collect()


# ---------------------------------------------------------------------------
# Helpers for FlexData-field-targeted overrides


# Accepted ``Map.index_name`` labels for the per-entity constraint-coef
# parameters.  ``"constraint"`` is what ``model_builder`` writes; ``"x"``
# is spinedb_api's default when a Map is authored without an explicit
# ``index_name``.  Anything else indicates a Spine authoring mistake
# (typo, wrong axis label) and is surfaced loudly with the offending
# entity rows so the user can fix the DB.
_CONSTRAINT_INDEX_LABELS = ("constraint", "x")


def _resolve_constraint_index_col(
    df: pl.DataFrame,
    *,
    parameter_name: str,
    entity_class: str,
) -> str:
    """Identify the Map's constraint-axis column in *df* (the frame
    returned by :meth:`InputSource.parameter`).

    Raises a clear ``ValueError`` naming the parameter, entity_class,
    offending column name, and the entity rows that carry the bad Map
    so the user can locate and fix it in Spine.
    """
    extras = [c for c in df.columns if c not in ("name", "value")]
    if len(extras) == 1 and extras[0] in _CONSTRAINT_INDEX_LABELS:
        return extras[0]
    accepted = ", ".join(repr(s) for s in _CONSTRAINT_INDEX_LABELS)
    entities = df.get_column("name").unique().to_list() if "name" in df.columns else []
    entities_repr = ", ".join(repr(e) for e in entities[:10])
    if len(entities) > 10:
        entities_repr += f", … (+{len(entities) - 10} more)"
    raise ValueError(
        f"Unrecognised Map index column(s) {extras!r} in parameter "
        f"{parameter_name!r} of entity_class {entity_class!r} "
        f"(affected entities: [{entities_repr}]). "
        f"Expected a 1-D Map with index_name in {{{accepted}}}; "
        f"set Map.index_name to 'constraint' in Spine."
    )


def _node_constraint_coef(source: "InputSource", parameter_name: str) -> Param | None:
    """Return ``Param(("n", "cn"), [n, cn, value])`` for a per-(node,
    constraint) coefficient parameter.  ``None`` if the DB has no rows.

    The constraint axis column is named ``cn`` to disambiguate from the
    commodity axis column ``c`` (the contract's ``c_collision`` decision).
    """
    try:
        df = source.parameter("node", parameter_name)
    except KeyError:
        # Older DBs may not define the parameter on the ``node`` class
        # at all (rather than just having zero rows).  Treat the same.
        return None
    if df.height == 0:
        return None
    c_col = _resolve_constraint_index_col(
        df, parameter_name=parameter_name, entity_class="node")
    return Param(
        ("n", "cn"),
        df.lazy()
          .rename({"name": "n", c_col: "cn"})
          .select("n", "cn", "value")
    )


def _process_constraint_coef(source: "InputSource",
                              parameter_name: str) -> Param | None:
    """Union the per-(process, constraint) coefficient across the unit +
    connection classes (the ``process`` superclass in flextool's CSV
    output).  ``None`` if neither contributes a row.
    """
    parts: list[pl.LazyFrame] = []
    for cls in ("unit", "connection"):
        try:
            df = source.parameter(cls, parameter_name)
        except KeyError:
            continue
        if df.height == 0:
            continue
        c_col = _resolve_constraint_index_col(
            df, parameter_name=parameter_name, entity_class=cls)
        parts.append(
            df.lazy()
              .rename({"name": "p", c_col: "cn"})
              .select("p", "cn", "value")
        )
    if not parts:
        return None
    return Param(("p", "cn"), pl.concat(parts).sort("p", "cn"))
