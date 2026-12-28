"""Storage helpers that several storage families read: the states an upper-level solve fixes, the start
decisions of the solve, the storage_roll_end rows and the storage notices."""

import polars as pl
from flextool.engine.model import _extend
from flextool.engine.input._axis_enums import rename_to_axis
from flextool.engine.model._common import _has_rows
from flextool.engine.model._run_totals import branch_anchors
from flextool.engine.model.core._context import _Build


def _nested_nodes(b: _Build, *, with_price: bool) -> "pl.DataFrame | None":
    """``(n,)`` Utf8: the nodes an upper-level solve fixes at the horizon end of this solve (_nested_fixed_end at a
    step of a last period, ``period_last``): the end conditions of the horizon (the matching end, fix_end, the
    reference value) yield to that fix.  A node fixed only at the end of an earlier period keeps them."""
    steps = _nested_fixed_end(b, with_price=with_price)
    if steps is None or not _has_rows(b.d.period_last):
        return None
    last = b.d.period_last.select(pl.col("d").cast(pl.Utf8)).unique()
    nodes = steps.join(last, on="d", how="semi").select("n").unique()
    return nodes if nodes.height > 0 else None


def _period_end_steps(d) -> "pl.DataFrame | None":
    """``(n, d, t)`` of ``nodeState_last_dt``: the last step in the solve of each period, where an upper-level
    fix_quantity / fix_usage applies: the horizon end in the last periods (``period_last``) and the real end of every
    other period, which ends inside the solve.  A split realization roll's period label (``labels_with_steps``: the
    roll's jump steps of a period whose tail its branch periods hold) is left out: its last step is not the end of
    the period.  None without rows."""
    last = d.nodeState_last_dt
    if not _has_rows(last):
        return None
    from flextool.engine.preprocess._step_relations import labels_with_steps

    last_periods = set(str(x) for x in d.period_last["d"].to_list()) if _has_rows(d.period_last) else set()
    labels = sorted(set(labels_with_steps(d)) - last_periods)
    if labels:
        last = last.filter(~pl.col("d").cast(pl.Utf8).is_in(labels))
    return last if last.height > 0 else None


def _start_decision_periods(b: _Build) -> dict[str, set[str]]:
    """``{node: {periods}}``: the periods in which this solve decides storage capacity of the node: an investment
    (nd_invest_set) or a life extension (``_extend.options``: the extended cohort starts to operate there).  A start
    in such a period is on capacity the solve decides, so it is not an endowment (fix_start_energy and
    node_in_service count the extended capacity too).  With each period its forecast branch periods: a decision for
    all forecasts stands on the period, while the first steps of a fan in the start period are on its branch periods."""
    d = b.d
    out: dict[str, set[str]] = {}
    frames = [d.nd_invest_set] if b.has_invest_n and _has_rows(d.nd_invest_set) else []
    extend = _extend.options(d, "n")
    if extend is not None:
        frames.append(extend)
    for frame in frames:
        for n, p in frame.select(pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8)).unique().iter_rows():
            out.setdefault(n, set()).add(p)
    anchors = branch_anchors(d)
    return {n: ps | {branch for branch, p in anchors.items() if p in ps} for n, ps in out.items()}


def _invest_at_start_nodes(b: _Build, nodes: "pl.DataFrame | None", periods: list[str]) -> set[str]:
    """The ``nodes`` (n) whose capacity this solve decides (invests in or extends, :func:`_start_decision_periods`)
    during one of ``periods`` (the periods the chain or the solve starts in): their capacity at the start, so also
    a fix_start start, is a decision of the solve."""
    if nodes is None:
        return set()
    names = set(str(n) for n in nodes["n"].to_list())
    wanted = set(periods)
    return {n for n, ps in _start_decision_periods(b).items() if n in names and ps & wanted}


def _fix_quantity_target(b: _Build) -> "pl.DataFrame | None":
    """``(n, d, t, value)``: the storage state (MWh) an upper-level solve fixes at the end of every period of the solve
    (:func:`_period_end_steps`: the horizon end in the last periods, the real end of the others;
    node_balance_fix_quantity_eq_lower): the upper level at the matching step (``fix_storage_quantity``), restated at
    the horizon end (:func:`_restated`), or the level plan of a representative-period upper solve at the horizon end
    (:func:`_plan_target`); None when the solve has no such fix."""
    d = b.d
    plan = _plan_target(b)
    ends = _period_end_steps(d)
    if not (b.has_storage
            and _has_rows(d.n_fix_storage_quantity)
            and _has_rows(d.ndt_fix_storage_quantity)
            and _has_rows(d.dtt_timeline_matching)
            and d.period_branch is not None
            and d.period_last is not None
            and d.p_fix_storage_quantity is not None
            and d.p_state_unitsize is not None
            and ends is not None):
        return plan
    target = (d.n_fix_storage_quantity
              .join(d.p_fix_storage_quantity.frame.pipe(rename_to_axis, {"d": "d_upper", "t": "t_upper"}),
                    on="n", how="inner")
              .join(d.period_branch, on="d_upper", how="inner")
              .join(d.dtt_timeline_matching, on=["d", "t_upper"], how="inner")
              .join(ends, on=["n", "d", "t"], how="inner")
              # Fixed summation order: the joins above leave row order unspecified.
              .sort(["n", "d", "t", "d_upper", "t_upper"])
              .group_by(["n", "d", "t"], maintain_order=True)
              .agg(pl.col("value").sum())
              .select("n", "d", "t", "value"))
    target = _restated(d, target, "fix_quantity")
    if plan is not None:
        target = pl.concat([target, plan.join(target.select("n"), on="n", how="anti")], how="vertical")
    return target if target.height > 0 else None


def _plan_target(b: _Build) -> "pl.DataFrame | None":
    """``(n, d, t, value)``: the level (MWh) a representative-period upper solve planned for the horizon end of
    this solve (``storage_roll_end`` ``plan_fix_quantity``, _run_model._nested_storage._nested_end_rows), at the
    last step of each last period, clipped (:func:`_clip`, warning W-0645); None when there is none."""
    return _warned(b, _clip(b.d, _at_horizon_end(b.d, "plan_fix_quantity"))) if b.has_storage else None


def _at_horizon_end(d, kind: str) -> "pl.DataFrame | None":
    """``(n, d, t, plan)``: the ``storage_roll_end`` rows of ``kind`` (n, value) at the last step of each last
    period of the solve (nodeState_last_dt ∩ period_last); None when there are none."""
    rows = _roll_end_rows(d, (kind,))
    if rows is None or d.period_last is None or d.nodeState_last_dt is None:
        return None
    planned = rows.select(_n=pl.col("n").cast(pl.Utf8), plan=pl.col("value").cast(pl.Float64))
    out = (d.nodeState_last_dt.join(d.period_last, on="d", how="inner")
           .with_columns(_n=pl.col("n").cast(pl.Utf8))
           .join(planned, on="_n", how="inner")
           .select("n", "d", "t", "plan"))
    return out if out.height > 0 else None


def _at_period_end(d, kind: str) -> "pl.DataFrame | None":
    """``(n, d, t, plan)``: the ``storage_roll_end`` rows of ``kind`` (n, value, period) at the node's last step of
    that period in the solve (nodeState_last_dt; the cascade writes them for periods whose last step the horizon
    holds); None when there are none."""
    sre = getattr(d, "storage_roll_end", None)
    # storage_roll_end (n, kind, value, period): the loader always gives it the period column (_load_storage).
    if not _has_rows(sre) or d.nodeState_last_dt is None:
        return None
    rows = (sre.filter((pl.col("kind") == kind) & pl.col("period").is_not_null())
            .select(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("period").cast(pl.Utf8),
                    plan=pl.col("value").cast(pl.Float64)))
    if rows.height == 0:
        return None
    out = (d.nodeState_last_dt.with_columns(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8))
           .join(rows, on=["_n", "_d"], how="inner")
           .select("n", "d", "t", "plan"))
    return out if out.height > 0 else None


def _clip(d, planned: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """``(n, d, t, plan, cap, value)``: the planned levels ``planned`` (n, d, t, plan; MWh) and ``value`` clipped to
    [0, the storage capacity in the period] (``cap`` = ``p_state_upper`` × ``state_unitsize``); None when
    ``planned`` is None."""
    if planned is None:
        return None
    if d.p_state_upper is None or d.p_state_unitsize is None:
        return planned.with_columns(cap=pl.lit(None, dtype=pl.Float64), value=pl.col("plan"))
    upper = d.p_state_upper.frame.select(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8),
                                         upper=pl.col("value").cast(pl.Float64))
    unitsize = d.p_state_unitsize.frame.select(_n=pl.col("n").cast(pl.Utf8), us=pl.col("value").cast(pl.Float64))
    return (planned.with_columns(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8))
            .join(upper, on=["_n", "_d"], how="left")
            .join(unitsize, on="_n", how="left")
            .with_columns(cap=pl.col("upper") * pl.col("us").fill_null(1.0))
            .with_columns(value=pl.max_horizontal(pl.lit(0.0), pl.min_horizontal("plan", pl.col("cap")
                                                                                   .fill_null(pl.col("plan")))))
            .sort("_n", "_d", pl.col("t").cast(pl.Utf8))
            .select("n", "d", "t", "plan", "cap", "value"))


def _warned(b: _Build, clipped: "pl.DataFrame | None") -> "pl.DataFrame | None":
    """``(n, d, t, value)`` of :func:`_clip`, with warning W-0645 for the nodes whose level the clipping changes by
    more than 1e-6 · max(1, level)."""
    if clipped is None:
        return None
    off = clipped.filter((pl.col("plan") - pl.col("value")).abs() > 1e-6 * pl.max_horizontal(
        pl.lit(1.0), pl.col("plan").abs()))
    if off.height > 0:
        from flextool import run_warnings
        names = off.select(pl.col("n").cast(pl.Utf8), "plan", "cap", "value")
        run_warnings.warn_grouped(
            "W-0645", sorted(set(names["n"].to_list())), solve=b.solve_name,
            details={n: f"planned {p:.6g} MWh, capacity {c if c is not None else 0.0:.6g} MWh, clipped by "
                        f"{p - v:.6g} MWh" for n, p, c, v in names.iter_rows()})
    return clipped.select("n", "d", "t", "value")


def _follow_floor_rows(d) -> "pl.DataFrame | None":
    """:func:`_clip` of the follow_quantity floors (``storage_roll_end`` ``follow_floor``)."""
    return _clip(d, _at_period_end(d, "follow_floor"))


def _follow_target_rows(d) -> "pl.DataFrame | None":
    """:func:`_clip` of the follow_quantity horizon-end targets (``storage_roll_end`` ``follow_quantity``) where no
    floor is on the same step."""
    target = _clip(d, _at_horizon_end(d, "follow_quantity"))
    floor = _follow_floor_rows(d)
    if target is not None and floor is not None:
        target = _without_steps(target, floor.select(pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8),
                                                     pl.col("t").cast(pl.Utf8)))
    return target if target is not None and target.height > 0 else None


def _follow_floor(b: _Build) -> "pl.DataFrame | None":
    """``(n, d, t, value)``: the hard floor (MWh) of the follow_quantity nodes (``storage_roll_end`` ``follow_floor``:
    the planned level at the end of a period whose end the horizon holds, for a storage bound over periods, and at the
    end of the model), clipped (W-0645); storage_follow_quantity_floor.  None when there is none."""
    return _warned(b, _follow_floor_rows(b.d)) if b.has_storage else None


def _follow_target(b: _Build) -> "pl.DataFrame | None":
    """``(n, d, t, value)``: the planned level (MWh) a follow_quantity node reaches at the horizon end or pays a
    shortfall for (``storage_roll_end`` ``follow_quantity``), clipped (W-0645), where no floor
    (:func:`_follow_floor`) is on the same step; storage_follow_quantity_ge.  None when there is none."""
    return _warned(b, _follow_target_rows(b.d)) if b.has_storage else None


def plan_report(d) -> "pl.DataFrame | None":
    """``(n, d, t, parameter, value)``, all keys Utf8: what the upper solve's plan set at the horizon ends and
    period ends of the solve of ``d`` (MWh): ``target`` (fix_quantity from a level plan, or follow_quantity),
    ``floor`` (follow_quantity) and ``clipped`` (the planned level less the target or floor used); the result table
    storage_plan_dt_ep (``process_outputs.read_highs_solution.write_v_storage_plan``).  None without any."""
    parts = []
    for parameter, frame in (("target", _clip(d, _at_horizon_end(d, "plan_fix_quantity"))),
                             ("target", _follow_target_rows(d)), ("floor", _follow_floor_rows(d))):
        if frame is None:
            continue
        keys = frame.select(pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8),
                            "plan", "value")
        parts.append(keys.select("n", "d", "t", parameter=pl.lit(parameter), value="value"))
        parts.append(keys.select("n", "d", "t", parameter=pl.lit("clipped"), value=pl.col("plan") - pl.col("value")))
    if not parts:
        return None
    return pl.concat(parts, how="vertical").sort("n", "d", "t", "parameter")


def _follow_price(b: _Build, target: pl.DataFrame) -> pl.DataFrame:
    """``(n, d, t, value)``: the shortfall price (CUR/MWh) of each row of ``target``: the user's
    storage_nested_shortfall_penalty of the node in the period (``storage_roll_end`` ``follow_price``; a period row
    wins over the constant), else half the penalty_up of the node at the step.  Note W-0646 names the
    nodes that take the default; warning W-0647 those whose own price is at or above penalty_up."""
    d = b.d
    keys = target.select("n", "d", "t").with_columns(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8),
                                                     _t=pl.col("t").cast(pl.Utf8))
    penalty = d.p_penalty_up.frame.select(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8),
                                          _t=pl.col("t").cast(pl.Utf8), penalty=pl.col("value").cast(pl.Float64))
    sre = getattr(d, "storage_roll_end", None)
    user = (sre.filter(pl.col("kind") == "follow_price")
            .select(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("period").cast(pl.Utf8),
                    user=pl.col("value").cast(pl.Float64))
            if _has_rows(sre) else
            pl.DataFrame(schema={"_n": pl.Utf8, "_d": pl.Utf8, "user": pl.Float64}))
    by_period = user.filter(pl.col("_d").is_not_null())
    if d.period_branch is not None:
        # A forecast branch period takes the value of the period it branches from (period_branch: d_upper → d).
        branches = d.period_branch.select(_d=pl.col("d_upper").cast(pl.Utf8), _db=pl.col("d").cast(pl.Utf8))
        by_period = (by_period.join(branches, on="_d", how="left")
                     .select("_n", _d=pl.coalesce("_db", "_d"), user="user").unique(subset=["_n", "_d"]))
    constant = user.filter(pl.col("_d").is_null()).select("_n", user_all="user")
    out = (keys.join(penalty, on=["_n", "_d", "_t"], how="left")
           .join(by_period, on=["_n", "_d"], how="left")
           .join(constant, on="_n", how="left")
           .with_columns(own=pl.coalesce("user", "user_all"))
           .with_columns(value=pl.coalesce("own", 0.5 * pl.col("penalty")).fill_null(0.0)))
    from flextool import run_warnings
    run_warnings.note("W-0646", sorted(set(out.filter(pl.col("own").is_null())["_n"].to_list())), solve=b.solve_name)
    high = out.filter(pl.col("own").is_not_null() & pl.col("penalty").is_not_null()
                      & (pl.col("own") >= pl.col("penalty")))
    run_warnings.warn_grouped("W-0647", sorted(set(high["_n"].to_list())), solve=b.solve_name)
    return out.select("n", "d", "t", "value")


def _check_user_end_floor(b: _Build) -> None:
    """Warn (W-0648) where a fix_end / fix_start_end of the user ends the model below the hard floor of a
    follow_quantity node (``storage_roll_end`` ``follow_floor_user_end``): the user's end wins, so the storage ends
    below the upper solve's plan.  Compared with storage_state_end × the existing capacity in the period."""
    d = b.d
    planned = _at_period_end(d, "follow_floor_user_end")
    if planned is None or d.p_state_end is None or d.p_state_upper is None or d.p_state_unitsize is None:
        return
    end = d.p_state_end.frame.select(_n=pl.col("n").cast(pl.Utf8), share=pl.col("value").cast(pl.Float64))
    upper = d.p_state_upper.frame.select(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8),
                                         upper=pl.col("value").cast(pl.Float64))
    unitsize = d.p_state_unitsize.frame.select(_n=pl.col("n").cast(pl.Utf8), us=pl.col("value").cast(pl.Float64))
    rows = (planned.with_columns(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8))
            .join(end, on="_n", how="inner").join(upper, on=["_n", "_d"], how="inner")
            .join(unitsize, on="_n", how="inner")
            .with_columns(user=pl.col("share") * pl.col("upper") * pl.col("us"))
            .filter(pl.col("plan") - pl.col("user") > 1e-6 * pl.max_horizontal(pl.lit(1.0), pl.col("plan").abs())))
    if rows.height > 0:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0648", sorted(set(rows["_n"].to_list())), solve=b.solve_name,
                                  details={n: f"end {u:.6g} MWh, plan {p:.6g} MWh" for n, u, p in
                                           rows.select("_n", "user", "plan").iter_rows()})


def _restated(d, target: pl.DataFrame, kind: str) -> pl.DataFrame:
    """``target`` (n, d, t, value) with the value of each node that ``storage_roll_end`` restates by ``kind``
    (_run_model._nested_storage._nested_end_rows: the upper level interpolated inside an upper step, the cumulative
    fix_usage cap), on the rows of the solve's last periods (``period_last``) only: the restated values are values
    of the horizon end."""
    rows = _roll_end_rows(d, (kind,))
    if rows is None or target.height == 0 or not _has_rows(d.period_last):
        return target
    over = rows.select(pl.col("n").cast(pl.Utf8).alias("_n"), pl.col("value").alias("_v"))
    last = d.period_last.select(pl.col("d").cast(pl.Utf8).alias("_d")).unique().with_columns(_last=pl.lit(True))
    return (target.with_columns(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8))
            .join(over, on="_n", how="left", maintain_order="left")
            .join(last, on="_d", how="left", maintain_order="left")
            .with_columns(value=pl.when(pl.col("_last")).then(pl.coalesce("_v", "value")).otherwise("value"))
            .drop("_n", "_d", "_v", "_last"))


def _fix_usage_target(b: _Build) -> "pl.DataFrame | None":
    """``(n, d, t, value)``: the storage usage (MWh) an upper-level solve caps over every period of the solve, at the
    period's end (:func:`_period_end_steps`; node_storage_usage_fix_le): the upper usage of the windows matched to the
    period, restated at the horizon end (:func:`_restated`) and, in a roll, in its earlier periods
    (:func:`_with_period_caps`); None when the solve has no such cap."""
    d = b.d
    ends = _period_end_steps(d)
    if not (b.has_proc
            and b.has_storage
            and _has_rows(d.n_fix_storage_usage)
            and _has_rows(d.ndt_fix_storage_usage)
            and _has_rows(d.dtt_timeline_matching)
            and d.period_branch is not None
            and d.period_last is not None
            and d.p_fix_storage_usage is not None
            and ends is not None):
        return None
    target = (d.n_fix_storage_usage
              .join(d.p_fix_storage_usage.frame.pipe(rename_to_axis, {"d": "d_upper", "t": "t_upper"}),
                    on="n", how="inner")
              .join(d.period_branch, on="d_upper", how="inner")
              .join(d.dtt_timeline_matching.select("d", "t_upper").unique(), on=["d", "t_upper"], how="inner")
              # On (n, d) only: every window of the period sums onto its last step.
              .join(ends, on=["n", "d"], how="inner")
              # Fixed summation order: the joins above leave row order
              # hash-dependent, which changes the float sum in the last bit.
              .sort(["n", "d", "t", "d_upper", "t_upper"])
              .group_by(["n", "d", "t"], maintain_order=True)
              .agg(pl.col("value").sum())
              .select("n", "d", "t", "value"))
    target = _restated(d, target, "usage_cap")
    target = _with_period_caps(d, target)
    return target if target.height > 0 else None


def _with_period_caps(d, target: pl.DataFrame) -> pl.DataFrame:
    """``target`` (n, d, t, value) with the ``usage_cap_period`` rows of ``storage_roll_end``: the cumulative
    fix_usage cap of a period of a roll before its horizon's last period, at the period's last step in the roll
    (_run_model._nested_storage._nested_end_rows).  It replaces the value of that (n, d) in ``target`` (the upper
    usage of the windows the roll holds of the period, which leaves out what the earlier rolls realised), and adds
    the row where ``target`` has none."""
    sre = getattr(d, "storage_roll_end", None)
    if not _has_rows(sre) or "period" not in sre.columns:
        return target
    extra = (sre.filter((pl.col("kind") == "usage_cap_period") & pl.col("period").is_not_null())
             .select(pl.col("n").cast(pl.Utf8), pl.col("period").cast(pl.Utf8).alias("d"), "value"))
    if extra.height == 0:
        return target
    fixed = d.n_fix_storage_usage.select(pl.col("n").cast(pl.Utf8)).unique()
    last = d.nodeState_last_dt.select(pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8),
                                      pl.col("t").cast(pl.Utf8))
    extra = (extra.join(fixed, on="n", how="semi").join(last, on=["n", "d"], how="inner")
             .select("n", "d", "t", "value").sort("n", "d", "t"))
    if extra.height == 0:
        return target
    schema = target.schema
    keyed = target.with_columns(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8))
    over = extra.select(pl.col("n").alias("_n"), pl.col("d").alias("_d"), pl.col("value").alias("_v"))
    kept = (keyed.join(over, on=["_n", "_d"], how="left", maintain_order="left")
            .with_columns(value=pl.coalesce(pl.col("_v").cast(schema["value"]), "value"))
            .drop("_n", "_d", "_v"))
    added = (extra.join(keyed.select(pl.col("_n").alias("n"), pl.col("_d").alias("d")), on=["n", "d"], how="anti")
             .with_columns([pl.col(c).cast(schema[c], strict=False) for c in ("n", "d", "t")]
                           + [pl.col("value").cast(schema["value"])]))
    return pl.concat([kept, added], how="vertical") if added.height > 0 else kept


def _fix_price_steps(b: _Build) -> "pl.DataFrame | None":
    """``(n, d, t)``: the last step of each last period that an upper-level solve prices for a nested fix_price (the
    storage reference price term values the state there); None when the solve has no such step."""
    d = b.d
    if not (b.has_storage
            and _has_rows(d.ndt_fix_storage_price)
            and _has_rows(d.dtt_timeline_matching)
            and d.period_branch is not None
            and d.period_last is not None
            and d.nodeState_last_dt is not None):
        return None
    steps = (d.ndt_fix_storage_price.pipe(rename_to_axis, {"d": "d_upper", "t": "t_upper"})
             .join(d.period_branch, on="d_upper", how="inner")
             .join(d.dtt_timeline_matching, on=["d", "t_upper"], how="inner")
             .join(d.period_last, on="d", how="inner")
             .join(d.nodeState_last_dt, on=["n", "d", "t"], how="inner")
             .select("n", "d", "t").unique())
    return steps if steps.height > 0 else None


def _nested_fixed_end(b: _Build, *, with_price: bool) -> "pl.DataFrame | None":
    """``(n, d, t)``, all Utf8: the steps at which an upper-level solve fixes a nested storage node:
    node_balance_fix_quantity_eq_lower (fix_quantity) and node_storage_usage_fix_le (fix_usage) at the end of every
    period (:func:`_period_end_steps`), storage_follow_quantity_ge at the horizon end and
    storage_follow_quantity_floor (follow_quantity: the floor also at a period end), and, with ``with_price``, the
    nested fix_price steps at the horizon end.  The end conditions on these steps yield to the fix; :func:`_nested_nodes`
    gives the nodes fixed at the horizon end.  None when there are none."""
    parts = [_fix_quantity_target(b), _fix_usage_target(b), _follow_target(b), _follow_floor(b)]
    if with_price:
        parts.append(_fix_price_steps(b))
    frames = [f.select(pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8))
              for f in parts if f is not None]
    if not frames:
        return None
    return pl.concat(frames).unique().sort("n", "d", "t")


def _without_steps(over: pl.DataFrame, steps: "pl.DataFrame | None") -> pl.DataFrame:
    """``over`` (n, d, t) without the rows in ``steps`` (all-Utf8 (n, d, t)), keeping ``over``'s dtypes and order."""
    if steps is None:
        return over
    utf = steps.rename({"n": "_n", "d": "_d", "t": "_t"})
    return (over.with_columns(_n=pl.col("n").cast(pl.Utf8), _d=pl.col("d").cast(pl.Utf8), _t=pl.col("t").cast(pl.Utf8))
            .join(utf, on=["_n", "_d", "_t"], how="anti")
            .drop("_n", "_d", "_t"))


def _roll_end_rows(d, kinds) -> "pl.DataFrame | None":
    """``(n, value)`` of the storage_roll_end rows of the ``kinds``
    (_run_model._rolling_storage._anchor_cyclic_in_rolling); None
    when there are none."""
    sre = getattr(d, "storage_roll_end", None)
    if not _has_rows(sre):
        return None
    out = sre.filter(pl.col("kind").is_in(list(kinds))).select("n", "value")
    return out if out.height > 0 else None


def _notice_nodes(change_id: str, nodes, b: "_Build | None" = None) -> None:
    """The behaviour-change notice of ``change_id`` for the nodes of ``nodes`` (a frame with n, or names): one
    printed line per change and complete solve of ``b`` (how many nodes and the first; owner rule), the names in the
    log at debug level, however many rows of the build name the change."""
    if nodes is None:
        return
    names = nodes["n"].to_list() if isinstance(nodes, pl.DataFrame) else list(nodes)
    if names:
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice(change_id, "nodes", sorted(set(str(n) for n in names)),
                                  solve=(b.solve_name if b is not None else None) or "")


def _warn_reference_below_start(b: _Build, nodes: set) -> None:
    """Warn about the nodes whose use_reference_value end lies below their start share while the solve can invest
    in their storage in the period they start in (owner decision; before a configuration error): as for
    fix_start_end, the matching end stays, so storage built must return its start energy, which caps the
    investment.  One printed line per solve."""
    if not nodes:
        return
    from flextool import run_warnings
    run_warnings.warn_grouped("W-0538", sorted(nodes), solve=b.solve_name)
