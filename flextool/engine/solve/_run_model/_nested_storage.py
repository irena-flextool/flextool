"""The storage of nested solves: the upper solve's planned levels, the end rows that restate an upper-level fix,
the model-start and match rows, the fix_usage totals and the start a lower level borrows from its upper solve."""
from __future__ import annotations

import polars as pl
from flextool.engine.solve import _carry_routing

from flextool.engine.solve._run_model._rolling_storage import _path_steps
from flextool.engine.solve._run_model._storage_frames import (
    _MODULE_LOGGER,
    _RollingStorage,
    _SBM_KEY,
    _SSE_KEY,
    _frame_nodes,
    _node_methods,
    _warn_storages,
)


def _upper_steps(parent: str, active_time_lists: dict, time_index) -> list:
    """``(period rank, base timeline, start, stop, period, step)`` of the upper sub-solve ``parent``'s steps in its
    order (start / stop: base-timeline indices, :meth:`_carry_routing._TimeIndex.span`); forecast branch periods and
    steps that cannot be placed are left out."""
    out: list = []
    for period, steps in (active_time_lists.get(parent) or {}).items():
        for entry in steps:
            end = time_index.end_of(str(period), str(entry.timestep), entry.duration)
            if end is None or end[3] is not None:
                continue
            span = time_index.span(str(period), str(entry.timestep), entry.duration)
            if span is not None:
                out.append((*span, str(period), str(entry.timestep)))
    return out


def _node_levels(parent_handoff, node: str) -> dict:
    """``{(period, step): MWh}``: the upper solve's planned level of ``node`` at the end of each step
    (``storage_level``)."""
    level = getattr(parent_handoff, "storage_level", None)
    if level is None or level.height == 0:
        return {}
    hit = level.filter(pl.col("node").cast(pl.Utf8) == node)
    return {(str(p), str(t)): float(v) for p, t, v in zip(hit["period"].to_list(), hit["step"].to_list(),
                                                          hit["value"].to_list())}


def _upper_start_level(parent_handoff, node: str) -> "float | None":
    """The level (MWh) the upper solve's first step starts ``node`` from (``cycle_start_state``)."""
    frame = getattr(parent_handoff, "cycle_start_state", None)
    if frame is None or frame.height == 0:
        return None
    hit = frame.filter(pl.col("node").cast(pl.Utf8) == node)
    return float(hit["value"][0]) if hit.height > 0 else None


def _upper_level_interp(*, node: str, at: tuple, steps: list, parent_handoff, time_index,
                        levels: "dict | None" = None) -> "tuple[float, bool] | None":
    """``(level, aligned)``: the level (MWh) the upper solve planned for ``node`` at the instant ``at`` (``(period
    rank, base-timeline index)``) and whether an upper step ends (or the upper solve starts) exactly there.

    The upper solve holds its flows constant within a step, so its level is linear inside the step: inside a step
    the level is interpolated between the step's start (the end of the step before it, or the upper solve's start
    level for its first step) and its end, by the hours elapsed (owner question Q6).  Where the step's start is not
    known (the first step of a later period) the containing step's end is used.  None when the upper solve has no
    level there."""
    levels = _node_levels(parent_handoff, node) if levels is None else levels
    for k, (rank, root, start, stop, period, step) in enumerate(steps):
        if rank != at[0]:
            continue
        if k == 0 and start == at[1]:
            value = _upper_start_level(parent_handoff, node)
            return None if value is None else (value, True)
        if stop == at[1]:
            value = levels.get((period, step))
            return None if value is None else (value, True)
        if start < at[1] < stop:
            end = levels.get((period, step))
            if end is None:
                return None
            if k == 0:
                begin = _upper_start_level(parent_handoff, node)
            else:
                prev = steps[k - 1]
                begin = levels.get((prev[4], prev[5])) if prev[0] == rank and prev[3] == start else None
            if begin is None:
                return end, False
            total = time_index.hours(root, start, stop)
            if not total > 0:
                return end, False
            return begin + (end - begin) * time_index.hours(root, start, at[1]) / total, False
    return None


def plan_nodes(parent_handoff) -> set[str]:
    """The storage nodes of the upper solve's level plan (``storage_level_plan``: a representative-period upper
    solve; empty for None)."""
    return _frame_nodes(getattr(parent_handoff, "storage_level_plan", None)) if parent_handoff is not None else set()


def _plan_points(parent_handoff, node: str, time_index, store: "_RollingStorage") -> dict:
    """``{period rank: (base timeline, [(base index, MWh), ...])}``: the known levels of ``node`` in the upper
    solve's level plan, in time order: a ``start`` row at the start of its step, any other row at its end (the
    plan's steps are base-timeline steps).  Rows that cannot be placed are left out; cached per node and plan."""
    plan = getattr(parent_handoff, "storage_level_plan", None)
    cached = store.plan_points.get(node)
    if cached is not None and cached[0] is plan:
        return cached[1]
    out: dict = {}
    if plan is not None and plan.height > 0:
        rows = plan.filter(pl.col("node").cast(pl.Utf8) == node).select(
            pl.col("period").cast(pl.Utf8), pl.col("step").cast(pl.Utf8), "start", pl.col("value").cast(pl.Float64))
        for period, step, start, value in rows.iter_rows():
            at = time_index.timeline_position(period, step)
            if at is None or value is None:
                continue
            rank, root, index = at
            out.setdefault(rank, (root, []))[1].append((index if start else index + 1, float(value)))
        for rank in out:
            out[rank][1].sort()
    store.plan_points[node] = (plan, out)
    return out


def _plan_level(points: dict, at: tuple, time_index) -> "float | None":
    """The planned level (MWh) at the instant ``at`` (``(period rank, base index)``) from :func:`_plan_points`: the
    known level there; between two known levels the line between them by the hours elapsed (a base-period step the
    blocks do not cover); before the first known level the first, after the last the last.  None when the plan has
    nothing in that period."""
    hit = points.get(at[0])
    if hit is None or not hit[1]:
        return None
    root, known = hit
    if at[1] <= known[0][0]:
        return known[0][1]
    for (i0, v0), (i1, v1) in zip(known, known[1:]):
        if at[1] == i1:
            return v1
        if i0 < at[1] < i1:
            total = time_index.hours(root, i0, i1)
            if not total > 0:
                return v1
            return v0 + (v1 - v0) * time_index.hours(root, i0, at[1]) / total
    return known[-1][1]


def _plan_start(points: dict, at: tuple) -> "float | None":
    """The plan's start level of the period at ``at`` when ``at`` is where that period's plan starts (its ``start``
    row: the first known level, at the period's first step), else None."""
    hit = points.get(at[0])
    if hit is None or not hit[1] or hit[1][0][0] != at[1]:
        return None
    return hit[1][0][1]


def check_plan_periods(*, state, solve: str, complete_solve_name: str, parent: "str | None",
                       parent_complete: "str | None", parent_handoff, active_time_lists: dict) -> None:
    """Raise when the representative-period upper solve ``parent_complete`` hands its plans for a period of
    ``solve`` (``SolveConfig.hands_plans``) and has storages with a plan method, but no plan for that period: a
    stochastic upper solve plans only the realised branch of a period, so one without a ``realized: yes``
    branch there has none."""
    if parent is None or parent_complete is None or not plan_nodes(parent_handoff):
        return
    plan = parent_handoff.storage_level_plan
    planned = set(plan["period"].cast(pl.Utf8).to_list())
    missing = sorted(str(p) for p, steps in (active_time_lists.get(solve) or {}).items()
                     if steps and state.solve.hands_plans(parent_complete, str(p), complete_solve_name)
                     and str(p) not in planned)
    if missing:
        from flextool.engine.input._solve_state import FlexToolConfigError
        raise FlexToolConfigError(
            f"Solve '{parent_complete}' uses representative periods and hands its storage plan for "
            f"{', '.join(missing)} to solve '{complete_solve_name}' (plans_to_lower_solve_periods), but has no plan "
            f"for {'it' if len(missing) == 1 else 'them'}: a stochastic solve hands the plan of the realised branch "
            f"only. Give a branch of {', '.join(missing)} realized: yes in the stochastic_branches of "
            f"'{parent_complete}', or remove {'it' if len(missing) == 1 else 'them'} from its "
            "plans_to_lower_solve_periods.")


def _upper_level_at(*, node: str, parent: str, parent_handoff, active_time_lists: dict, time_index,
                    first: "tuple[str, str]", warned: set, solve: str) -> "float | None":
    """The level (MWh) the upper sub-solve ``parent`` planned for ``node`` at the start of ``first`` (the lower
    sub-solve's first step): its start level when ``first`` starts with the upper solve (``cycle_start_state``),
    else its level at the end of the upper step that ends where ``first`` starts (``storage_level``); when ``first``
    starts inside an upper step, the level interpolated inside that step (:func:`_upper_level_interp`).  None when
    the upper solve has no such level."""
    at = time_index.position(*first)
    if at is None:
        return None
    hit = _upper_level_interp(node=node, at=at, steps=_upper_steps(parent, active_time_lists, time_index),
                              parent_handoff=parent_handoff, time_index=time_index)
    return None if hit is None else hit[0]


#: The lower-solve binding methods that bind a storage over periods: it gets the hard floor of follow_quantity at
#: every period end (the *_blended_weights forms fall back to these in a solve without representative
#: periods).
BOUND_OVER_PERIODS: frozenset[str] = frozenset({"bind_within_solve", "bind_forward_only"})
_NSM_KEY = "input/node__storage_nested_method"


def follow_nodes(parent_handoff, provider, handed) -> set[str]:
    """The storage nodes with ``storage_nested_method`` follow_quantity whose plan the upper solve hands down: in its
    level plan (a representative-period upper solve) or in its planned levels (``storage_level``); none when the
    upper solve hands no period to this solve (``handed``: ``SolveConfig.plan_periods_handed``)."""
    if parent_handoff is None or not handed:
        return set()
    follow = {n for n, m in _node_methods(provider, _NSM_KEY, "storage_nested_method").items()
              if m == "follow_quantity"}
    return follow & (plan_nodes(parent_handoff) | _frame_nodes(getattr(parent_handoff, "storage_level", None)))


def _shortfall_penalties(provider, nodes: set) -> list:
    """``(node, "follow_price", CUR/MWh, period or None)`` of the ``storage_nested_shortfall_penalty`` the user gave
    for ``nodes`` (a constant: period None; a period map: one row per period).  A node without one takes half the
    penalty_up of its node (model.core._storage_links._follow_price)."""
    rows: list = []
    for key, has_period in (("input/p_node", False), ("input/pd_node", True)):
        if not nodes or not provider.has(key):
            continue
        frame = provider.get(key)
        if frame is None or frame.height == 0 or "nodeParam" not in frame.columns:
            continue
        value_col = frame.columns[-1]
        hit = frame.filter((pl.col("nodeParam") == "storage_nested_shortfall_penalty")
                           & pl.col("node").cast(pl.Utf8).is_in(sorted(nodes)))
        for row in hit.iter_rows(named=True):
            value = row[value_col]
            if value is None or value == "":
                continue
            rows.append((str(row["node"]), "follow_price", float(value),
                         str(row["period"]) if has_period else None))
    return sorted(rows, key=lambda r: (r[0], r[3] or ""))


def _follow_rows(*, solve: str, parent: str, parent_handoff, provider, lower: dict, h: tuple, upper: list,
                 time_index, store: "_RollingStorage", period_branch: list, complete_active_time_list: dict,
                 at_model_end: bool, handed: frozenset) -> list:
    """The ``storage_roll_end`` rows of the follow_quantity nodes (:func:`follow_nodes`) of ``solve``:

    * ``follow_quantity`` (MWh): the planned level at the horizon end ``h`` (the level plan, :func:`_plan_level`, or
      the upper level interpolated, :func:`_upper_level_interp`): storage_follow_quantity_ge;
    * ``follow_floor`` (MWh, with its period): the planned level at the end of each period whose last step the
      horizon holds, for a storage bound over periods (:data:`BOUND_OVER_PERIODS`), and at the end of the model:
      storage_follow_quantity_floor; ``follow_floor_user_end`` instead where a fix_end / fix_start_end of the user
      ends the model (it wins over the floor and over the horizon-end target there: neither is written);
    * ``follow_price`` (CUR/MWh, period or None): the user's storage_nested_shortfall_penalty.

    Only for the periods the upper solve hands to this solve (``handed``)."""
    follow = follow_nodes(parent_handoff, provider, handed)
    if not follow:
        return []
    planned = plan_nodes(parent_handoff)
    sbm = _node_methods(provider, _SBM_KEY, "storage_binding_method")
    sse = _node_methods(provider, _SSE_KEY, "storage_start_end_method")
    anchor = {str(b): str(p) for p, b in period_branch if b != p}
    last_base = anchor.get(str(next(reversed(lower))), str(next(reversed(lower)))) if lower else None

    def level(node: str, at: tuple) -> "float | None":
        if node in planned:
            return _plan_level(_plan_points(parent_handoff, node, time_index, store), at, time_index)
        hit = _upper_level_interp(node=node, at=at, steps=upper, parent_handoff=parent_handoff, time_index=time_index)
        return None if hit is None else hit[0]

    rows: list = []
    user_end = {n for n in follow if at_model_end and sse.get(n) in ("fix_end", "fix_start_end")}
    if last_base in handed:
        for node in sorted(follow - user_end):
            value = level(node, h)
            if value is not None:
                rows.append((node, "follow_quantity", value))
    for period, steps in lower.items():
        if not steps:
            continue
        base = anchor.get(str(period), str(period))
        if base not in handed:
            continue
        full = complete_active_time_list.get(base) or complete_active_time_list.get(str(period)) or []
        if not full or str(full[-1].timestep) != str(steps[-1].timestep):
            continue
        end = time_index.end_of(str(period), str(steps[-1].timestep), steps[-1].duration)
        if end is None:
            continue
        model_end = at_model_end and base == last_base
        for node in sorted(follow):
            if not (model_end or sbm.get(node) in BOUND_OVER_PERIODS):
                continue
            value = level(node, (end[0], end[2]))
            if value is None:
                continue
            rows.append((node, "follow_floor_user_end" if model_end and node in user_end else "follow_floor", value,
                         str(period)))
    return rows + _shortfall_penalties(provider, follow)


def _nested_end_rows(*, solve: str, parent: "str | None", parent_handoff, active_time_lists: dict, time_index,
                     instance: tuple, store: "_RollingStorage", period_branch: list, rolling: bool = False,
                     provider=None, complete_active_time_list: "dict | None" = None,
                     at_model_end: bool = False, handed: frozenset = frozenset(),
                     realised_usage: "dict | None" = None) -> list:
    """``storage_roll_end`` rows that restate an upper-level storage fix at the horizon end of ``solve``.

    * ``plan_fix_quantity`` (MWh): the level a representative-period upper solve planned for the horizon end
      (``storage_level_plan``, :func:`_plan_level`), for every horizon (node_balance_fix_quantity_eq_lower).
    * ``period_start`` (MWh, with its period): in a roll of a rolling solve (``rolling``), where a later period of
      the roll begins (:func:`_later_period_starts`).
    * follow_quantity nodes: :func:`_follow_rows` (``provider``, ``complete_active_time_list``: the complete
      solve's steps per period, ``at_model_end``: the horizon holds the last step of the model, ``handed``: the
      periods the upper solve hands to this solve).
    * ``fix_quantity`` (MWh): where the horizon ends inside an upper step, the upper level interpolated at that
      instant (:func:`_upper_level_interp`) replaces the containing step's end level
      (node_balance_fix_quantity_eq_lower).
    * ``usage_cap`` (MWh): the fix_usage cap of the horizon's last period (node_storage_usage_fix_le) counts the
      upper usage from the start of that period in the solve instance up to the horizon end, each upper window
      pro rata to the hours of it that lie in that span, less what the earlier sub-solves of the instance realised
      in the period (``realised_usage``: ``(base period, node) → MWh``, the run's realized timeline, quantity
      ``storage_usage``): the cap is cumulative over the rolls, so the realised rolls
      together use at most what the upper solve planned.  Written only where it differs from the sum of the whole
      upper windows that overlap the horizon (the cap of a sub-solve aligned with the upper steps that starts the
      period).
    * ``usage_cap_period`` (MWh, with its period): in a roll of a rolling solve (``rolling``), the same cumulative
      cap for each period of the roll before the horizon's last one, up to the end of the period, so the rolls
      that realise a period's last steps (their horizon reaching into the next period) are capped in it too and
      the realised rolls of every period use at most what the upper solve planned for it.
    """
    if parent is None or parent_handoff is None:
        return []
    lower = active_time_lists.get(solve) or {}
    last = next(((p, steps) for p, steps in reversed(list(lower.items())) if steps), None)
    if last is None:
        return []
    period, steps = last
    end = time_index.end_of(str(period), str(steps[-1].timestep), steps[-1].duration)
    first = time_index.position(str(period), str(steps[0].timestep))
    if end is None or first is None:
        return []
    h = (end[0], end[2])
    upper = _upper_steps(parent, active_time_lists, time_index)
    follow = follow_nodes(parent_handoff, provider, handed) if provider is not None else set()
    # A representative-period upper solve's level plan: the planned level at the horizon end, for every roll.
    plan_rows = [(node, "plan_fix_quantity", value) for node in sorted(plan_nodes(parent_handoff) - follow)
                 if (value := _plan_level(_plan_points(parent_handoff, node, time_index, store), h,
                                          time_index)) is not None]
    if follow:
        plan_rows += _follow_rows(solve=solve, parent=parent, parent_handoff=parent_handoff, provider=provider,
                                  lower=lower, h=h, upper=upper, time_index=time_index, store=store,
                                  period_branch=period_branch,
                                  complete_active_time_list=complete_active_time_list or {},
                                  at_model_end=at_model_end, handed=handed)
    if rolling and provider is not None:
        plan_rows += _later_period_starts(lower=lower, upper=upper, parent_handoff=parent_handoff, provider=provider,
                                          time_index=time_index, store=store, period_branch=period_branch,
                                          complete_active_time_list=complete_active_time_list or {}, handed=handed)
    if not upper:
        return plan_rows
    rows: list = []
    for node in sorted(_frame_nodes(getattr(parent_handoff, "fix_storage_quantity", None))):
        hit = _upper_level_interp(node=node, at=h, steps=upper, parent_handoff=parent_handoff,
                                  time_index=time_index)
        if hit is not None and not hit[1]:
            rows.append((node, "fix_quantity", float(hit[0])))
    usage = getattr(parent_handoff, "fix_storage_usage", None)
    if usage is not None and usage.height > 0:
        anchor = {str(b): str(p) for p, b in period_branch if b != p}
        spans = {(u[4], u[5]): u for u in upper}
        value_col = "p_fix_storage_usage" if "p_fix_storage_usage" in usage.columns else "value"
        upper_usage = usage.select(
            pl.col("node").cast(pl.Utf8), pl.col("period").cast(pl.Utf8), pl.col("step").cast(pl.Utf8),
            pl.col(value_col).cast(pl.Float64)).sort("node", "period", "step").rows()   # fixed summation order

        def cumulative(base: str, first_at, end_at) -> dict:
            """``{node: (whole, cumulative)}``: the upper usage of the windows of the period (rank ``end_at[0]``)
            overlapping [first_at, end_at) (whole: the default cap of the model), and the cumulative cap: the upper
            usage from the period's start in the instance up to ``end_at``, pro rata, less what the instance's
            earlier sub-solves realised in the period."""
            start = store.usage_start.setdefault((instance, base), first_at)
            per_node: dict = {}
            for node, p_up, t_up, value in upper_usage:
                span = spans.get((p_up, t_up))
                if span is None or span[0] != end_at[0] or value is None:
                    continue
                rank, root, a, b = span[:4]
                whole = float(value) if (a < end_at[1] and b > first_at[1]) else 0.0
                lo, hi = max(a, start[1] if start[0] == rank else a), min(b, end_at[1])
                total = time_index.hours(root, a, b)
                part = float(value) * time_index.hours(root, lo, hi) / total if hi > lo and total > 0 else 0.0
                old, new = per_node.get(node, (0.0, 0.0))
                per_node[node] = (old + whole, new + part)
            return {node: (old, new - (realised_usage or {}).get((base, node), 0.0))
                    for node, (old, new) in per_node.items()}

        # The periods of a roll before its horizon's last one (the realised part and the look-ahead of a roll that
        # crosses into the next period): their own cumulative cap up to the period's end in the roll, so the rolls
        # that realise a period's tail are capped too.  Rolling solves only: in a solve that is not rolling every
        # earlier period is held whole, and the model caps it by the upper usage of its windows
        # (core._storage_links._fix_usage_target).
        if rolling:
            for p_mid, mid_steps in lower.items():
                if p_mid == period:
                    break
                if not mid_steps:
                    continue
                mid_first = time_index.position(str(p_mid), str(mid_steps[0].timestep))
                mid_end = time_index.end_of(str(p_mid), str(mid_steps[-1].timestep), mid_steps[-1].duration)
                if mid_first is None or mid_end is None or mid_end[3] is not None:
                    continue
                for node, (_old, new) in sorted(cumulative(anchor.get(str(p_mid), str(p_mid)), mid_first,
                                                           (mid_end[0], mid_end[2])).items()):
                    rows.append((node, "usage_cap_period", new, str(p_mid)))
        for node, (old, new) in sorted(cumulative(anchor.get(str(period), str(period)), first, h).items()):
            if abs(new - old) > 1e-9 * max(1.0, abs(old)):
                rows.append((node, "usage_cap", new))
    if rows:
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("nested_storage_fix_cumulative", "nodes", sorted({r[0] for r in rows}),
                                  solve=solve)
    return rows + plan_rows


def note_long_duration(*, state, complete_solve_name: str, parent_complete: "str | None", parent_handoff,
                       store: "_RollingStorage") -> None:
    """Note W-0649, once per run: the long-duration storages (``long_duration``) of a representative-period upper
    solve that hands no plan for them to the rolling solve ``complete_solve_name`` below it."""
    frame = getattr(parent_handoff, "long_duration", None) if parent_handoff is not None else None
    if (frame is None or frame.height == 0
            or state.solve.solve_modes.get(complete_solve_name) != "rolling_window"
            or ("long_duration", parent_complete) in store.warned):
        return
    store.warned.add(("long_duration", parent_complete))
    from flextool import run_warnings
    run_warnings.note("W-0649", frame["node"].cast(pl.Utf8).to_list(), solve=complete_solve_name,
                      details={n: f"{h:.0f} h of storage" for n, h in frame.iter_rows()})


def log_plan_shortfall(*, solve: str, complete_solve_name: str, parent_complete: "str | None", handoff) -> None:
    """The run-log line of a sub-solve that ended a horizon below the storage plan of its upper solve
    (``plan_shortfall``, follow_quantity): the storages and their shortfall (MWh)."""
    frame = getattr(handoff, "plan_shortfall", None)
    if frame is None or frame.height == 0:
        return
    short = [(n, float(v)) for n, v in frame.iter_rows() if v is not None and float(v) > 1e-6]
    if short:
        _MODULE_LOGGER.info("Solve '%s' (%s) ends its horizon below the storage plan of solve '%s': %s; total %.6g MWh.",
                            solve, complete_solve_name, parent_complete,
                            ", ".join(f"{n} {v:.6g} MWh" for n, v in short), sum(v for _n, v in short))


def _record_model_start(store: "_RollingStorage", handoff, routed_state, level: int = 0) -> None:
    """Record the level (MWh) each storage node started the model from at nesting ``level``, in a sub-solve that
    starts with the model (``cycle_start_state``; the nodes it did not take from a carry).  Per level: each nesting
    level runs its own chain, so a lower level's matching end compares with its own start, not the upper one's."""
    frame = getattr(handoff, "cycle_start_state", None)
    if frame is None or frame.height == 0:
        return
    carried = _frame_nodes(routed_state)
    for node, value in zip(frame["node"].cast(pl.Utf8).to_list(), frame["value"].to_list()):
        if node not in carried and value is not None:
            store.model_start.setdefault((level, node), float(value))


def _sequence_match_rows(*, provider, routed_state, store: "_RollingStorage", at_model_end: bool,
                         upper_fixed: set, solve: str = "", level: int = 0) -> list:
    """``match`` rows (node, MWh) of a sub-solve that is not rolling, reaches the end of the model and continues a
    forward chain (bind_forward_only, bind_forward_only_blended_weights) with a free start (fix_nothing) from a
    carry: it ends the chain at least at the level the model started the node from (the matching end over a
    sequence of solves; model.core storage_state_roll_match / rp_inter_period_start_match), at its nesting
    ``level`` (:meth:`_RollingStorage.model_start_of`)."""
    if not at_model_end or routed_state is None:
        return []
    sbm = _node_methods(provider, _SBM_KEY, "storage_binding_method")
    sse = _node_methods(provider, _SSE_KEY, "storage_start_end_method")
    shm = _node_methods(provider, "input/node__storage_solve_horizon_method", "storage_solve_horizon_method")
    rows = []
    for node in sorted(_frame_nodes(routed_state)):
        start = store.model_start_of(level, node)
        if (sbm.get(node, "bind_forward_only") in ("bind_forward_only", "bind_forward_only_blended_weights")
                and sse.get(node, "fix_nothing") == "fix_nothing" and node not in upper_fixed
                and shm.get(node) != "use_reference_value"
                and start is not None):
            rows.append((node, "match", start))
    if rows:
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("storage_end_matches_start", "nodes", [r[0] for r in rows], solve=solve)
    return rows


def _restart_nodes(parent_handoff, provider, handed: frozenset) -> set[str]:
    """The storage nodes whose level the upper solve fixes by quantity or usage (fix_quantity, fix_usage, a
    representative-period level plan, follow_quantity in the ``handed`` periods): a lower solve starts them from the
    upper's level where its plan restarts (:func:`_upper_restart_level`)."""
    return (_frame_nodes(getattr(parent_handoff, "fix_storage_quantity", None))
            | _frame_nodes(getattr(parent_handoff, "fix_storage_usage", None)) | plan_nodes(parent_handoff)
            | follow_nodes(parent_handoff, provider, handed))


def _later_period_starts(*, lower: dict, upper: list, parent_handoff, provider, time_index,
                         store: _RollingStorage, period_branch: list, complete_active_time_list: dict,
                         handed: frozenset) -> list:
    """``(node, "period_start", MWh, period)`` rows of a rolling roll (``lower``: its steps per period): where a
    period other than the roll's first begins inside the roll (its look-ahead, or its realised part when the jump
    does not end at a period end) and the roll does not hold the period's last step, a bind_within_period node
    (bind_within_timeblock is that in a rolling solve) of :func:`_restart_nodes` starts the period from the level the
    upper solve's plan restarts from there (:func:`_upper_restart_level`), in a period the upper solve hands its
    plans for (``handed``; a forecast branch period by the period it branches from, ``period_branch``).  Without
    it the period would wrap to its own last step in the roll: the horizon end, which the upper solve fixes, so the
    period would start from the upper's level at the horizon end.  The period's end is that horizon end, set by the
    upper solve's own end rows, as for a roll that begins the period (:func:`_borrow_upper_start`)."""
    nodes = _restart_nodes(parent_handoff, provider, handed)
    if not nodes:
        return []
    sbm = _node_methods(provider, _SBM_KEY, "storage_binding_method")
    nodes = sorted(n for n in nodes if sbm.get(n) == "bind_within_period")
    if not nodes:
        return []
    planned = plan_nodes(parent_handoff)
    anchor = {str(b): str(p) for p, b in period_branch or () if b != p}
    rows: list = []
    periods = [(p, steps) for p, steps in lower.items() if steps]
    if not periods:
        return []
    first_base = anchor.get(str(periods[0][0]), str(periods[0][0]))
    for period, steps in periods[1:]:
        base = anchor.get(str(period), str(period))
        full = complete_active_time_list.get(base) or []
        # The roll's first period (also its forecast branch periods, when a fan opens at the roll's first step)
        # starts from the carry or its own wrap (_borrow_upper_start, _rolling_storage._scope_rows).
        if base == first_base or base not in handed or not full or str(full[0].timestep) != str(steps[0].timestep):
            continue
        # The roll holds the period to its last step (on its path through a split realization roll): it keeps
        # its cycle.
        if str(full[-1].timestep) in {str(t) for t in _path_steps(lower, period_branch or [], period)}:
            continue
        at = time_index.position(str(period), str(steps[0].timestep))
        if at is None:
            continue
        for node in nodes:
            value = _upper_restart_level(node=node, method="bind_within_period", at=at, upper=upper,
                                         parent_handoff=parent_handoff, time_index=time_index, store=store,
                                         planned=node in planned)
            if value is not None:
                rows.append((node, "period_start", float(value), str(period)))
    return rows


def _upper_restart_level(*, node: str, method: str, at: tuple, upper: list, parent_handoff, time_index,
                         store: _RollingStorage, planned: bool) -> "float | None":
    """The level (MWh) the upper solve's plan for ``node`` restarts from at the instant ``at`` (``(period rank,
    base index)``), or None where its plan continues there.  ``method``: the node's binding method in the
    lower solve; ``upper``: the upper sub-solve's steps (:func:`_upper_steps`).

    * bind_within_period: where a period begins.  For a node of a representative-period plan, the plan's start of
      the period (:func:`_plan_start`).  Otherwise ``at`` must be the upper's first step of the period (a timeblock
      that starts inside the period does not count), and the level is the upper's ``scope_start_state`` row there
      (a period the upper closes on itself), else its start level (``cycle_start_state``) at the upper's first step.
    * bind_within_solve (a rolling lower solve): at the upper's first step, its start level; for a plan node, where
      the plan's first period starts, the plan's start."""
    if planned:
        points = _plan_points(parent_handoff, node, time_index, store)
        if method == "bind_within_solve" and (not points or at[0] != min(points)):
            return None
        return _plan_start(points, at) if method in ("bind_within_period", "bind_within_solve") else None
    if method not in ("bind_within_period", "bind_within_solve") or not upper:
        return None
    upper_first = (upper[0][0], upper[0][2])
    if method == "bind_within_period":
        period_first = next(((rank, start) for rank, _root, start, *_rest in upper if rank == at[0]), None)
        if period_first != at:
            return None
        frame = getattr(parent_handoff, "scope_start_state", None)
        if frame is not None and frame.height > 0:
            for period, step, value in frame.filter(pl.col("node").cast(pl.Utf8) == node).select(
                    pl.col("period").cast(pl.Utf8), pl.col("step").cast(pl.Utf8), "value").iter_rows():
                if value is not None and time_index.position(period, step) == at:
                    return float(value)
    if at != upper_first:
        return None
    return _upper_start_level(parent_handoff, node)


def _borrow_upper_start(*, state, solve: str, complete_solve_name: str, parent: "str | None", parent_handoff,
                        provider, routed_state: "pl.DataFrame | None", active_time_lists: dict, time_index,
                        model_start, is_rp: bool, store: _RollingStorage,
                        handed: frozenset = frozenset(), period_branch: "list | None" = None
                        ) -> "pl.DataFrame | None":
    """``routed_state`` with the start a nested lower level borrows from its upper solve (borrowed end ⇒ borrowed
    start).

    A storage node whose horizon ends an upper-level solve fixes (``storage_nested_method`` fix_quantity,
    fix_usage or fix_price: a node of the parent's ``fix_storage_*`` handoff) and that has no state realised before
    this sub-solve at its level or deeper starts from the level the upper solve planned for the same instant
    (:func:`_upper_level_at`): the lower level's accounting is then the upper's.  Only a node that continues from a
    start: one that chains forward in this sub-solve (bind_forward_only), or a bind_within_solve, bind_within_period or
    bind_within_timeblock (used as bind_within_period there) node of a rolling roll (no representative periods)
    under fix_quantity / fix_usage, which
    then continues from it (:func:`_anchor_cyclic_in_rolling`, :func:`_scope_rows`: its cycle would otherwise wrap
    to the upper target at the roll's end); a node that cycles on itself is closed already.  An explicit fix_start
    (fix_start, fix_start_end) at the model start is used instead (the same parameter as the upper solve's start;
    the two are compared once the sub-solve is solved).  A node of a representative-period upper solve's level plan
    (:func:`plan_nodes`) borrows the plan's level at that instant (:func:`_plan_level`).

    A node the upper solve fixes by quantity or usage starts from the upper's level also when it carries a level,
    where the upper's plan for it restarts (:func:`_upper_restart_level`): at the first step of a period
    (bind_within_period) or at the upper solve's first step (bind_within_solve in a rolling solve), in a period the
    upper solve hands its plans for to this solve (``handed``, plans_to_lower_solve_periods; a forecast branch
    period by the period it branches from, ``period_branch``).  The carried
    level belongs to another plan there (another period's storage solve, or the previous period of a plan that
    closes each period on itself).  Such nodes are kept in ``store.restarted`` for :func:`_scope_rows`, and a carry
    that differs from the restart is noted (W-0651).  Returns the routed state (MWh, sorted by node) or None.
    """
    if parent is None or parent_handoff is None:
        return routed_state
    planned = plan_nodes(parent_handoff)
    quantity_usage = _restart_nodes(parent_handoff, provider, handed)
    nested = quantity_usage | _frame_nodes(getattr(parent_handoff, "fix_storage_price", None))
    if not nested:
        return routed_state
    carried = _frame_nodes(routed_state)
    sbm = _node_methods(provider, _SBM_KEY, "storage_binding_method")
    sse = _node_methods(provider, _SSE_KEY, "storage_start_end_method")
    rolling = state.solve.solve_modes.get(complete_solve_name) == "rolling_window"
    first = _carry_routing.first_step(active_time_lists.get(solve) or {})
    if first is None:
        return routed_state
    first_at = time_index.position(*first)
    at_start = model_start is not None and first_at == model_start
    borrowed: dict[str, float] = {}
    compare: list[str] = []
    restarted: list[tuple[str, float, float]] = []
    anchor = {str(b): str(p) for p, b in period_branch or () if b != p}
    if first_at is not None and not is_rp and rolling and anchor.get(str(first[0]), str(first[0])) in handed:
        upper = _upper_steps(parent, active_time_lists, time_index)
        carry = dict(zip(routed_state["node"].cast(pl.Utf8).to_list(), routed_state["value"].to_list())) \
            if routed_state is not None else {}
        for node in sorted(quantity_usage & carried):
            if sse.get(node) in ("fix_start", "fix_start_end") and at_start:
                continue
            value = _upper_restart_level(node=node, method=sbm.get(node, "bind_forward_only"), at=first_at,
                                         upper=upper, parent_handoff=parent_handoff,
                                         time_index=time_index, store=store, planned=node in planned)
            if value is not None:
                restarted.append((node, float(carry[node]), value))
                borrowed[node] = value
    store.restarted[solve] = frozenset(n for n, _c, _v in restarted)
    jumps = [(n, c, v) for n, c, v in restarted if abs(c - v) > 1e-6 * max(1.0, abs(v))]
    if jumps:
        from flextool import run_warnings
        from flextool.engine import _behaviour_changes
        names = [n for n, _c, _v in jumps]
        run_warnings.note("W-0651", names, solve=complete_solve_name,
                          details={n: f"carried {c:.6g} MWh, plan of solve '{parent}' {v:.6g} MWh"
                                   for n, c, v in jumps})
        _behaviour_changes.notice("nested_storage_start_at_plan_start", "nodes", names, solve=complete_solve_name)
    for node in sorted(nested - carried):
        method = sbm.get(node, "bind_forward_only")
        if not (method == "bind_forward_only"
                or (rolling and not is_rp and node in quantity_usage
                    and method in ("bind_within_solve", "bind_within_period"))):
            continue
        if sse.get(node) in ("fix_start", "fix_start_end") and at_start:
            compare.append(node)
            continue
        if node in planned:
            value = (None if first_at is None else
                     _plan_level(_plan_points(parent_handoff, node, time_index, store), first_at, time_index))
        else:
            value = _upper_level_at(node=node, parent=parent, parent_handoff=parent_handoff,
                                    active_time_lists=active_time_lists, time_index=time_index, first=first,
                                    warned=store.warned, solve=solve)
        if value is not None:
            borrowed[node] = value
    if compare:
        upper_start = getattr(parent_handoff, "cycle_start_state", None)
        if upper_start is not None and upper_start.height > 0:
            store.borrowed_check[solve] = (compare, dict(zip(upper_start["node"].cast(pl.Utf8).to_list(),
                                                             upper_start["value"].to_list())))
    if not borrowed:
        return routed_state
    from flextool.engine import _behaviour_changes
    names = sorted(borrowed)
    fresh = [n for n in names if n not in carried]
    if fresh:
        _behaviour_changes.notice("nested_storage_start_borrowed", "nodes", fresh, solve=complete_solve_name)
    key = ("borrowed", complete_solve_name)
    if key not in store.warned:
        store.warned.add(key)
        _MODULE_LOGGER.info(
            "Solve '%s' is nested in solve '%s', which fixes %s: they start from the level the upper solve planned "
            "for the start of this solve.", complete_solve_name, parent, _behaviour_changes.storages_named(names))
        _MODULE_LOGGER.debug("Solve '%s': borrowed start for %s.", complete_solve_name,
                             ", ".join(f"{n} {borrowed[n]:.6g} MWh" for n in names))
    rows = {} if routed_state is None else dict(zip(routed_state["node"].cast(pl.Utf8).to_list(),
                                                    routed_state["value"].to_list()))
    rows.update(borrowed)
    nodes = sorted(rows)
    return pl.DataFrame({"node": nodes, "value": [float(rows[n]) for n in nodes]},
                        schema={"node": pl.Utf8, "value": pl.Float64})


def _check_borrowed_start(store: _RollingStorage, solve: str, complete_solve_name: str, handoff) -> None:
    """Warn when a nested first sub-solve that starts from fix_start starts from another level than its upper
    solve (:func:`_borrow_upper_start`): the capacity or the share differs between the two."""
    nodes, upper = store.borrowed_check.pop(solve, ((), {}))
    frame = getattr(handoff, "cycle_start_state", None)
    if not nodes or frame is None or frame.height == 0:
        return
    own = dict(zip(frame["node"].cast(pl.Utf8).to_list(), frame["value"].to_list()))
    off = [(n, own[n], upper[n]) for n in nodes
           if own.get(n) is not None and upper.get(n) is not None
           and abs(float(own[n]) - float(upper[n])) > 1e-6 * max(1.0, abs(float(upper[n])))]
    if off:
        _warn_storages(
            "W-0583", complete_solve_name, [n for n, _a, _b in off],
            "start from fix_start vs upper plan: " + ", ".join(f"{n} {a:.6g} MWh (upper {b:.6g})" for n, a, b in off))
