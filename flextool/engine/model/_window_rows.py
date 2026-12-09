"""Window limits: the window flow limits of a flow group (``max_window_flow`` / ``min_window_flow`` with
``flow_window``) and the user constraints per window (``constraint_period_method`` *window_total* with
``constraint_window``).

The windows are :mod:`flextool.engine.model._windows` (user docs: reference/storages.md "Windows"): a row per window
that ends in the solve, at the window's last step, over the window's steps on its path (each forecast its own).
Window sums are plain hours: each step's term times its duration, no time-step weight, no annualisation.  The value
of a time-varying limit (or of a window_total constant) is the one at the window's first step.

A window that an earlier solve (a roll, a solve of a chain) began continues here: its realised part enters as a
carried constant (``FlexData.window_realized``: the realised flow or terms, the realised hours and the value at the
window's first step; producer :mod:`flextool.engine.model._window_rows_handoff`).  Such a window without a carry starts
at the solve's first step (W-0663).  A window the solve does not see to its end gets no row; when the solve realises
steps of it, W-0664 says that part is limited only by the solve that ends the window.
"""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _windows
from flextool.engine.model._common import _has_rows

FLOW_WHAT, CONSTRAINT_WHAT = "flow_window", "constraint_window"
MAX_KIND, MIN_KIND, TOTAL_KIND = "max_window_flow", "min_window_flow", "window_total"
#: The row step columns while a term is mapped from its own step to the window's last step.
_WD, _WT = "__w_d", "__w_t"
_utf8 = _windows._utf8


def _collected(frame) -> pl.DataFrame:
    return frame.collect() if isinstance(frame, pl.LazyFrame) else frame


def _lengths(d, param: "Param | None", key: str, entities: "list[str] | None") -> "pl.DataFrame | None":
    """``(key, d, value)`` (Utf8 keys): the window length [h] of ``entities`` (all when None) in the periods of the
    solve; None without one."""
    if param is None or d.dt is None:
        return None
    frame = (_utf8(_collected(param.frame), (key, "d"))
             .join(_utf8(d.dt.select("d").unique(), ("d",)), on="d", how="semi"))
    if entities is not None:
        frame = frame.filter(pl.col(key).is_in(entities))
    return frame.select(key, "d", pl.col("value").cast(pl.Float64)) if frame.height > 0 else None


def _entities(param: "Param | None", key: str) -> list[str]:
    """The entities with a value of ``param`` (sorted, Utf8)."""
    if param is None:
        return []
    return sorted(set(_collected(param.frame).get_column(key).cast(pl.Utf8).to_list()))


def flow_lengths(d, kind: "str | None" = None) -> "pl.DataFrame | None":
    """``(g, d, value)``: the flow_window [h] of the flow groups with a window limit (of ``kind`` alone when given)."""
    kinds = (MAX_KIND, MIN_KIND) if kind is None else (kind,)
    groups = sorted(set().union(*(_entities(getattr(d, f"pdt_{k}", None), "g") for k in kinds)))
    return _lengths(d, getattr(d, "pg_flow_window", None), "g", groups) if groups else None


def constraint_lengths(d) -> "pl.DataFrame | None":
    """``(cn, d, value)``: the constraint_window [h] of the window_total constraints."""
    cns = getattr(d, "constraint_window_total", None)
    if not _has_rows(cns):
        return None
    return _lengths(d, getattr(d, "pc_constraint_window", None), "cn", cns.get_column("cn").cast(pl.Utf8).to_list())


def first_step_values(d, param: "Param | None", key: str) -> pl.DataFrame:
    """``(key, d, t, value)`` (Utf8 keys, Float64): ``param`` (authored dims ⊆ (key, d, t)) on every step of the
    solve; empty without a value."""
    if param is None:
        return pl.DataFrame(schema={key: pl.Utf8, "d": pl.Utf8, "t": pl.Utf8, "value": pl.Float64})
    frame = promote_param_to_dt(param, d.dt).select(key, "d", "t", "value").collect()
    return _utf8(frame, (key, "d", "t")).with_columns(pl.col("value").cast(pl.Float64))


def check_rolling_horizon(d, lengths: pl.DataFrame, key: str, *, what: str, entity: str) -> None:
    """A window longer than the rolling_solve_horizon of a rolling solve: error (each roll must see a whole window)."""
    horizon = getattr(d, "rolling_horizon_hours", None)
    if not getattr(d, "solve_is_rolling", False) or horizon is None:
        return
    longer = lengths.filter(pl.col("value") > horizon + _windows.EPS)
    if longer.height > 0:
        row = longer.sort("value", descending=True).row(0, named=True)
        raise FlexToolConfigError(
            f"{entity} '{row[key]}': {what} {row['value']:g} h is longer than the rolling_solve_horizon {horizon:g} h "
            f"of the rolling solve; each roll must see a whole window.")


# ---------------------------------------------------------------------------
# The windows of a solve and their carried parts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowRows:
    """The windows that end in the solve.

    ``rows``: ``(key, d_end, t_end, period, w_start, d_first, t_first, reached, hours)`` per window, at its last step
    ``(d_end, t_end)``; ``hours`` = Σ of its steps' durations in the solve.  ``members``: ``(key, d_end, t_end, d, t,
    weight)``, each step of each window with its duration [h].
    """
    rows: pl.DataFrame
    members: pl.DataFrame


def window_rows(d, lengths: pl.DataFrame, key: str, *, what: str, entity: str, solve: "str | None",
                nodes: "pl.DataFrame | None" = None) -> "WindowRows | None":
    """The windows of ``lengths`` that end in the solve (:class:`WindowRows`); None without one.  Warns (W-0664) for
    the entities with realised steps in a window that does not end in the solve.  ``nodes``: ``(key, n)``, the nodes
    of each entity's flows, whose coarse steps (a group's ``new_stepduration``) a window must not cut."""
    check_rolling_horizon(d, lengths, key, what=what, entity=entity)
    fw = _windows.fixed_windows(d, lengths, [key], what=what, entity=entity)
    _warn_unseen(d, lengths, key, fw, what=what, entity=entity, solve=solve)
    if fw is None:
        return None
    _check_coarse(d, fw.steps, key, nodes, what=what, entity=entity)
    members = (fw.members().join(fw.clk.select("d", "t", "duration"), on=["d", "t"], how="inner")
               .select(key, "d_end", "t_end", "d", "t", weight=pl.col("duration") * pl.col("share")))
    own = (members.sort(key, "d_end", "t_end", "d", "t")
           .group_by(key, "d_end", "t_end", maintain_order=True).agg(pl.col("weight").sum().alias("hours")))
    rows = (fw.first.join(fw.starts, on=[key, "d_end", "t_end"], how="inner")
            .join(own, on=[key, "d_end", "t_end"], how="inner")
            .select(key, "d_end", "t_end", "period", "w_start", "d_first", "t_first", "reached", "hours")
            .sort(key, "d_end", "t_end"))
    return WindowRows(rows=rows, members=members)


def _check_coarse(d, steps: pl.DataFrame, key: str, nodes: "pl.DataFrame | None", *, what: str,
                  entity: str) -> None:
    """A window boundary inside a coarse step of a node of the entity's flows (``node_coarse_step``: the
    ``new_stepduration`` of a node group): error naming the entity, the node and the step."""
    coarse = getattr(d, "node_coarse_step", None)
    if not _has_rows(coarse) or not _has_rows(nodes):
        return
    coarse = _utf8(coarse.select("n", "d", "b_first", "t"), ("n", "d", "b_first", "t"))
    split = (steps.join(_utf8(nodes.select(key, "n"), (key, "n")).unique(), on=key, how="inner")
             .join(coarse, on=["n", "d", "t"], how="inner")
             .group_by(key, "n", "d", "b_first").agg(pl.col("w_start").n_unique().alias("_k"))
             .filter(pl.col("_k") > 1))
    if split.height > 0:
        row = split.sort(key, "n", "d", "b_first").row(0, named=True)
        raise FlexToolConfigError(
            f"{entity} '{row[key]}': {what} puts a window boundary inside the coarse step starting at "
            f"'{row['b_first']}' of period '{row['d']}' of node '{row['n']}' (the new_stepduration of its group); a "
            f"window must start and end on the time steps of the flows it sums.")


def _warn_unseen(d, lengths: pl.DataFrame, key: str, fw: "_windows.FixedWindows | None", *, what: str,
                 entity: str, solve: "str | None") -> None:
    """W-0664 for the entities whose windows hold realised steps of the solve but end after it."""
    realized = getattr(d, "realized_dispatch", None)
    if not _has_rows(realized):
        return
    cols = realized.columns
    steps_done = realized.select(pl.col("period" if "period" in cols else "d").cast(pl.Utf8).alias("d"),
                                 pl.col("step" if "step" in cols else "t").cast(pl.Utf8).alias("t")).unique()
    if fw is not None:
        clk, steps = fw.clk, fw.steps
    else:
        clk = _windows.clock(d)
        steps = _windows.step_windows(clk, lengths, [key], what=what, entity=entity)
    held = (steps.join(steps_done, on=["d", "t"], how="semi")
            .join(clk.select("d", "t", "base"), on=["d", "t"], how="inner")
            .select(key, pl.col("base").alias("period"), "w_start").unique())
    if fw is not None:
        held = held.join(fw.starts.select(key, "period", "w_start").unique(), on=[key, "period", "w_start"],
                         how="anti")
    if held.height > 0:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0664", sorted(set(held.get_column(key).to_list())),
                                  solve=solve, what=what)


def carried(d, rows: pl.DataFrame, key: str, kind: str, solve: "str | None") -> pl.DataFrame:
    """``rows`` (:func:`window_rows`) with the carried realised part of each window an earlier solve began:
    ``carried`` (the realised value), ``carried_hours`` and ``carried_limit`` (null where the window starts in the
    solve).  Such a window without a carry starts at the solve's first step (W-0663)."""
    empty = rows.with_columns(carried=pl.lit(0.0), carried_hours=pl.lit(0.0), carried_limit=pl.lit(None, pl.Float64))
    earlier = rows.filter(~pl.col("reached"))
    if earlier.height == 0:
        return empty
    carry = getattr(d, "window_realized", None)
    if _has_rows(carry):
        carry = (carry.filter(pl.col("kind") == kind)
                 .select(pl.col("entity").alias(key), "period", pl.col("start").round(6).alias("_ws"),
                         carried="value", carried_hours="hours", carried_limit="limit"))
        earlier = (earlier.with_columns(_ws=pl.col("w_start").round(6))
                   .join(carry, on=[key, "period", "_ws"], how="left").drop("_ws"))
    else:
        earlier = earlier.with_columns(carried=pl.lit(None, pl.Float64), carried_hours=pl.lit(None, pl.Float64),
                                       carried_limit=pl.lit(None, pl.Float64))
    missing = earlier.filter(pl.col("carried_hours").is_null())
    if missing.height > 0:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0663", sorted(set(missing.get_column(key).to_list())), solve=solve, what=kind)
    earlier = earlier.with_columns(pl.col("carried").fill_null(0.0), pl.col("carried_hours").fill_null(0.0))
    return pl.concat([empty.filter(pl.col("reached")), earlier.select(empty.columns)], how="vertical").sort(
        key, "d_end", "t_end")


def with_limits(rows: pl.DataFrame, values: pl.DataFrame, key: str) -> pl.DataFrame:
    """``rows`` (:func:`carried`) with ``limit``: the carried value of a window an earlier solve began, else the value
    of ``values`` (:func:`first_step_values`) at the window's first step (null where none)."""
    first = values.select(key, pl.col("d").alias("d_first"), pl.col("t").alias("t_first"), pl.col("value").alias("_v"))
    return (rows.join(first, on=[key, "d_first", "t_first"], how="left")
            .with_columns(limit=pl.coalesce("carried_limit", "_v")).drop("_v"))


# ---------------------------------------------------------------------------
# Terms on the window's steps
# ---------------------------------------------------------------------------


def _typed(frame: pl.DataFrame, dtypes: dict) -> pl.DataFrame:
    """``frame`` with each column of ``dtypes`` cast to its dtype (``_WD`` / ``_WT`` take those of d / t)."""
    of = {**dtypes, _WD: dtypes["d"], _WT: dtypes["t"]}
    return frame.with_columns([pl.col(c).cast(of[c]) for c in frame.columns if c in of])


def on_window_rows(expr, weights: pl.DataFrame, key: str, dtypes: dict, *, per_step: bool = True):
    """``Σ_cells weight·expr`` on the rows ``(key, d, t)`` = each window's last step.  ``weights``: ``(key, d_end,
    t_end, d, [t], weight)`` — each cell of ``expr`` (``(key, d, t)`` per step; ``(key, d)`` with ``per_step``
    False) that a window sums, with its weight [h]."""
    cells = [key, "d", "t"] if per_step else [key, "d"]
    frame = _typed(weights.select(*cells, pl.col("d_end").alias(_WD), pl.col("t_end").alias(_WT),
                                  pl.col("weight").alias("value")), dtypes)
    weight = Param((*cells, _WD, _WT), frame)
    mapped = Sum(Where(expr, frame.select(*cells, _WD, _WT)) * weight, over=tuple(cells[1:]))
    rows = frame.select(_WD, _WT).unique().with_columns(d=pl.col(_WD), t=pl.col(_WT))
    return Sum(Where(mapped, rows), over=(_WD, _WT))


def _row_frame(rows: pl.DataFrame, key: str, dtypes: dict, value: "str | None" = None) -> pl.DataFrame:
    """``(key, d, t[, value])`` of ``rows`` (``d_end`` / ``t_end``), cast to ``dtypes``."""
    cols = [pl.col(key), pl.col("d_end").alias("d"), pl.col("t_end").alias("t")]
    if value is not None:
        cols.append(pl.col(value).alias("value"))
    return _typed(rows.select(cols).sort(key, "d", "t"), dtypes)


# ---------------------------------------------------------------------------
# Window flow limits of a flow group
# ---------------------------------------------------------------------------

#: ``(row family, sense, limit kind)`` of the window flow limits.
FLOW_FAMILIES: tuple[tuple[str, str, str], ...] = (("maxWindow_flow", "<=", MAX_KIND),
                                                    ("minWindow_flow", ">=", MIN_KIND))


def add_window_flow(b, flow) -> None:
    """{max,min}Window_flow: the net flow into a flow group over each window (``flow``: ``_group_flow``)."""
    d = b.d
    lengths = flow_lengths(d)
    if flow is None or lengths is None:
        return
    windows = window_rows(d, lengths, "g", what=FLOW_WHAT, entity="flowGroup", solve=b.solve_name,
                          nodes=d.group_process_node.select("g", "n"))
    if windows is None:
        return
    dtypes = {"g": d.group_process_node.schema["g"], "d": b.v_flow.frame.schema["d"],
              "t": b.v_flow.frame.schema["t"]}

    # ─── EQ. ─── maxWindow_flow, minWindow_flow ──────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(d′,t′) ∈ w} Δ[d′,t′]·F[g,d′,t′]  ≤  max_window_flow[g,w]·(H[w] + H_c[g,w]) − R_c[g,w]   (maxWindow_flow)
    #                                      ≥  min_window_flow[g,w]·(H[w] + H_c[g,w]) − R_c[g,w]   (minWindow_flow)
    #   ∀ g with flow_window W[g,d] and the limit, window w of W hours ending at (d, t) inside the solve; the row sits
    #   at (g, d, t); no row where the limit of w is inf (max) / −inf (min) or not given
    #   F = net flow into the group (_cumulative_invest._group_flow, as {max,min}Cumulative_flow), MW
    #   Δ = step duration [h] (plain hours: no timestep weight, no annualisation); H[w] = Σ_{(d′,t′) ∈ w} Δ[d′,t′]
    #   limit[g,w] = the limit at the first step of w on its path (a time series gives each window its own value;
    #   with new_stepduration the first solve step, the mean of its time steps)
    #   R_c / H_c / the limit = the realised net flow (MWh), hours and first-step value of w in earlier solves
    #   (window_realized; 0 / 0 / none when w starts in the solve)
    # The average net flow into the group over each window of flow_window hours stays within the limit (e.g. a weekly
    # minimum release).  Windows: model/_windows.py (from the timeline's first step, or midnight / Monday 00:00 on a
    # date-time timeline; a gap or a representative block's start ends a window; each forecast's path its own window).
    # A window that an earlier roll or solve began counts its realised part through the carry, so the realised flow
    # of every window stays within the limit; a window the solve does not see to its end gets no row there.  Works
    # with the period limits {max,min}Cumulative_flow_* (their own rows).  No compliance fee (one sense per family).
    flow_sum = on_window_rows(flow, windows.members, "g", dtypes)
    for name, sense, kind in FLOW_FAMILIES:
        param = getattr(d, f"pdt_{kind}", None)
        groups = _entities(param, "g")
        if not groups:
            continue
        rows = windows.rows.filter(pl.col("g").is_in(groups))
        rows = with_limits(carried(d, rows, "g", kind, b.solve_name), first_step_values(d, param, "g"), "g")
        rows = rows.filter(pl.col("limit").is_not_null() & pl.col("limit").is_finite())
        if rows.height == 0:
            continue
        rhs = rows.with_columns(value=pl.col("limit") * (pl.col("hours") + pl.col("carried_hours"))
                                - pl.col("carried"))
        b.m.add_cstr(
            name,
            over      = _row_frame(rows, "g", dtypes),
            sense     = sense,
            lhs_terms = {"flow": flow_sum},
            rhs_terms = {"limit": Param(("g", "d", "t"), _row_frame(rhs, "g", dtypes, "value"))},
        )


# ---------------------------------------------------------------------------
# User constraints per window (constraint_period_method window_total)
# ---------------------------------------------------------------------------

#: ``(cdt field, sense, row family)`` of the window_total rows.
TOTAL_FAMILIES: tuple[tuple[str, str, str], ...] = (
    ("cdt_eq", "==", "process_constraint_equal_window_total"),
    ("cdt_le", "<=", "process_constraint_less_than_window_total"),
    ("cdt_ge", ">=", "process_constraint_greater_than_window_total"),
)


def _check_constraints(d, cns: list[str]) -> None:
    """A state coefficient or a compliance fee on a window_total constraint: error naming the constraints."""
    state = getattr(d, "p_node_constraint_state_coeff", None)
    if state is not None:
        bad = sorted(set(_collected(state.frame).get_column("cn").cast(pl.Utf8).to_list()) & set(cns))
        if bad:
            raise FlexToolConfigError(
                f"User constraints with constraint_period_method window_total cannot have a constraint_state_coeff: "
                f"{', '.join(bad)}. A storage state summed over the time steps of a window is not an energy.")
    for side in ("above", "below"):
        fee = getattr(d, f"p_constraint_fee_{side}", None)
        if fee is None:
            continue
        bad = sorted(set(_collected(fee.frame).get_column("cn").cast(pl.Utf8).to_list()) & set(cns))
        if bad:
            raise FlexToolConfigError(
                f"User constraints {', '.join(bad)}: fee_{side} is not available with constraint_period_method "
                "window_total (the window rows are hard limits).")


def add_window_total(b, cns: list[str], step_terms: list, capacity_terms: list, const_terms: list) -> None:
    """process_constraint_{equal,less_than,greater_than}_window_total: the constraints ``cns`` per window.
    ``step_terms``: the flow and online terms ``(cn, d, t)``; ``capacity_terms``: ``(cn, d)``; ``const_terms``: the
    existing / carried capacity constants, Params ``(cn, d)`` (``_user_constraints._eq_user_constraints``)."""
    from flextool.engine.model.core._objective import _sum_terms
    from flextool.engine.model.core._user_constraints import _user_constraint_live_keys

    d = b.d
    _check_constraints(d, cns)
    lengths = constraint_lengths(d)
    if lengths is None:
        return
    idx = getattr(d, "flow_constraint_idx", None)
    nodes = (pl.concat([idx.select("cn", pl.col(end).cast(pl.Utf8).alias("n")) for end in ("source", "sink")])
             if _has_rows(idx) else None)
    windows = window_rows(d, lengths, "cn", what=CONSTRAINT_WHAT, entity="constraint", solve=b.solve_name,
                          nodes=nodes)
    if windows is None:
        return
    senses = [(field, sense, name, getattr(d, field, None)) for field, sense, name in TOTAL_FAMILIES]
    cn_dtype = next(rows.schema["cn"] for _f, _s, _n, rows in senses if _has_rows(rows))
    dtypes = {"cn": cn_dtype, "d": d.dt.schema["d"], "t": d.dt.schema["t"]}
    rows = with_limits(carried(d, windows.rows, "cn", TOTAL_KIND, b.solve_name),
                       first_step_values(d, getattr(d, "pdt_constraint_window_constant", None), "cn"), "cn")
    # Not given: the constant's default (0); inf (less_than) / −inf (greater_than) is no row (the reader refuses the
    # other infinities).
    rows = rows.with_columns(pl.col("limit").fill_null(0.0)).filter(pl.col("limit").is_finite())
    # The capacity terms and the existing / carried constants count the hours of each period of the window, and the
    # realised hours of a carried window in the row's own period.
    per_period = pl.concat([
        windows.members.group_by("cn", "d_end", "t_end", "d").agg(pl.col("weight").sum()),
        rows.filter(pl.col("carried_hours") > 0).select("cn", "d_end", "t_end", pl.col("d_end").alias("d"),
                                                         weight="carried_hours")], how="vertical")
    per_period = (per_period.group_by("cn", "d_end", "t_end", "d").agg(pl.col("weight").sum())
                  .sort("cn", "d_end", "t_end", "d"))
    consts = pl.DataFrame(schema={"cn": pl.Utf8, "d_end": pl.Utf8, "t_end": pl.Utf8, "const": pl.Float64})
    for const in const_terms:
        frame = _utf8(_collected(const.frame), ("cn", "d")).select("cn", "d", pl.col("value").cast(pl.Float64))
        consts = pl.concat([consts, per_period.join(frame, on=["cn", "d"], how="inner")
                            .select("cn", "d_end", "t_end", const=pl.col("weight") * pl.col("value"))])
    consts = consts.group_by("cn", "d_end", "t_end").agg(pl.col("const").sum())
    rows = (rows.join(consts, on=["cn", "d_end", "t_end"], how="left")
            .with_columns(value=pl.col("limit") - pl.col("carried") - pl.col("const").fill_null(0.0)))

    # ─── EQ. ─── process_constraint_{equal,less_than,greater_than}_window_total ──
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{(d′,t′) ∈ w} Δ[d′,t′]·( Σ_{(p,s,k) ∈ flow_constraint[cn]} v_flow[p,s,k,d′,t′]·unitsize[p]·flow_coef[p,s,k,cn]
    #                           + Σ_{(p,s,k) ∈ flow_constraint[cn] ∩ twoway1var_arcs} v_flow_back[p,s,k,d′,t′]
    #                                                                     ·unitsize[p]·flow_coef[p,s,k,cn]
    #                           + Σ_{p ∈ process_online} v_online[p,d′,t′]·online_coef[p,cn] )
    #   + Σ_{d′} (H[w,d′] + H_c[cn,w]·[d′ = d])·( Σ_e inv[e,d′]·invested_coef[e,cn] + Σ_e con[e,d′]·in_construction_coef
    #       + Σ_e v_divest[e,d′]·us[e]·retired_coef[e,cn] + Σ_e pre[e,d′]·prebuilt_coef[e,cn]
    #       + Σ_e cap[e,d′]·capacity_coef[e,cn] + the existing / carried capacity constants )
    #   = / ≤ / ≥  constant[cn,w] − R_c[cn,w]
    #   ∀ cn ∈ constraint_window_total with constraint_window W[cn,d], window w of W hours ending at (d, t) inside the
    #   solve; the row sits at (cn, d, t); the sense from cdt_{eq,le,ge}; no row where constant[cn,w] is inf
    #   (less_than) / −inf (greater_than)
    #   Δ = step duration [h] (plain hours: no timestep weight, no annualisation); H[w,d′] = Σ Δ over the steps of w
    #   in period d′ (a window on a forecast's path may start in the period it branches from)
    #   constant[cn,w] = constant at the first step of w (a time series gives each window its own value; not given:
    #   0), not annualised
    #   R_c / H_c / constant = the realised flow and online terms, the realised hours and the first-step constant of w
    #   in earlier solves (window_realized; 0 / 0 / none when w starts in the solve)
    # inv, con, pre, cap, us and the constants as in process_constraint_* (_user_constraints._eq_user_constraints).
    # One row per window over the window's total: flows in MWh, units online in unit-hours, capacity terms times the
    # window's hours, so a coefficient keeps its per-step meaning (flow − (16/24)·capacity ≤ 0 per 24-h window:
    # at most 16 full-load hours a day); constant per window.  State terms are rejected (a state summed over steps is
    # not an energy), and so are compliance fees.  Each forecast's path is its own window (no probability weight).
    # A row whose terms all vanish in the solve is left out: an error where the constants break it, else W-0004.
    step = _sum_terms(step_terms)
    period = _sum_terms(capacity_terms)
    parts = []
    if step is not None:
        parts.append(on_window_rows(step, windows.members, "cn", dtypes))
    if period is not None:
        parts.append(on_window_rows(period, per_period.filter(pl.col("cn").is_in(rows.get_column("cn").unique()
                                                                                   .to_list())),
                                    "cn", dtypes, per_step=False))
    live = _user_constraint_live_keys([t for t in (step, period) if t is not None])
    member_periods = windows.members.select("cn", "d_end", "t_end", "d").unique()
    if "*" in live:
        has_var = rows.select("cn", "d_end", "t_end")
    else:
        keys = pl.DataFrame([k.split("\x1f") for k in sorted(live)], schema={"cn": pl.Utf8, "d": pl.Utf8},
                            orient="row")
        has_var = member_periods.join(keys, on=["cn", "d"], how="semi").select("cn", "d_end", "t_end").unique()
    empty = rows.join(has_var, on=["cn", "d_end", "t_end"], how="anti")
    rows = rows.join(has_var, on=["cn", "d_end", "t_end"], how="semi")
    contribution = _sum_terms(parts)
    for field, sense, name, cdt in senses:
        if not _has_rows(cdt):
            continue
        of_sense = cdt.select(pl.col("cn").cast(pl.Utf8)).unique().get_column("cn").to_list()
        _check_empty(b, empty.filter(pl.col("cn").is_in(of_sense)), sense)
        part = rows.filter(pl.col("cn").is_in(of_sense))
        if part.height == 0 or contribution is None:
            continue
        b.m.add_cstr(
            name,
            over      = _row_frame(part, "cn", dtypes),
            sense     = sense,
            lhs_terms = {"contribution": contribution},
            rhs_terms = {"constant": Param(("cn", "d", "t"), _row_frame(part, "cn", dtypes, "value"))},
        )


def _check_empty(b, rows: pl.DataFrame, sense: str) -> None:
    """The window rows without a variable in the solve (``0 sense value``): an error where they break, else W-0004."""
    if rows.height == 0:
        return
    tol = 1e-9
    holds = {"==": lambda v: abs(v) <= tol, "<=": lambda v: v >= -tol, ">=": lambda v: v <= tol}[sense]
    failing, holding = [], {}
    for cn, d_end, t_end, value in rows.select("cn", "d_end", "t_end", "value").iter_rows():
        text = f"window ending at {d_end} {t_end}: 0 {sense} {value:g}"
        if holds(value):
            holding.setdefault(cn, []).append(text)
        else:
            failing.append(f"{cn} ({text})")
    where = f"solve '{b.solve_name}'" if b.solve_name else "this solve"
    if failing:
        raise FlexToolConfigError(
            f"User constraints without any variable in {where} cannot hold: {', '.join(failing)}. Their "
            "coefficients only refer to flows, units online, investments or retirements that this solve does not "
            "have. Remove the constraint from the solve, or give it a term that the solve has.")
    from flextool import run_warnings
    run_warnings.warn_grouped("W-0004", sorted(holding), solve=b.solve_name or "this solve", per_run=True,
                              details={cn: "; ".join(cases) for cn, cases in sorted(holding.items())})
