"""storage_balance_window: the storage state at the end of each window equals the state at its start, per storage
and per storage group (the summed state of the group's storages).

The windows are :mod:`flextool.engine.model._windows` (user docs: reference/storages.md "Windows").  The state the
window starts from, S⁻, is the state before the window's first step f, as the storage balance sees it
(:func:`start_sources`): the state of the step f continues from (``_self_discharge.state_links``: the previous
step, or the wrap of a cyclic binding method), ``v_state_rp_start`` at a representative block's first step, the
carried state (``p_roll_continue_state``) or the fix_start energy at the solve's first step, the upper plan's
start of a later period of a roll (``_self_discharge.period_start_first``) at that period's first step, or the state
of f itself at an open first step (no state change there).  A window that began in an earlier solve (a roll, a solve
of a chain) starts from the state that solve handed over (``FlexData.window_start_state``, a point of the realized timeline
read through the ends the solve continues from, ``solve._realized_windows``; ``window_start_handoff`` is the
producer).
"""
from __future__ import annotations

import polars as pl
from polar_high import Param, Sum, Where

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _self_discharge
from flextool.engine.model import _windows
from flextool.engine.model._common import _has_rows, _var_view
from flextool.engine.preprocess._step_relations import in_solve_order
from flextool.engine.model.core._context import _Build
from flextool.engine.model.core._node_balance import start_energy_terms
from flextool.engine.input._axis_enums import keys_utf8

WHAT = "storage_balance_window"
NODE, GROUP = "node", "group"
_KEY = ["n", "d_f", "t_f"]


def node_lengths(d) -> "pl.DataFrame | None":
    """``(n, d, value)`` (Utf8 keys): the storage_balance_window [h] of each storage node in the solve."""
    param, state = getattr(d, "p_storage_balance_window", None), getattr(d, "nodeState", None)
    if param is None or not _has_rows(state):
        return None
    out = (keys_utf8(param.frame, ("n", "d"))
           .join(keys_utf8(state.select("n")), on="n", how="semi")
           .join(keys_utf8(d.dt.select("d").unique()), on="d", how="semi"))
    return out.select("n", "d", "value") if out.height > 0 else None


def group_lengths(d) -> "tuple[pl.DataFrame, pl.DataFrame] | None":
    """``((g, d, value), (g, n))`` (Utf8 keys): the storage_balance_window [h] of each storage group in the solve and
    its storages in the solve; None without one."""
    param, members, state = (getattr(d, "pg_storage_balance_window", None), getattr(d, "group_storage_member", None),
                             getattr(d, "nodeState", None))
    if param is None or not _has_rows(members) or not _has_rows(state):
        return None
    members = keys_utf8(members, ("g", "n")).join(keys_utf8(state.select("n")), on="n", how="semi")
    lengths = (keys_utf8(param.frame, ("g", "d"))
               .join(members.select("g").unique(), on="g", how="semi")
               .join(keys_utf8(d.dt.select("d").unique()), on="d", how="semi"))
    if lengths.height == 0:
        return None
    return lengths.select("g", "d", "value"), members.join(lengths.select("g").unique(), on="g", how="semi")


def storage_of(d) -> dict[str, str]:
    """``{state node: storage}`` (``storage_state_node``): the names to show for storage nodes."""
    link = getattr(d, "storage_state_node", None)
    if not _has_rows(link):
        return {}
    return {str(n): str(s) for s, n in keys_utf8(link.select("storage", "n")).iter_rows()}


def _storage_names(d, nodes) -> list[str]:
    """The storage names of state nodes (a built-in storage's state node by its storage, ``storage_state_node``)."""
    of = storage_of(d)
    return sorted({of.get(str(n), str(n)) for n in nodes})


def _check(d, nodes: "pl.DataFrame | None", groups) -> None:
    """The configuration errors of balance windows: a storage with bind_intraperiod_blocks (its state is constant
    within a block).  A roll that does not see the end of a window it realises a part of
    (:func:`_windows.check_rolls_see_windows`) and a window boundary inside a coarse step of a node balanced per
    coarse step (``new_stepduration`` of a group, :func:`_check_coarse`) are checked on the windows."""
    windowed = [f for f in (nodes.select("n") if nodes is not None else None,
                            groups[1].select("n") if groups is not None else None) if f is not None]
    all_nodes = pl.concat(windowed, how="vertical").unique() if windowed else None
    nsb = getattr(d, "nodeStateBlock", None)
    if all_nodes is not None and _has_rows(nsb):
        bad = all_nodes.join(keys_utf8(nsb.select("n")), on="n", how="semi")
        if bad.height > 0:
            raise FlexToolConfigError(
                f"storage {', '.join(repr(s) for s in _storage_names(d, bad['n'].to_list()))}: {WHAT} cannot be used "
                f"with storage_binding_method bind_intraperiod_blocks (the state is constant within each block); "
                f"use bind_within_timeblock or a *_blended_weights method.")


def _check_coarse(d, steps: pl.DataFrame, key: str, members: "pl.DataFrame | None") -> None:
    """A window boundary inside a coarse step (a node of a group with a longer ``new_stepduration``): error."""
    coarse = getattr(d, "node_coarse_step", None)
    if not _has_rows(coarse):
        return
    coarse = keys_utf8(coarse.select("n", "d", "b_first", "t"))
    per = steps if key == "n" else steps.join(members, on="g", how="inner")
    split = (per.join(coarse, on=["n", "d", "t"], how="inner")
             .group_by(key, "n", "d", "b_first").agg(pl.col("w_start").n_unique().alias("_k"))
             .filter(pl.col("_k") > 1))
    if split.height > 0:
        row = in_solve_order(split, d.dt, by=(key,), step="b_first").row(0, named=True)
        name = _storage_names(d, [row["n"]])[0] if key == "n" else f"group '{row['g']}'"
        raise FlexToolConfigError(
            f"storage {name if key == 'g' else repr(name)}: {WHAT} puts a window boundary inside the coarse step "
            f"starting at '{row['b_first']}' of period '{row['d']}' (the new_stepduration of its group); a window "
            f"must start and end on the storage's own time steps.")


# ---------------------------------------------------------------------------
# The state a window starts from
# ---------------------------------------------------------------------------


def start_sources(d, firsts: pl.DataFrame) -> pl.DataFrame:
    """``firsts`` (any row columns, ``n``, ``d_f``, ``t_f``: a node and the first step of a window) with ``src`` and
    ``(d_s, t_s)``: where the state before that step lies.  ``src``: ``state`` (v_state at (d_s, t_s): the linked
    previous step, or f itself at an open first step), ``rp_start`` (v_state_rp_start at f), ``roll`` (the carried
    state), ``period_start`` (the upper plan's start of a later period of a roll,
    :func:`_self_discharge.period_start_first`) or ``fix_start`` (the fix_start energy); (d_s, t_s) null for the
    last three.  Raises when a step has no
    previous state (an internal error)."""
    has_rp = _has_rows(getattr(d, "nodeState_rp", None))
    has_nsb = _has_rows(getattr(d, "nodeStateBlock", None))
    links = (_self_discharge.previous_steps(_self_discharge.state_links(d, has_rp=has_rp, has_nsb=has_nsb))
             .rename({"d": "d_f", "t": "t_f", "d_prev": "d_s", "t_prev": "t_s"}))
    rest = keys_utf8(firsts, [c for c in firsts.columns if c in ("n", "g", "d_f", "t_f", "d_end", "t_end", "period")])
    parts = [rest.join(links, on=_KEY, how="inner").with_columns(src=pl.lit("state"))]
    rest = rest.join(links.select(_KEY).unique(), on=_KEY, how="anti")

    def take(cells: "pl.DataFrame | None", src: str, same_step: bool) -> None:
        nonlocal rest
        if not _has_rows(cells) or rest.height == 0:
            return
        cells = keys_utf8(cells.select("n", "d", "t")).rename({"d": "d_f", "t": "t_f"}).unique()
        hit = rest.join(cells, on=_KEY, how="semi")
        parts.append(hit.with_columns(src=pl.lit(src),
                                      d_s=pl.col("d_f") if same_step else pl.lit(None, pl.Utf8),
                                      t_s=pl.col("t_f") if same_step else pl.lit(None, pl.Utf8)))
        rest = rest.join(cells, on=_KEY, how="anti")

    if has_rp and _has_rows(getattr(d, "rp_block_first", None)):
        take(keys_utf8(d.nodeState_rp.select("n")).join(keys_utf8(d.rp_block_first.select("d", "t")), how="cross"),
             "rp_start", True)
    take(_self_discharge.roll_first(d), "roll", False)
    take(_self_discharge.period_start_first(d), "period_start", False)
    take(_self_discharge.fix_start_first(d), "fix_start", False)
    take(_self_discharge.open_first(d), "state", True)
    if rest.height > 0:
        raise FlexToolConfigError(f"{WHAT}: the storage step {rest.select(_KEY).row(0)} has no previous state "
                                  "(an internal error).")
    cols = [*firsts.columns, "src", "d_s", "t_s"]
    parts = [p.select(cols) for p in parts if p.height > 0]
    if not parts:
        return pl.DataFrame(schema={**rest.schema, "src": pl.Utf8, "d_s": pl.Utf8, "t_s": pl.Utf8}).select(cols)
    return pl.concat(parts, how="vertical")


def _carried(d, kind: str, frame: pl.DataFrame, key: str) -> pl.DataFrame:
    """``frame`` (``key``, ``period``, ``w_key``, …) with the carried window-start ``value`` (MWh, null where
    none matches) of ``d.window_start_state`` (kind ``kind``, :func:`_windows.with_carry`)."""
    return _windows.with_carry(frame, getattr(d, "window_start_state", None), kind, key, {"value": "value"})


def _window_starts(d, fw: "_windows.FixedWindows", key: str, kind: str, solve: "str | None") -> pl.DataFrame:
    """``(key, d_end, t_end, period, w_start, d_f, t_f, carried)``: each closing window's first step and, for a
    window that began in an earlier solve, the carried state at its start (MWh).  Such a window without a carried
    state starts at the solve's first step (W-0660)."""
    out = (fw.first.join(fw.starts, on=[key, "d_end", "t_end"], how="inner")
           .rename({"d_first": "d_f", "t_first": "t_f"}))
    earlier = _carried(d, kind, out.filter(~pl.col("reached")), key)
    missing = earlier.filter(pl.col("value").is_null())
    if missing.height > 0:
        from flextool import run_warnings
        names = (_storage_names(d, missing["n"].to_list()) if key == "n"
                 else sorted(set(missing[key].to_list())))
        run_warnings.warn_grouped("W-0660", names, solve=solve)
    return pl.concat([out.filter(pl.col("reached")).with_columns(carried=pl.lit(None, pl.Float64)),
                      earlier.rename({"value": "carried"}).select(*out.columns, "carried")], how="vertical")


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


def _typed(b: _Build, frame: pl.DataFrame, rename: "dict | None" = None, g_dtype=None) -> pl.DataFrame:
    """Utf8 ``frame`` cast onto v_state's dtypes (``rename``: {column: v_state dim}); ``g`` onto ``g_dtype``."""
    schema = b.v_state.frame.schema
    rename = rename or {}
    exprs = []
    for c in frame.columns:
        dim = rename.get(c, c)
        if dim in schema:
            exprs.append(pl.col(c).cast(schema[dim], strict=False))
        elif c == "g" and g_dtype is not None:
            exprs.append(pl.col(c).cast(g_dtype, strict=False))
    return frame.with_columns(exprs) if exprs else frame


def group_sum(b: _Build, term, gmap: pl.DataFrame, g_dtype):
    """``term`` (n, d, t; a Param or an expression) summed over the storages of each group: (g, d, t) at the rows of
    ``gmap`` (g, n, d, t; typed as v_state, ``g`` as ``g_dtype``)."""
    if isinstance(term, Param):
        frame = (keys_utf8(term.frame).join(keys_utf8(gmap), on=["n", "d", "t"], how="inner")
                 .group_by("g", "d", "t").agg(pl.col("value").sum()).sort("g", "d", "t"))
        return Param(("g", "d", "t"), _typed(b, frame, g_dtype=g_dtype))
    return Sum(Where(term, gmap), over=("n",))


def _start_terms(b: _Build, rows: pl.DataFrame, row_keys: list[str], g_dtype) -> "tuple[dict, pl.DataFrame]":
    """``(lhs terms, constants)`` of −S⁻ summed onto the rows ``row_keys`` (``n, d, t`` or ``g, d, t``); ``rows``:
    ``(*row_keys, n, src, d_s, t_s, carried)``, one per row and storage.  ``constants``: ``(*row_keys, value)`` (MWh,
    the right-hand side: carried states)."""
    d = b.d
    su = d.p_state_unitsize
    group = "g" in row_keys
    over_extra = ("n",) if group else ()
    terms: dict = {}
    for src, var in (("state", b.v_state), ("rp_start", getattr(b, "v_state_rp_start", None))):
        part = rows.filter(pl.col("src") == src)
        if part.height == 0 or var is None:
            continue
        view = _var_view(var, "__window_start", {"d": "d_back", "t": "t_back"}, to_axis=True)
        frame = _typed(b, part.select(*row_keys, *over_extra, pl.col("d_s").alias("d_back"),
                                      pl.col("t_s").alias("t_back")), {"d_back": "d", "t_back": "t"}, g_dtype)
        terms[f"start_{src}"] = -Sum(Where(view * su, frame), over=(*over_extra, "d_back", "t_back"))
    fixed = rows.filter(pl.col("src") == "fix_start")
    if fixed.height > 0:
        cells = fixed.select("n", "d", "t").unique()
        for name, term in start_energy_terms(b, _typed(b, cells), weighted=False).items():
            if group:
                term = group_sum(b, term, _typed(b, fixed.select("g", "n", "d", "t"), g_dtype=g_dtype), g_dtype)
            terms[f"start_{name}"] = -term
    const = rows.filter(pl.col("src") == "roll").drop("carried")
    if const.height > 0:
        roll = keys_utf8(d.p_roll_continue_state.frame.select("n", "value"))
        const = const.join(roll, on="n", how="inner").select(*row_keys, "value")
    else:
        const = pl.DataFrame(schema={**{k: pl.Utf8 for k in row_keys}, "value": pl.Float64})
    planned = rows.filter(pl.col("src") == "period_start")
    if planned.height > 0:
        planned = planned.join(_self_discharge.period_start_first(d).rename({"d": "d_f", "t": "t_f"}),
                               on=["n", "d_f", "t_f"], how="inner").select(*row_keys, "value")
        const = pl.concat([const, planned], how="vertical")
    carried = rows.filter(pl.col("carried").is_not_null()).select(*row_keys, pl.col("carried").alias("value"))
    seam_terms, seam_const = _seam_start_terms(b, rows, row_keys, g_dtype)
    terms.update(seam_terms)
    const = (pl.concat([const, carried, seam_const], how="vertical").group_by(*row_keys)
             .agg(pl.col("value").sum()).sort(*row_keys))
    return terms, const


def _seam_start_terms(b: _Build, rows: pl.DataFrame, row_keys: list[str], g_dtype) -> "tuple[dict, pl.DataFrame]":
    """The part of −S⁻ at a window that starts at a max holding time's seam (``_storage_holding.seam_steps``: the
    first step of a period whose state continues from another period): S⁻ moves by B[d_f] − B_prev there, as in
    nodeBalance_eq.  ``(lhs terms, constants)`` onto ``row_keys``; constants (RHS) −b_prev of a carried seam."""
    from flextool.engine.model.core._storage_holding import holding, reference, seam_steps

    empty = pl.DataFrame(schema={**{k: pl.Utf8 for k in row_keys}, "value": pl.Float64})
    h = holding(b.d)
    seams = seam_steps(b.d, h) if h is not None else None
    if seams is None or seams.height == 0 or "d_f" not in rows.columns:
        return {}, empty
    hit = (rows.filter(pl.col("src").is_in(["state", "roll"]))
           .join(seams.rename({"d": "d_f", "t": "t_f"}), on=["n", "d_f", "t_f"], how="inner"))
    if hit.height == 0:
        return {}, empty
    group = "g" in row_keys
    ref = Param(("n", "d"), reference(b.d, h))
    terms: dict = {}

    def add(frame: pl.DataFrame, period: str, prefix: str, sign: float) -> None:
        cells = _typed(b, frame.select(*dict.fromkeys([*row_keys, "n", period])).unique(), {period: "d"}, g_dtype)
        for name, term in start_energy_terms(b, cells.drop("g").unique() if group else cells, weighted=False, share=ref,
                                             prefix=prefix, period=period).items():
            if group:
                term = group_sum(b, term, _typed(b, frame.select("g", "n", "d", "t"), g_dtype=g_dtype), g_dtype)
            terms[f"start_{name}"] = -term if sign > 0 else term

    add(hit.with_columns(d_upper=pl.col("d_f")), "d_upper", "seam", 1.0)
    link = hit.filter(pl.col("kind") == "link")
    if link.height > 0:
        add(link.with_columns(d_previous=pl.col("d_prev")), "d_previous", "seam_prev", -1.0)
    carry = hit.filter(pl.col("kind") == "carry")
    const = (carry.select(*row_keys, value=-pl.col("b_prev")) if carry.height > 0 else empty)
    return terms, const


def _window_rows(d, fw: "_windows.FixedWindows", key: str, kind: str, members: "pl.DataFrame | None",
                 solve: "str | None") -> pl.DataFrame:
    """``(key, d, t, n, src, d_s, t_s, carried, d_f, t_f)``: per closing window (its last step (d, t), its first
    step (d_f, t_f)) and storage, where the
    state before the window lies; a window that began in an earlier solve with a carried state has one row per
    window with ``src`` ``carried`` (and n null for a group).  A window of one time step (it starts in the solve at
    the step it ends at) has no row: a cycle over one step is no cycle, the step's state change stays free."""
    starts = _window_starts(d, fw, key, kind, solve)
    starts = starts.filter(~(pl.col("reached") & (pl.col("d_f") == pl.col("d_end"))
                             & (pl.col("t_f") == pl.col("t_end"))))
    carried = starts.filter(pl.col("carried").is_not_null())
    resolve = starts.filter(pl.col("carried").is_null())
    if key == "g":
        resolve = resolve.join(members, on="g", how="inner")
    src = start_sources(d, resolve.select(*dict.fromkeys([key, "d_end", "t_end", "n", "d_f", "t_f"])))
    src = src.with_columns(carried=pl.lit(None, pl.Float64))
    cols = [key, "d_end", "t_end"] + (["n"] if key == "g" else []) + ["src", "d_s", "t_s", "carried", "d_f", "t_f"]
    car = carried.select(key, "d_end", "t_end", *([pl.lit(None, pl.Utf8).alias("n")] if key == "g" else []),
                         src=pl.lit("carried"), d_s=pl.lit(None, pl.Utf8), t_s=pl.lit(None, pl.Utf8),
                         carried=pl.col("carried"), d_f=pl.lit(None, pl.Utf8), t_f=pl.lit(None, pl.Utf8))
    out = pl.concat([src.select(cols), car.select(cols)], how="vertical")
    return out.rename({"d_end": "d", "t_end": "t"})


def _eq_storage_balance_window(b: _Build) -> None:
    """storage_balance_window: the state of a storage (a group: the summed state of its storages) at the end of each
    window equals the state before the window."""
    d = b.d
    if not b.has_storage:
        return
    nodes, groups = node_lengths(d), group_lengths(d)
    if nodes is None and groups is None:
        return
    _check(d, nodes, groups)
    su = d.p_state_unitsize

    # ─── EQ. ─── storage_balance_window ──────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_state[n,d,t_l]·state_unitsize[n] − S⁻[n,f]·state_unitsize[n] = 0
    #   ∀ n with storage_balance_window W[n,d], window w of length W ending at (d, t_l) inside the solve, w more than
    #     one time step (f ≠ t_l, or w began in an earlier solve)
    #   f = the first step of w on the path of (d, t_l); S⁻[n,f] = the state before f as nodeBalance_eq sees it:
    #     v_state[n,d′,t⁻] of the step f continues from (by storage_binding_method; the wrap of a cyclic method),
    #     v_state_rp_start[n,d,f] at a representative block's first step, v_state[n,d,f] at an open first step;
    #     the carried state roll_continue_state[n] / the fix_start energy storage_state_start[n]·(existing[n,d] +
    #     invested·su − retired·su) at the solve's first step (constants and capacity terms, MWh);
    #     the upper plan's start period_start[n,d] (MWh) at the first step of a later period of a roll
    #     (_self_discharge.period_start_first);
    #     the carried window start (window_start_state, MWh) when w began in an earlier solve;
    #     + B[n,d_f] − B_prev[n] where f is a max holding time's seam (the first step of a period whose state continues
    #     from another period, as in nodeBalance_eq: _storage_holding.seam_terms)
    # A cycle per window on top of the binding method (reference/storages.md "Windows"): windows of W hours from
    # the timeline's first step or, on a date-time timeline, from midnight (W a multiple of 24) / Monday 00:00 (of 168); a
    # gap in the timeline or a representative block's start ends a window; a window follows each forecast's path.
    # A row sits at the window's last step and only when the window ends inside the solve (a roll writes the windows
    # that end in its horizon; a later roll ends a window it continues at the handed-over start; a roll that realises
    # a part of a window without seeing its end is an error, _windows.check_rolls_see_windows).  The state is
    # compared as it is (self-discharge is paid inside the window).  No row for a window of one time step.
    if nodes is not None:
        names = storage_of(d)
        fw = _windows.fixed_windows(d, nodes, ["n"], what=WHAT, entity="storage", names=names)
        _windows.check_rolls_see_windows(
            d, _windows.unseen_windows(d, nodes, ["n"], fw, what=WHAT, entity="storage", names=names), "n",
            what=WHAT, entity="storage", names=names, solve=b.solve_name)
        rows = None
        if fw is not None:
            _check_coarse(d, fw.steps, "n", None)
            rows = _window_rows(d, fw, "n", NODE, None, b.solve_name)
        if rows is not None and rows.height > 0:
            over = _typed(b, rows.select("n", "d", "t").unique().sort("n", "d", "t"))
            terms, const = _start_terms(b, rows, ["n", "d", "t"], None)
            b.m.add_cstr(
                "storage_balance_window",
                over      = over,
                sense     = "==",
                lhs_terms = {"state_end": Where(b.v_state, over) * su, **terms},
                rhs_terms = ({"start_carried": Param(("n", "d", "t"), _typed(b, const))} if const.height > 0
                             else {}),
            )

    # ─── EQ. ─── storage_balance_window_group ────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{n ∈ g} v_state[n,d,t_l]·state_unitsize[n] − Σ_{n ∈ g} S⁻[n,f]·state_unitsize[n] = 0
    #   ∀ group g with storage_balance_window W[g,d] and storages n (group__storage), window w of length W ending at
    #     (d, t_l) inside the solve, w more than one time step; f and S⁻ as storage_balance_window; Σ S⁻ = the
    #     carried window start of the group when w began in an earlier solve
    # The summed state of the group's storages returns per window: a member may end lower and another higher (a
    # cascade carries energy between them).  A member may also have its own storage_balance_window.
    if groups is not None:
        lengths, members = groups
        g_dtype = d.pg_storage_balance_window.frame.schema["g"]
        fw = _windows.fixed_windows(d, lengths, ["g"], what=WHAT, entity="group")
        _windows.check_rolls_see_windows(
            d, _windows.unseen_windows(d, lengths, ["g"], fw, what=WHAT, entity="group"), "g", what=WHAT,
            entity="group", solve=b.solve_name)
        rows = None
        if fw is not None:
            _check_coarse(d, fw.steps, "g", members)
            rows = _window_rows(d, fw, "g", GROUP, members, b.solve_name)
        if rows is not None and rows.height > 0:
            over = _typed(b, rows.select("g", "d", "t").unique().sort("g", "d", "t"), g_dtype=g_dtype)
            ends = _typed(b, rows.select("g", "d", "t").unique().join(members, on="g", how="inner"), g_dtype=g_dtype)
            terms, const = _start_terms(b, rows, ["g", "d", "t"], g_dtype)
            b.m.add_cstr(
                "storage_balance_window_group",
                over      = over,
                sense     = "==",
                lhs_terms = {"state_end": Sum(Where(b.v_state * su, ends), over=("n",)), **terms},
                rhs_terms = ({"start_carried": Param(("g", "d", "t"), _typed(b, const, g_dtype=g_dtype))}
                             if const.height > 0 else {}),
            )
