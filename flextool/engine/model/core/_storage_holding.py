"""Max holding time: ``storage_max_advance_time`` and ``storage_max_delay_time`` of a storage and of a storage group
(the summed states of the group's storages: one shifted pool).

A load-shifting storage (demand response, a pre-heated building) holds energy above or below a baseline b, and each
shifted unit must be paid back within N hours (user docs: reference/storages.md "Max holding time").  With q_in(j) /
q_out(j) what enters / leaves the storage state in step j (MWh, on the state side: after the charge loss, before the
discharge loss; the inflow counted by its sign), the rows of each step t are

    s_t − b ≤ Σ_{j ∈ W_a(t)} a_{t,j}·q_in(j)  + H_in(t)       (advance, N_a)
    b − s_t ≤ Σ_{j ∈ W_d(t)} a_{t,j}·q_out(j) + H_out(t)      (delay, N_d)

W(t): the steps of the storage's state chain whose hours lie in (end(t) − N, end(t)] (:func:`_windows.walk_back`
on :func:`holding_path`), a step partly inside with the share α of its hours inside; a_{t,j} = α × the part of q(j)
still in the state at the end of t under the self-discharge (``_self_discharge``: q(j)/(1 + α_j) at the end of j,
× e^{−h_k} per later step k); H: the realised q of earlier solves inside the window (``FlexData.holding_history``,
:mod:`_storage_holding_handoff`).  With charge and discharge never in the same step the rows hold iff every shifted
unit is paid back within N (FIFO; the DIETER allocation formulation projected).  The storage starts at b (it joins
``storage_fix_start`` with its reference share, ``preprocess.flex_data._load``) and ends at b wherever its state chain
ends or jumps (:func:`baseline_steps`): the end of a cycle of its storage_binding_method, a gap, a period's end.
"""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from flextool.engine.input._axis_enums import keys_utf8
from polar_high import Param, Sum, Where

from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model import _balance_terms, _self_discharge, _windows
from flextool.engine.model._common import _has_rows
from flextool.engine.preprocess._step_relations import in_solve_order
from flextool.engine.model.core._context import _Build
from flextool.engine.model.core._node_balance import _keep_prev_values, start_energy_terms
from flextool.engine.model.core._storage_windows import _typed, group_sum, storage_of

ADVANCE, DELAY = "storage_max_advance_time", "storage_max_delay_time"
KINDS: tuple[str, ...] = (ADVANCE, DELAY)
#: The FlexData fields of each parameter: the storage nodes' (n, d) and the groups' (g, d).
FIELDS: dict[str, tuple[str, str]] = {ADVANCE: ("p_storage_max_advance_time", "pg_storage_max_advance_time"),
                                      DELAY: ("p_storage_max_delay_time", "pg_storage_max_delay_time")}
#: The dims of a window member's step (the anchor step keeps d, t).
STEP: tuple[str, str] = ("d_back", "t_back")
#: The flow terms of ``_balance_terms.balance_flow_terms`` that bring energy into the node; the others take it out.
INBOUND = frozenset({"sink_flow", "back_at_source"})
EPS = _windows.EPS


@dataclass(frozen=True)
class Holding:
    """The max holding times of a solve (Utf8 keys).  ``nodes`` (n, d, kind, value) / ``groups`` (g, d, kind, value):
    the hours per storage node / group, period and parameter (``kind``); ``members`` (g, n): the storages of the
    groups; ``held``: every storage node a holding time acts on (its own or a group's), sorted."""
    nodes: pl.DataFrame
    groups: pl.DataFrame
    members: pl.DataFrame
    held: list[str]


def _empty(key: str) -> pl.DataFrame:
    return pl.DataFrame(schema={key: pl.Utf8, "d": pl.Utf8, "kind": pl.Utf8, "value": pl.Float64})


def holding(d) -> "Holding | None":
    """The max holding times of the storage nodes and groups of the solve; None without one."""
    state = getattr(d, "nodeState", None)
    if not _has_rows(state) or getattr(d, "dt", None) is None:
        return None
    periods = keys_utf8(d.dt.select("d").unique())
    in_solve = keys_utf8(state.select("n"))

    def lengths(key: str, which: int) -> pl.DataFrame:
        parts = []
        for kind in KINDS:
            param = getattr(d, FIELDS[kind][which], None)
            if param is not None and param.frame.height > 0:
                parts.append(keys_utf8(param.frame.select(key, "d", "value"), (key, "d"))
                             .join(periods, on="d", how="semi")
                             .select(key, "d", kind=pl.lit(kind), value=pl.col("value").cast(pl.Float64)))
        return pl.concat(parts, how="vertical") if parts else _empty(key)

    nodes = lengths("n", 0).join(in_solve, on="n", how="semi")
    groups = lengths("g", 1)
    raw = getattr(d, "group_storage_member", None)
    members = (keys_utf8(raw, ("g", "n")).select("g", "n").join(in_solve, on="n", how="semi")
               .join(groups.select("g").unique(), on="g", how="semi") if _has_rows(raw) and groups.height > 0
               else pl.DataFrame(schema={"g": pl.Utf8, "n": pl.Utf8}))
    groups = groups.join(members.select("g").unique(), on="g", how="semi")
    held = sorted(set(nodes["n"].to_list()) | set(members["n"].to_list()))
    if not held:
        return None
    return Holding(nodes=nodes, groups=groups, members=members, held=held)


def holding_nodes(d) -> set[str]:
    """The storage nodes a max holding time acts on (their own or a group's): the start of these is their baseline
    (``preprocess.flex_data._load._reference_start_as_fix_start``)."""
    h = holding(d)
    return set() if h is None else set(h.held)


# ---------------------------------------------------------------------------
# The state chain the windows follow, and where it is at the baseline
# ---------------------------------------------------------------------------


def _links(d, held: list[str]) -> pl.DataFrame:
    """``(n, d, t, d_prev, t_prev)`` (Utf8): the step whose state each step of the held nodes starts from."""
    links = _self_discharge.previous_steps(_self_discharge.state_links(
        d, has_rp=_has_rows(getattr(d, "nodeState_rp", None)), has_nsb=_has_rows(getattr(d, "nodeStateBlock", None))))
    return links.filter(pl.col("n").is_in(held))


def holding_path(links: pl.DataFrame, path: pl.DataFrame) -> pl.DataFrame:
    """``(n, d, t, d_prev, t_prev)``: the state links (:func:`_links`) that are also adjacent in time
    (``_windows.time_path``): a window follows a storage's state where it runs on in time, never across a wrap of a
    cyclic binding method, a jump over a gap or a period's start."""
    return links.join(path, on=["d", "t", "d_prev", "t_prev"], how="inner")


def baseline_steps(clk: pl.DataFrame, path: pl.DataFrame, links: pl.DataFrame, hpath: pl.DataFrame,
                   cells: pl.DataFrame) -> pl.DataFrame:
    """``(n, d, t)``: the steps of ``cells`` (n, d, t) where the state of a holding-time storage ends at its
    baseline: the steps no step continues on its holding path (``hpath``) that another step continues in time
    (``path``: the next step begins a new cycle), that a step's state starts from (``links``: the wrap of a cyclic
    method, the jump over a gap or into the next period) or that end their gap-free piece of the timeline.  A step
    at the end of the solve's horizon inside a piece that a later sub-solve continues (a roll) is not one."""
    def prev(frame: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
        return frame.select(*cols, pl.col("d_prev").alias("d"), pl.col("t_prev").alias("t")).unique()

    open_ = cells.join(prev(hpath, ["n"]), on=["n", "d", "t"], how="anti")
    ends = clk.filter(pl.col("piece_end").is_not_null()
                      & ((pl.col("end") - pl.col("piece_end")).abs() < EPS)).select("d", "t")
    out = pl.concat([open_.join(prev(path, []), on=["d", "t"], how="semi"),
                     open_.join(prev(links, ["n"]), on=["n", "d", "t"], how="semi"),
                     open_.join(ends, on=["d", "t"], how="semi")], how="vertical")
    return out.unique().sort("n", "d", "t")


def decay(d, cells: pl.DataFrame) -> pl.DataFrame:
    """``(n, d, t, lnk, mu)`` (Utf8 keys) of ``cells``: the self-discharge of each step as the balance applies it
    (``_self_discharge``): ``mu`` = 1/(1 + α), the part of the step's net flow in the state at its end, and ``lnk``
    = ln((1 − β)/(1 + α)) = −h, the log of the part of the state that the step keeps.  0 and 1 without a loss."""
    coef = _self_discharge.loss_coefficients(d, cells.select("n", "d", "t"))
    base = cells.select("n", "d", "t")
    if coef is None:
        return base.with_columns(lnk=pl.lit(0.0), mu=pl.lit(1.0))
    f = keys_utf8(coef.frame, ("n", "d", "t"))
    return (base.join(f, on=["n", "d", "t"], how="left")
            .with_columns(pl.col("alpha").fill_null(0.0), pl.col("beta").fill_null(0.0))
            .select("n", "d", "t", lnk=((1.0 - pl.col("beta")) / (1.0 + pl.col("alpha"))).log(),
                    mu=1.0 / (1.0 + pl.col("alpha"))))


def window_coefficients(walk: "_windows.Walk", keys: list[str], members: "pl.DataFrame | None",
                        clk: pl.DataFrame, dec: pl.DataFrame) -> "tuple[pl.DataFrame, pl.DataFrame]":
    """``(coef, total)`` of a :func:`_windows.walk_back` from each anchor step (d, t) of each entity (``keys``; a
    group key ``g`` gets its storages ``n`` from ``members`` (g, n)).  ``coef``: ``(*keys, n, d, t, d_back, t_back,
    share, w, a)``, each window member (d_back, t_back) of each storage with w = mu × the decay from the end of the
    member to the end of the anchor (the part of the member's net flow still in the state there) and a = share × w; ``total``: ``(*keys, n, d, t, lnk)``, the log of the decay over every member
    (the decay of what was in the state before the first member)."""
    m = walk.members.rename({"d": STEP[0], "t": STEP[1]}).rename({"d_end": "d", "t_end": "t"})
    if "n" not in keys:
        m = m.join(members, on="g", how="inner")
    group = [*keys, *([] if "n" in keys else ["n"]), "d", "t"]
    m = (m.join(clk.select(pl.col("d").alias(STEP[0]), pl.col("t").alias(STEP[1]), "hour"), on=list(STEP),
                how="inner")
         .join(dec.rename({"d": STEP[0], "t": STEP[1]}), on=["n", *STEP], how="left")
         .with_columns(pl.col("lnk").fill_null(0.0), pl.col("mu").fill_null(1.0))
         .sort(*group, "hour", descending=[False] * len(group) + [True])
         .with_columns(after=pl.col("lnk").cum_sum().over(group) - pl.col("lnk")))
    coef = m.select(*group, *STEP, "share", w=pl.col("mu") * pl.col("after").exp()).with_columns(
        a=pl.col("share") * pl.col("w"))
    total = m.group_by(group).agg(pl.col("lnk").sum())
    return coef, total


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _names(d, nodes) -> str:
    of = storage_of(d)
    return ", ".join(repr(s) for s in sorted({of.get(str(n), str(n)) for n in nodes}))


def _fail(d, nodes, what: str) -> None:
    raise FlexToolConfigError(f"storage {_names(d, nodes)}: {what}")


def reference(d, h: Holding) -> pl.DataFrame:
    """``(n, d, value)`` (typed as ``p_storage_state_reference_value``): the baseline share of each held storage node
    and period of the solve.  Raises when a held storage has none in a period of the solve or one that changes within
    a period (a time-varying baseline would act as a hidden flow)."""
    rv = getattr(d, "p_storage_state_reference_value", None)
    periods = keys_utf8(d.dt.select("d").unique())
    need = pl.DataFrame({"n": h.held}).join(periods, how="cross")
    if rv is None:
        _fail(d, h.held, "storage_max_advance_time / storage_max_delay_time need storage_state_reference_value "
                         "(the baseline, a share of the energy capacity).")
    values = promote_param_to_dt(rv, d.dt).collect()
    values = values.filter(pl.col("n").cast(pl.Utf8).is_in(h.held))
    per = (values.group_by("n", "d").agg(pl.col("value").cast(pl.Float64).first(),
                                         pl.col("value").cast(pl.Float64).n_unique().alias("_k"))
           .sort("n", "d"))
    missing = in_solve_order(need.join(keys_utf8(per.select("n", "d")), on=["n", "d"], how="anti"), d.dt, by=("n",))
    if missing.height > 0:
        _fail(d, missing["n"].to_list(), "storage_max_advance_time / storage_max_delay_time need "
                                         "storage_state_reference_value (the baseline, a share of the energy "
                                         f"capacity) in period '{missing['d'][0]}'.")
    varying = in_solve_order(per.filter(pl.col("_k") > 1), d.dt, by=("n",))
    if varying.height > 0:
        _fail(d, varying["n"].to_list(), "the storage_state_reference_value of a storage with storage_max_advance_time "
                                         "/ storage_max_delay_time must be constant or per period (a baseline that "
                                         f"changes within period '{varying['d'][0]}' would act as a hidden flow).")
    return per.select("n", "d", "value")


def _check(d, h: Holding, cells: pl.DataFrame, clk: pl.DataFrame) -> None:
    """The configuration errors of the max holding time (reference/storages.md "Max holding time")."""
    held = pl.DataFrame({"n": h.held})

    def hit(field: str) -> list[str]:
        frame = getattr(d, field, None)
        if not _has_rows(frame):
            return []
        return sorted(set(keys_utf8(frame.select("n")).join(held, on="n", how="semi")["n"].to_list()))

    for field, why in (
            ("nodeStateBlock", "with storage_binding_method bind_intraperiod_blocks (the state is constant within "
                               "each block)"),
            ("nodeState_rp", "with a *_blended_weights storage_binding_method (the blocks of representative periods "
                             "are weighted, not consecutive time)"),
            ("nodeCoarse", "on a node balanced per coarse step (the new_stepduration of its group)"),
            ("storage_fix_end", "with a storage_start_end_method that fixes the end (the storage ends at its "
                                "baseline)"),
            ("startup_to_balance", "as the start-up input node of a unit (a start-up is not a flow of the shift)")):
        bad = hit(field)
        if bad:
            _fail(d, bad, f"storage_max_advance_time / storage_max_delay_time cannot be used {why}.")
    steps = cells.join(clk.select("d", "t", "duration"), on=["d", "t"], how="inner")
    longest = steps.group_by("n", "d").agg(pl.col("duration").max())
    for frame, key in ((h.nodes, "n"), (h.groups, "g")):
        per = longest if key == "n" else h.members.join(longest, on="n", how="inner")
        short = frame.join(per, on=[key, "d"], how="inner").filter(pl.col("value") < pl.col("duration") - EPS)
        if short.height > 0:
            row = in_solve_order(short, d.dt, by=(key,)).row(0, named=True)
            who = f"storage {_names(d, [row['n']])}" if key == "n" else f"group '{row['g']}'"
            raise FlexToolConfigError(
                f"{who}: {row['kind']} {row['value']:g} h is shorter than its time step of {row['duration']:g} h in "
                f"period '{row['d']}'; a max holding time is at least one time step.")


def longest(d, h: Holding) -> pl.DataFrame:
    """``(n, d, value, who)``: per held storage node and period its longest max holding time [h] (its own or a
    group's) and the name of the entity that gives it (``storage 'S'`` / ``group 'g'``)."""
    of = storage_of(d)
    own = h.nodes.select("n", "d", "value", who=pl.format("storage '{}'", pl.col("n").replace(of)))
    groups = h.members.join(h.groups, on="g", how="inner").select("n", "d", "value",
                                                                  who=pl.format("group '{}'", pl.col("g")))
    return (pl.concat([own, groups], how="vertical").sort("value", descending=True, maintain_order=True)
            .group_by("n", "d", maintain_order=True).first().sort("n", "d"))


def _check_rolls(d, h: Holding, clk: pl.DataFrame, base: pl.DataFrame, solve: "str | None") -> None:
    """A roll of a rolling solve (not one that holds the last step of its solve instance) whose horizon ends less
    than a held storage's longest max holding time after its last realised step, with no baseline step of the storage
    in between: error naming the storage (or group), the holding time and the solve.  The roll checks the shifts of
    its realised steps only up to its horizon's end, so it could leave a later roll a shift it cannot pay back in
    time (the realised history enters the later roll as carried constants)."""
    if not getattr(d, "solve_is_rolling", False) or getattr(d, "roll_closes_solve", False):
        return
    done = _windows.realized_steps(d)
    if done is None:
        return
    last = (clk.join(done, on=["d", "t"], how="semi").group_by("base").agg(pl.col("end").max().alias("_er")))
    horizon = clk.group_by("base").agg(pl.col("end").max().alias("_eh"))
    need = (longest(d, h).join(last, left_on="d", right_on="base", how="inner")
            .join(horizon, left_on="d", right_on="base", how="inner")
            .filter(pl.col("_eh") < pl.col("_er") + pl.col("value") - EPS))
    if need.height == 0:
        return
    # A baseline step of the storage between the last realised step and its holding time after: the shifts end there.
    ends = base.join(clk.select("d", "t", "base", "end"), on=["d", "t"], how="inner").select("n", "base", "end")
    paid = (need.join(ends, left_on=["n", "d"], right_on=["n", "base"], how="inner")
            .filter((pl.col("end") >= pl.col("_er") - EPS) & (pl.col("end") < pl.col("_er") + pl.col("value")))
            .select("n", "d").unique())
    bad = need.join(paid, on=["n", "d"], how="anti")
    if bad.height == 0:
        return
    row = in_solve_order(bad, d.dt, by=("n",)).row(0, named=True)
    raise FlexToolConfigError(
        f"{row['who']}: roll '{solve or ''}' of a rolling solve realises its time steps up to {row['_er']:g} h (hours "
        f"after the timeline's first step, period '{row['d']}') but its horizon ends at {row['_eh']:g} h, less than "
        f"the max holding time of {row['value']:g} h later, so a later roll could not pay back in time what the "
        f"realised hours shifted.  Each roll must see a max holding time beyond its last realised step: make "
        f"rolling_solve_horizon at least rolling_solve_jump plus {row['value']:g} h.")


def _check_group_paths(d, h: Holding, hpath: pl.DataFrame, base: pl.DataFrame) -> None:
    """A holding-time group's storages need one state chain (the same holding path and baseline steps)."""
    size = h.members.group_by("g").agg(pl.len().alias("_m"))
    for frame, what in ((hpath, "state chain"), (base, "baseline steps")):
        cols = [c for c in frame.columns if c != "n"]
        per = (h.members.join(frame, on="n", how="inner").group_by("g", *cols).agg(pl.len().alias("_c"))
               .join(size, on="g", how="inner").filter(pl.col("_c") != pl.col("_m")))
        if per.height > 0:
            g = sorted(per["g"].to_list())[0]
            raise FlexToolConfigError(
                f"group '{g}': the storages of a group with storage_max_advance_time / storage_max_delay_time need the "
                f"same storage_binding_method and timeline (their {what} differ).")


def _warn_simultaneous(b: _Build, h: Holding) -> None:
    """W-0667: holding-time storages whose charge and discharge may flow in the same step (shifted energy may then
    stay longer than the holding time).  Not for the one process of an ``exclusive_mip`` connection (a built-in
    storage's ``exclusive_mip`` too), nor for the connection of one built-in storage with ``combined_limit``.  Also the holding-time groups
    whose storages exchange energy (a process from one of them to another): the transfer leaves one and enters the
    other, which renews the group's windows the same way."""
    d = b.d
    held = pl.DataFrame({"n": h.held})
    sides: dict[str, list[pl.DataFrame]] = {"in": [], "out": []}
    for field, side in (("flow_to_n", "in"), ("flow_from_nodeBalance_eff", "out"),
                        ("flow_from_nodeBalance_noEff", "out")):
        frame = getattr(d, field, None)
        if _has_rows(frame):
            sides[side].append(keys_utf8(frame.select("p", "n")))
    back = b.twoway1var_arcs if (b.v_flow_back is not None and _has_rows(b.twoway1var_arcs)) else None
    if back is not None:
        arcs = keys_utf8(back.select("p", "source", "sink"))
        for col in ("source", "sink"):
            both = arcs.select("p", pl.col(col).alias("n"))
            sides["in"].append(both)
            sides["out"].append(both)
    if not sides["in"] or not sides["out"]:
        return
    into, out = (pl.concat(sides[s], how="vertical").join(held, on="n", how="semi").unique() for s in ("in", "out"))
    both = sorted(set(into["n"].to_list()) & set(out["n"].to_list()))
    paired: dict[str, set[str]] = {}
    frame = getattr(d, "storage_combined_limit", None)
    if _has_rows(frame):
        for storage, p in keys_utf8(frame.select("storage", "p")).iter_rows():
            paired.setdefault(storage, set()).add(p)
    exact = set(keys_utf8(d.process_exact.select("p"))["p"].to_list()) if _has_rows(getattr(d, "process_exact", None)) \
        else set()
    procs = pl.concat([into, out], how="vertical").unique()
    warned = []
    for n in both:
        ps = set(procs.filter(pl.col("n") == n)["p"].to_list())
        if (len(ps) == 1 and ps <= exact) or any(ps <= pair for pair in paired.values()):
            continue
        warned.append(n)
    of = storage_of(d)
    names = sorted({of.get(n, n) for n in warned})
    if h.members.height > 0:
        transfer = (into.join(h.members, on="n", how="inner")
                    .join(out.join(h.members, on="n", how="inner").rename({"n": "_n"}), on=["p", "g"], how="inner")
                    .filter(pl.col("n") != pl.col("_n")))
        names += sorted(f"group {g}" for g in set(transfer["g"].to_list()))
    if names:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0667", names, solve=b.solve_name)


# ---------------------------------------------------------------------------
# The history of earlier solves (H)
# ---------------------------------------------------------------------------


HISTORY_SCHEMA = {"n": pl.Utf8, "period": pl.Utf8, "start": pl.Float64, "duration": pl.Float64, "q_in": pl.Float64,
                  "q_out": pl.Float64, "baseline": pl.Float64}


def carried_firsts(d, firsts: pl.DataFrame, keys: list[str], members: "pl.DataFrame | None",
                   clk: pl.DataFrame) -> pl.DataFrame:
    """The anchors of a walk (``firsts``: :class:`_windows.Walk` ``first``) whose window reaches before the solve's
    first step where that step continues a carried state (``_self_discharge.roll_first``): ``(*keys, [n,] d, t,
    period, first_hour)`` with the anchor step (d, t), its base period and the start of the solve's first step."""
    roll = _self_discharge.roll_first(d)
    cols = [*keys, *([] if "n" in keys else ["n"]), "d", "t", "period", "first_hour"]
    if roll is None:
        return pl.DataFrame(schema={c: (pl.Float64 if c == "first_hour" else pl.Utf8) for c in cols})
    open_ = firsts.filter(~pl.col("reached")).rename({"d_end": "d", "t_end": "t"})
    if "n" not in keys:
        open_ = open_.join(members, on="g", how="inner")
    return (open_.join(keys_utf8(roll.select("n", "d", "t")).rename({"d": "d_first", "t": "t_first"}),
                       on=["n", "d_first", "t_first"], how="semi")
            .join(clk.select(pl.col("d").alias("d_first"), pl.col("t").alias("t_first"),
                             pl.col("base").alias("period"), pl.col("hour").alias("first_hour")),
                  on=["d_first", "t_first"], how="inner")
            .select(cols))


def carried_history(d, starts: pl.DataFrame, ref: pl.DataFrame, solve: "str | None") -> pl.DataFrame:
    """``(n, period, start, duration, q_in, q_out, baseline)``: the carried realised history
    (``FlexData.holding_history``; ``baseline``: the baseline energy of its period, MWh) of
    the storages of ``starts`` (``n, period, first_hour``: a solve's first step that continues a carried state).  A
    carried storage without history (the earlier solve had no holding time for it) gets its carried deviation from
    the baseline (``ref``, × the existing capacity) as charged (above) or discharged (below) just before the solve: a
    row of no duration at ``first_hour`` (W-0668)."""
    hist = getattr(d, "holding_history", None)
    hist = hist.rename({"node": "n"}).select(list(HISTORY_SCHEMA)) if _has_rows(hist) \
        else pl.DataFrame(schema=HISTORY_SCHEMA)
    nodes = starts.select("n", "period", "first_hour").unique()
    # Only history before the solve's first step: a carried row there or later (an end the realized timeline could not place
    # in time) would count the solve's own hours twice.
    known = (hist.join(nodes.group_by("n", "period").agg(pl.col("first_hour").min().alias("_first")),
                       on=["n", "period"], how="inner")
             .filter(pl.col("start") + pl.col("duration") <= pl.col("_first") + EPS).drop("_first"))
    pseudo = nodes.join(hist.select("n").unique(), on="n", how="anti")
    if pseudo.height == 0:
        return known
    from flextool import run_warnings
    run_warnings.warn_grouped("W-0668", sorted({storage_of(d).get(n, n) for n in pseudo["n"].to_list()}),
                              solve=solve)
    return pl.concat([known, deviation_rows(d, pseudo, ref)], how="vertical")


def deviation_rows(d, pseudo: pl.DataFrame, ref: pl.DataFrame) -> pl.DataFrame:
    """``(n, period, start, duration, q_in, q_out, baseline)`` (:data:`HISTORY_SCHEMA`) of the storages ``pseudo``
    (``n, period, first_hour``) continued without history: the carried deviation from the baseline (``ref`` × the
    existing capacity) as charged (above) or discharged (below) just before the solve, a row of no duration at
    ``first_hour``."""
    carry = keys_utf8(d.p_roll_continue_state.frame.select("n", pl.col("value").alias("_s")))
    cap = keys_utf8(d.p_state_existing_capacity.frame.select("n", pl.col("d").alias("period"), pl.col("value").alias("_c")))
    base = keys_utf8(ref.select("n", pl.col("d").alias("period"), pl.col("value").alias("_r")))
    dev = (pseudo.join(carry, on="n", how="inner").join(base, on=["n", "period"], how="left")
           .join(cap, on=["n", "period"], how="left")
           .with_columns(_dev=pl.col("_s") - pl.col("_r").fill_null(0.0) * pl.col("_c").fill_null(0.0)))
    rows = dev.select("n", "period", start=pl.col("first_hour"), duration=pl.lit(0.0),
                      q_in=pl.col("_dev").clip(lower_bound=0.0), q_out=(-pl.col("_dev")).clip(lower_bound=0.0),
                      baseline=pl.col("_r").fill_null(0.0) * pl.col("_c").fill_null(0.0))
    return rows.select(list(HISTORY_SCHEMA))


def history_shares(rows: pl.DataFrame, from_hour: str = "from_hour") -> pl.DataFrame:
    """``rows`` (history rows with a ``from_hour`` column) that end after ``from_hour``, with ``share``: the part of
    each step's hours after ``from_hour`` (1 for a row of no duration)."""
    return (rows.with_columns(_end=pl.col("start") + pl.col("duration"))
            .filter(pl.col("_end") > pl.col(from_hour) + EPS)
            .with_columns(share=pl.when(pl.col("duration") > EPS)
                          .then(((pl.col("_end") - pl.max_horizontal("start", from_hour)) / pl.col("duration"))
                                .clip(0.0, 1.0)).otherwise(1.0))
            .drop("_end"))


def _history(d, firsts: pl.DataFrame, anchors: pl.DataFrame, total: pl.DataFrame, keys: list[str],
             members: "pl.DataFrame | None", clk: pl.DataFrame, ref: pl.DataFrame, solve: "str | None"
             ) -> pl.DataFrame:
    """``(*keys, kind, d, t, side, value)``: H_in (``side`` in) / H_out (out) in MWh of each anchor whose window
    reaches before the solve's first step where that step continues a carried state: the part of the carried
    history (:func:`carried_history`) inside the window, decayed through the solve's steps."""
    group = [*keys, *([] if "n" in keys else ["n"])]
    starts = carried_firsts(d, firsts, [*keys, "kind"], members, clk)
    if starts.height == 0:
        return pl.DataFrame(schema={**{k: pl.Utf8 for k in keys}, "kind": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8,
                                    "side": pl.Utf8, "value": pl.Float64})
    open_ = (starts.join(anchors.select(*keys, "kind", "d", "t", "from_hour"), on=[*keys, "kind", "d", "t"],
                         how="inner")
             .join(total, on=[*group, "kind", "d", "t"], how="inner"))
    rows = history_shares(open_.join(carried_history(d, starts, ref, solve), on=["n", "period"], how="inner"))
    return pl.concat([rows.select(*keys, "kind", "d", "t", side=pl.lit(side),
                                  value=pl.col("share") * pl.col(q) * pl.col("lnk").exp())
                      for side, q in (("in", "q_in"), ("out", "q_out"))],
                     how="vertical").group_by(*keys, "kind", "d", "t", "side").agg(pl.col("value").sum())


# ---------------------------------------------------------------------------
# The seam: the baseline of the next period
# ---------------------------------------------------------------------------


def seam_steps(d, h: "Holding | None" = None) -> pl.DataFrame:
    """``(n, d, t, kind, d_prev, t_prev, b_prev)`` (Utf8 keys): the first steps of a period where a holding-time
    storage's state continues from another period (bind_forward_only, bind_within_solve; the wrap of
    bind_within_solve): ``kind`` link: from the step (d_prev, t_prev) of the solve; ``kind`` carry: from the state an
    earlier solve realised at the end of another period (its baseline energy ``b_prev``, MWh, from
    ``FlexData.holding_history``).  The state there moves with the baseline: ``seam_terms``."""
    schema = {"n": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8, "kind": pl.Utf8, "d_prev": pl.Utf8, "t_prev": pl.Utf8,
              "b_prev": pl.Float64}
    h = holding(d) if h is None else h
    if h is None or not _has_rows(getattr(d, "step_clock", None)):
        return pl.DataFrame(schema=schema)
    base = _windows.clock(d).select("d", "t", "base")
    link = (_links(d, h.held).join(base, on=["d", "t"], how="inner")
            .join(base.rename({"d": "d_prev", "t": "t_prev", "base": "_pbase"}), on=["d_prev", "t_prev"], how="inner")
            .filter(pl.col("base") != pl.col("_pbase"))
            .select("n", "d", "t", kind=pl.lit("link"), d_prev="d_prev", t_prev="t_prev",
                    b_prev=pl.lit(None, pl.Float64)))
    parts = [link]
    roll, hist = _self_discharge.roll_first(d), getattr(d, "holding_history", None)
    if roll is not None and _has_rows(hist):
        carried = (keys_utf8(hist.select(pl.col("node").alias("n"), "period", "baseline"), ("n", "period"))
                   .group_by("n").agg(pl.col("period").unique(), pl.col("baseline").drop_nulls().first()))
        first = (keys_utf8(roll.select("n", "d", "t")).filter(pl.col("n").is_in(h.held))
                 .join(base, on=["d", "t"], how="inner").join(carried, on="n", how="inner")
                 .filter(~pl.col("base").is_in(pl.col("period")) & pl.col("baseline").is_not_null()))
        parts.append(first.select("n", "d", "t", kind=pl.lit("carry"), d_prev=pl.lit(None, pl.Utf8),
                                  t_prev=pl.lit(None, pl.Utf8), b_prev="baseline"))
    return pl.concat([p.select(list(schema)) for p in parts], how="vertical").sort("n", "d", "t")


def seam_terms(b: _Build) -> dict:
    """The terms of nodeBalance_eq at the seams (:func:`seam_steps`): the previous state of the period's first step
    moves by the change of the baseline, B[n,d] − B_prev (MWh, × (1 − β) as a previous state).  {} without a seam."""
    d = b.d
    if not b.has_storage:
        return {}
    h = holding(d)
    if h is None:
        return {}
    seams = seam_steps(d, h)
    if seams.height == 0:
        return {}
    ref = Param(("n", "d"), reference(d, h))
    terms: dict = dict(start_energy_terms(b, _typed(b, seams.select("n", "d", "t").unique().sort("n", "d", "t")),
                                          weighted=True, share=ref, prefix="holding_seam"))
    link = seams.filter(pl.col("kind") == "link")
    if link.height > 0:
        cells = _typed(b, link.select("n", "d", "t", pl.col("d_prev").alias("d_previous")), {"d_previous": "d"})
        for name, term in start_energy_terms(b, cells, weighted=True, share=ref, prefix="holding_seam_prev",
                                             period="d_previous").items():
            terms[name] = -term
    carry = seams.filter(pl.col("kind") == "carry")
    if carry.height > 0:
        frame = _typed(b, carry.select("n", "d", "t", value=-pl.col("b_prev")))
        terms["holding_seam_carried"] = Param(("n", "d", "t"), _keep_prev_values(b, frame))
    return terms


def seam_energy(d, chosen) -> "pl.DataFrame | None":
    """``(n, d, t, value)``: B[n,d] − B_prev (MWh) at each seam of a solved solve (``chosen``:
    ``_self_discharge.fix_start_energy``), what nodeBalance_eq adds to the previous state there; None without a
    seam."""
    h = holding(d)
    seams = seam_steps(d, h) if h is not None else None
    if seams is None or seams.height == 0:
        return None
    ref = keys_utf8(reference(d, h).select("n", "d", pl.col("value").cast(pl.Float64)), ("n", "d"))
    now = _self_discharge.capacity_energy(d, seams.select("n", "d", "t"), ref, chosen, per_period=True)
    link = seams.filter(pl.col("kind") == "link")
    prev = _self_discharge.capacity_energy(d, link.select("n", "d", "t", "d_prev"), ref, chosen, per_period=True,
                                           period="d_prev")
    prev = pl.concat([prev, seams.filter(pl.col("kind") == "carry").select("n", "d", "t", value="b_prev")],
                     how="vertical")
    return (now.join(prev.rename({"value": "_p"}), on=["n", "d", "t"], how="inner")
            .select("n", "d", "t", value=pl.col("value") - pl.col("_p")))


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------


def _inflow(d, coef: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """``(*keys, kind, d, t, side, value)``: Σ a × the positive (side in) / negative (side out, as |inflow|) inflow of
    the window members, MWh."""
    inflow = getattr(d, "p_inflow", None)
    if inflow is None or inflow.frame.height == 0:
        return pl.DataFrame(schema={**{k: pl.Utf8 for k in keys}, "kind": pl.Utf8, "d": pl.Utf8, "t": pl.Utf8,
                                    "side": pl.Utf8, "value": pl.Float64})
    q = keys_utf8(inflow.frame.select("n", "d", "t", "value"), ("n", "d", "t")).rename({"d": STEP[0], "t": STEP[1]})
    m = coef.join(q.with_columns(pl.col("value").cast(pl.Float64)), on=["n", *STEP], how="inner")
    return pl.concat([m.select(*keys, "kind", "d", "t", side=pl.lit("in"),
                               value=pl.col("a") * pl.col("value").clip(lower_bound=0.0)),
                      m.select(*keys, "kind", "d", "t", side=pl.lit("out"),
                               value=pl.col("a") * (-pl.col("value")).clip(lower_bound=0.0))], how="vertical")


def _rows(b: _Build, h: Holding, key: str, cells: pl.DataFrame, hpath: pl.DataFrame, clk: pl.DataFrame,
          dec: pl.DataFrame, ref: Param, flow_terms: dict, ref_frame: pl.DataFrame, g_dtype) -> None:
    """The advance and delay rows of the storage nodes (``key`` n) or of the groups (``key`` g)."""
    d = b.d
    lengths = h.nodes if key == "n" else h.groups
    if lengths.height == 0:
        return
    members = None if key == "n" else h.members
    ent_cells = cells if key == "n" else members.join(cells, on="n", how="inner").select("g", "d", "t").unique()
    path = hpath if key == "n" else members.join(hpath, on="n", how="inner").drop("n").unique()
    anchors = (ent_cells.join(lengths, on=[key, "d"], how="inner")
               .join(clk.select("d", "t", "end"), on=["d", "t"], how="inner")
               .select(key, "kind", "d", "t", from_hour=pl.col("end") - pl.col("value")))
    walk = _windows.walk_back(clk, path, anchors, [key, "kind"])
    coef, total = window_coefficients(walk, [key, "kind"], members, clk, dec)
    consts = pl.concat([_inflow(d, coef, [key]),
                        _history(d, walk.first, anchors, total, [key], members, clk, ref_frame, b.solve_name)],
                       how="vertical").group_by(key, "kind", "d", "t", "side").agg(pl.col("value").sum())
    su = d.p_state_unitsize
    suffix = "" if key == "n" else "_group"
    for kind, side, sign in ((ADVANCE, "in", 1.0), (DELAY, "out", -1.0)):
        over = anchors.filter(pl.col("kind") == kind).select(key, "d", "t").unique().sort(key, "d", "t")
        if over.height == 0:
            continue
        member_cells = over if key == "n" else members.join(over, on="g", how="inner")
        typed_over = _typed(b, over, g_dtype=g_dtype)
        if key == "n":
            state = Where(b.v_state, typed_over) * su
        else:
            state = Sum(Where(b.v_state * su, _typed(b, member_cells.select("g", "n", "d", "t"), g_dtype=g_dtype)),
                        over=("n",))
        lhs: dict = {"state": state if sign > 0 else -state}
        gmap = _typed(b, member_cells.select("g", "n", "d", "t"), g_dtype=g_dtype) if key == "g" else None
        for name, term in start_energy_terms(b, _typed(b, member_cells.select("n", "d", "t").unique()),
                                             weighted=False, share=ref, prefix="baseline").items():
            if gmap is not None:
                term = group_sum(b, term, gmap, g_dtype)
            lhs[name] = -term if sign > 0 else term
        k = coef.filter(pl.col("kind") == kind).drop("kind")
        cols = [key, *([] if key == "n" else ["n"]), "d", "t", *STEP]
        mapping = _typed(b, k.select(cols), {STEP[0]: "d", STEP[1]: "t"}, g_dtype)
        weight = Param(tuple(cols), _typed(b, k.select(*cols, value=pl.col("a")), {STEP[0]: "d", STEP[1]: "t"},
                                           g_dtype))
        over_step = tuple(([] if key == "n" else ["n"]) + list(STEP))
        for name, term in flow_terms.items():
            if (name in INBOUND) != (kind == ADVANCE):
                continue
            q = term if name in INBOUND else -term
            lhs[f"window_{name}"] = -Sum(Where(q, mapping) * weight, over=over_step)
        rhs = (consts.filter((pl.col("kind") == kind) & (pl.col("side") == side)).select(key, "d", "t", "value")
               .join(over, on=[key, "d", "t"], how="semi").sort(key, "d", "t"))
        # ─── EQ. ─── storage_holding_advance ─────────────────────────────────────
        # ─────────────────────────────────────────────────────────────────────────
        # v_state[n,d,t]·state_unitsize[n] − B[n,d]
        #   − Σ_{(d′,t′) ∈ W_a(n,d,t)} a[n,d,t,d′,t′]·q_in[n,d′,t′]
        #   ≤ Σ_{(d′,t′) ∈ W_a(n,d,t)} a[n,d,t,d′,t′]·max(inflow[n,d′,t′], 0) + H_in[n,d,t]
        #   ∀ n with storage_max_advance_time N_a[n,d], (n,d,t) ∈ nodeState_dt
        #   B[n,d] = storage_state_reference_value[n,d]·(existing[n,d] + invested[n,d]·su[n] − retired[n,d]·su[n])
        #   q_in[n,d′,t′] = (Σ_{(p,s,n) ∈ flow_to_n} v_flow[p,s,n,d′,t′]·unitsize[p]
        #                    + Σ_{(p,n,k) ∈ twoway1var_arcs} v_flow_back[p,n,k,d′,t′]·unitsize[p]·σ[p,d′,t′])·Δt[d′,t′]
        #   W_a(n,d,t) = the steps (d′,t′) on the storage's state chain (where it runs on in time: no wrap, gap or
        #     period start between) with hours in (end[d,t] − N_a[n,d], end[d,t]]; α = the share of the step's hours inside
        #   a = α·μ[n,d′,t′]·Π_{steps k after (d′,t′) up to (d,t)} e^{−h[n,k]};  μ = 1/(1 + α_sd), h = Δt·ln(1 + loss)
        #     (_self_discharge; a = α without a loss)
        #   H_in[n,d,t] = Σ over the realised steps of earlier solves inside the window of their share × the q_in that
        #     came in there, decayed to (d,t) (holding_history; 0 when the window lies in the solve)
        # The surplus over the baseline is at most what entered the state in the last N_a hours: each unit stored above
        # the baseline leaves within N_a hours (FIFO; reference/storages.md "Max holding time").  q_in is on the state
        # side (after the charge loss); the inflow counts by its sign.
        # ─── EQ. ─── storage_holding_delay ───────────────────────────────────────
        # ─────────────────────────────────────────────────────────────────────────
        # B[n,d] − v_state[n,d,t]·state_unitsize[n]
        #   − Σ_{(d′,t′) ∈ W_d(n,d,t)} a[n,d,t,d′,t′]·q_out[n,d′,t′]
        #   ≤ Σ_{(d′,t′) ∈ W_d(n,d,t)} a[n,d,t,d′,t′]·max(−inflow[n,d′,t′], 0) + H_out[n,d,t]
        #   ∀ n with storage_max_delay_time N_d[n,d], (n,d,t) ∈ nodeState_dt
        #   q_out[n,d′,t′] = (Σ_{(p,n,k) ∈ flow_from_nodeBalance_eff} (v_flow[p,n,k,d′,t′]·unitsize[p]·slope[p,d′,t′]
        #                       + v_online[p,d′,t′]·section[p,d′,t′]·unitsize[p])
        #                    + Σ_{(p,n,k) ∈ flow_from_nodeBalance_noEff} v_flow[p,n,k,d′,t′]·unitsize[p]
        #                    + Σ_{(p,s,n) ∈ twoway1var_arcs} v_flow_back[p,s,n,d′,t′]·unitsize[p])·Δt[d′,t′]
        #   W_d, a, B as storage_holding_advance with N_d; H_out the realised q_out of earlier solves
        # The deficit under the baseline is at most what left the state in the last N_d hours: each unit taken out below
        # the baseline is put back within N_d hours.  q_out is on the state side (before the discharge loss).
        # ─── EQ. ─── storage_holding_advance_group ───────────────────────────────
        # ─────────────────────────────────────────────────────────────────────────
        # Σ_{n ∈ g} (v_state[n,d,t]·state_unitsize[n] − B[n,d] − Σ_{W_a(g,d,t)} a[n,d,t,d′,t′]·q_in[n,d′,t′])
        #   ≤ Σ_{n ∈ g} (Σ_{W_a(g,d,t)} a[n,d,t,d′,t′]·max(inflow[n,d′,t′], 0) + H_in[n,d,t])
        #   ∀ group g with storage_max_advance_time N_a[g,d] and storages n (group__storage), (d,t) of their states
        # ─── EQ. ─── storage_holding_delay_group ─────────────────────────────────
        # ─────────────────────────────────────────────────────────────────────────
        # Σ_{n ∈ g} (B[n,d] − v_state[n,d,t]·state_unitsize[n] − Σ_{W_d(g,d,t)} a[n,d,t,d′,t′]·q_out[n,d′,t′])
        #   ≤ Σ_{n ∈ g} (Σ_{W_d(g,d,t)} a[n,d,t,d′,t′]·max(−inflow[n,d′,t′], 0) + H_out[n,d,t])
        #   ∀ group g with storage_max_delay_time N_d[g,d] and storages n, (d,t) of their states
        # The group's storages are one shifted pool: their summed deviation from their summed baselines is limited by
        # what entered / left any of them in the window (a and B per storage; the storages share one state chain).
        b.m.add_cstr(
            f"storage_holding_{'advance' if kind == ADVANCE else 'delay'}{suffix}",
            over      = typed_over,
            sense     = "<=",
            lhs_terms = lhs,
            rhs_terms = {"inflow_history": Param((key, "d", "t"), _typed(b, rhs, g_dtype=g_dtype))}
                        if rhs.height > 0 else {},
        )


def _baseline_rows(b: _Build, h: Holding, key: str, base: pl.DataFrame, ref: Param, g_dtype) -> None:
    """The state (summed over a group's storages) at the baseline at the baseline steps."""
    entities = (h.nodes if key == "n" else h.groups).select(key).unique()
    if key == "n":
        cells = base.join(entities, on="n", how="semi")
        over = cells
    else:
        cells = h.members.join(entities, on="g", how="semi").join(base, on="n", how="inner")
        over = cells.select("g", "d", "t").unique()
    if over.height == 0:
        return
    over = over.sort(key, "d", "t")
    typed_over = _typed(b, over, g_dtype=g_dtype)
    su = b.d.p_state_unitsize
    gmap = _typed(b, cells.select("g", "n", "d", "t"), g_dtype=g_dtype) if key == "g" else None
    lhs: dict = {"state": Where(b.v_state, typed_over) * su if gmap is None
                 else Sum(Where(b.v_state * su, gmap), over=("n",))}
    for name, term in start_energy_terms(b, _typed(b, cells.select("n", "d", "t").unique()), weighted=False,
                                         share=ref, prefix="baseline").items():
        lhs[name] = -(term if gmap is None else group_sum(b, term, gmap, g_dtype))
    # ─── EQ. ─── storage_holding_baseline ────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # v_state[n,d,t]·state_unitsize[n] − B[n,d] = 0
    #   ∀ n with storage_max_advance_time or storage_max_delay_time, (n,d,t) where its state chain ends or jumps:
    #     a step no step continues on its holding path while the next step in time begins a new cycle, a step that a
    #     wrap of a cyclic binding method or a jump (over a gap, into the next period) starts from, the last step of
    #     a gap-free piece of the timeline (not a roll's horizon end that a later roll continues)
    # ─── EQ. ─── storage_holding_baseline_group ──────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────
    # Σ_{n ∈ g} (v_state[n,d,t]·state_unitsize[n] − B[n,d]) = 0
    #   ∀ group g with a max holding time, (d,t) the baseline steps of its storages
    # The storage starts at its baseline (it joins storage_fix_start with storage_state_reference_value) and ends at
    # it wherever its windows end, so no window needs to wrap around a cycle: a shift cannot cross a cycle boundary.
    b.m.add_cstr(f"storage_holding_baseline{'' if key == 'n' else '_group'}", over=typed_over, sense="==",
                 lhs_terms=lhs)


def _eq_storage_holding(b: _Build) -> None:
    """The max holding time rows of the storages and groups (:func:`_rows`, :func:`_baseline_rows`)."""
    d = b.d
    if not b.has_storage:
        return
    h = holding(d)
    if h is None:
        return
    clk = _windows.clock(d)
    cells = keys_utf8(b.nodeState_dt.select("n", "d", "t")).filter(pl.col("n").is_in(h.held))
    _check(d, h, cells, clk)
    ref_frame = reference(d, h)
    ref = Param(("n", "d"), ref_frame)
    path = _windows.time_path(d, clk)
    links = _links(d, h.held)
    hpath = holding_path(links, path)
    base = baseline_steps(clk, path, links, hpath, cells)
    _check_rolls(d, h, clk, base, b.solve_name)
    if h.members.height > 0:
        _check_group_paths(d, h, hpath, base)
    _warn_simultaneous(b, h)
    dec = decay(d, cells)
    flow_terms = _balance_terms.balance_flow_terms(b, nodes=pl.DataFrame({"n": h.held}), step_as=STEP)
    g_param = next((getattr(d, FIELDS[k][1]) for k in KINDS if getattr(d, FIELDS[k][1], None) is not None), None)
    g_dtype = g_param.frame.schema["g"] if g_param is not None else None

    for key in ("n", "g"):
        _rows(b, h, key, cells, hpath, clk, dec, ref, flow_terms, ref_frame, g_dtype)

    for key in ("n", "g"):
        _baseline_rows(b, h, key, base, ref, g_dtype)
