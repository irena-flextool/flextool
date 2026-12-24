"""The realized end of a solved sub-solve (``solve._realized_timeline.RealizedEnd``): the states the sub-solves after
it continue from — the storage level, the units online, the ramp-limited flows and their step at the last realized
step, the start-ups / shut-downs a minimum up / down time still covers, the window and holding series and the delayed
units' realized input flows.

The cascade builds it after each sub-solve and writes it to the run's realized timeline
(``RealizedTimeline.write_end``); a later sub-solve reads the latest end realized before it at its nesting level or
deeper (``RealizedTimeline.state_at``) through the ``handoff/*`` keys.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import _read_singles
from flextool.engine.preprocess.flex_data._handoff_inputs import (
    _committed_fan_online_cells,
    _last_realized_step,
    _read_unitsize_long,
    _roll_end_flow,
    _step_duration_at,
    _step_duration_frame,
    round_whole_unit_events,
    snap_carried_online,
)
from flextool.engine.preprocess.flex_data._readers import _provider_has, _provider_read


def realized_end(sol, work_folder: Path, solve_name: str, *, flex_data=None, provider=None,
                 realized_dispatch_parents: "set[str] | None" = None,
                 read_history: "pl.DataFrame | None" = None):
    """The ``RealizedEnd`` of the solved sub-solve ``solve_name`` (module docstring).

    ``read_history``: the online history this sub-solve read at its start (``RealizedTimeline.read``); its own
    history continues it when this solve's first steps continued from it.  ``provider`` (the sub-solve's
    ``FlexDataProvider``) supplies the realized dispatch and the solve's sets; ``work_folder`` only forms its keys."""
    from flextool.engine.solve._realized_timeline import RealizedEnd

    sd = work_folder / "solve_data"
    unitsize = _read_unitsize_long(work_folder, provider=provider)
    # ---- roll_end_state: v_state[n, last_t] * unitsize per nodeState node ----
    # Mirrors flextool's ``write_p_roll_continue_state``: takes v_state at
    # the LAST realized (period, time) pair (from ``realized_dispatch.csv``),
    # multiplies by p_entity_unitsize, and emits a (node, value) row per
    # nodeState node.  Skipped when the solve has no nodeState or no
    # realized dispatch.  See flextool/process_outputs/handoff_writers.py:
    # 250-271 (``_load_realized_period_time_last``) and 425-468.
    #
    # NOTE: source MUST be ``realized_dispatch`` (end-of-realized-commitment,
    # e.g. roll_7 jump=4 realizes t0029-t0032 → last = t0032), NOT
    # ``period__time_last`` (end-of-horizon, e.g. t0036 for the same roll).
    # Using the horizon-end variant breaks rolling storage handoff: the next
    # roll starts from a wrong initial v_state.
    roll_end_state_df = None
    nodes_state = _read_singles(sd / "nodeState.csv", provider=provider)
    # Carry the COMMITTED JUMP-END storage state of the realized TRUNK
    # (restores GMPL value parity).  Prefer the Provider anchor
    # ``solve_data/realized_dispatch`` (trunk-only, committed jump-end —
    # emitted by ``emit_realized_dispatch`` before the handoff is built), in
    # its emitted order, over the in-memory ``flex_data.realized_dispatch``
    # (the de-duplicated output row set).  Fall back to the latter only when
    # the Provider key is absent (unit-test synthesis, no real solve).
    # The last realized step in time (``_last_realized_step``: the emitted order of
    # ``solve_data/realized_dispatch``, equivalent to ``_load_realized_period_time_last`` followed by
    # ``last_pairs[-1]`` in v3.32.0's ``write_p_roll_continue_state``), shared by the three roll carriers.
    last_step = _last_realized_step(sd, flex_data, provider=provider)
    # The committed cells of a forecasts-only fan carry unit commitment to the next solve when no realization
    # solve follows this one (a realization solve's own carries continue the run then).
    fan_online = (None if realized_dispatch_parents is not None and solve_name in realized_dispatch_parents
                  else _committed_fan_online_cells(sd, flex_data, provider=provider))
    if nodes_state and last_step is not None and "v_state" in sol._vars:
        last_d, last_t = last_step
        rcs_rows: list[tuple[str, float]] = []
        # Filter the variable's col_id frame to ONLY the last
        # (d, t) keys, then pull values for those rows alone.
        # Avoids materializing the full per-step v_state frame.
        # ``sol.value`` does ``v.frame.select(dims).with_columns(
        # value=col_value[col_id])``; we replicate that against the
        # pre-filtered frame so the result equals filtering
        # ``sol.value("v_state")`` to the last (d, t).
        _v = sol._vars["v_state"]
        _last_frame = _v.frame.filter(
            (pl.col("d") == last_d) & (pl.col("t") == last_t))
        if _last_frame.height > 0:
            _ids = _last_frame["col_id"].to_numpy()
            _vals = sol.col_value[_ids]
            last_state = _last_frame.select(*_v.dims).with_columns(
                value=pl.Series(_vals))
        else:
            last_state = None
        if last_state is not None:
            nodes_state_set = set(nodes_state)
            for r in last_state.iter_rows(named=True):
                n = str(r["n"])
                if n not in nodes_state_set:
                    continue
                v = float(r["value"]) * unitsize.get(n, 1.0)
                rcs_rows.append((n, v))
        # A representative-period node's realised level is its base-period chain at the end of the last realised
        # period (v_state_inter at that period's last base period): the state at the last realised step lies
        # inside a representative block and has a free offset.  The next solve starts its chain from it
        # (model.core rp_inter_period_start_carry, owner decision).
        rp_nodes = getattr(flex_data, "nodeState_rp", None) if flex_data is not None else None
        if rcs_rows and rp_nodes is not None and rp_nodes.height > 0 and "v_state_inter" in sol._vars:
            inter = sol.value("v_state_inter")
            if inter is not None and inter.height > 0:
                # The period's last base period: the latest on the timeline (rp_base_last), never by name.
                base_last = flex_data.rp_base_last.select(pl.col("d").cast(pl.Utf8), pl.col("b").cast(pl.Utf8))
                inter = (inter.with_columns(pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8),
                                            pl.col("b").cast(pl.Utf8))
                         .filter(pl.col("d") == str(last_d))
                         .join(base_last, on=["d", "b"], how="semi"))
                chain = {n: float(v) * unitsize.get(n, 1.0) for n, v in zip(inter["n"].to_list(),
                                                                           inter["value"].to_list())}
                rp_set = set(rp_nodes["n"].cast(pl.Utf8).to_list())
                rcs_rows = [(n, chain[n]) if n in rp_set and n in chain else (n, v) for n, v in rcs_rows]
        if rcs_rows:
            roll_end_state_df = pl.DataFrame(
                rcs_rows, schema=["node", "value"], orient="row")

    # ---- roll_end_online: committed-jump-end v_online per online process ----
    # OC1 — the online analog of ``roll_end_state`` (above).  Carries the
    # realized committed-jump-end ``v_online`` so the next roll's
    # ``online_change`` first-step row (``dt_online_carry``) sees the
    # prior roll's commitment as predecessor instead of the free start of
    # a first step without a carry (no start-up at every boundary).  Kept in
    # unit-count space (NOT ×unitsize): the online dynamics operate on
    # ``v_online ∈ [0, existing_count]``, the same units the cyclic lag
    # carries.  Read at the same last realized step as ``roll_end_state``
    # (``last_step``, computed whether or not the solve has storage).  Keyed on ``p`` alone
    # (a process has one startup_method at a time, so linear/integer never
    # mix for the same ``p``); linear and integer rows are unioned.  Rounded
    # (``snap_carried_online``): an integer column to whole units, a continuous one
    # near 0 to 0; a process moved to 0 carries its ``roll_end_flow`` as 0 too.
    roll_end_online_df = None
    _has_online_var = ("v_online_linear" in sol._vars
                       or "v_online_integer" in sol._vars)
    online_step = last_step
    if fan_online is not None:
        # The last committed step lies in the fan (after every pre-reveal realized step): read the tied value.
        online_step = (fan_online["d_ref"][-1], fan_online["t"][-1])
    # The processes whose carried units online the rounding moved to 0 (from a value that was not 0): their
    # ``roll_end_flow`` is carried as 0 with them (below), so the next roll does not ramp from a flow of units it
    # sees offline.
    snapped_off: set[str] = set()
    if online_step is not None and _has_online_var:
        from flextool.engine.output._coarse_flows import var_is_integer, var_values_at

        last_d_on, last_t_on = online_step
        rco_rows: list[tuple[str, float]] = []
        for _vname in ("v_online_linear", "v_online_integer"):
            # The committed-jump-end (d, t) alone (a coarse process's units online hold through its coarse step,
            # whose last fine step is the last realized step: the column of that coarse step).
            _lst = var_values_at(sol, flex_data, _vname, str(last_d_on), str(last_t_on))
            if _lst is None:
                continue
            _snapped = snap_carried_online(_lst, var_is_integer(sol, _vname), 0.0)
            for raw, r in zip(_lst["value"], _snapped.iter_rows(named=True)):
                rco_rows.append((str(r["p"]), float(r["value"])))
                if float(r["value"]) == 0.0 and float(raw) != 0.0:
                    snapped_off.add(str(r["p"]))
        if rco_rows:
            roll_end_online_df = pl.DataFrame(
                rco_rows, schema=["process", "value"], orient="row")

    # ---- roll_end_flow: v_flow of the ramp-limited and ramp-cost arcs at the last realized step ----
    # The next roll's first step ramps from this flow (``_load_ramp_carry``; the next roll applies it only
    # where the complete solve's predecessor of its first step is this step and adjacent).  Units of
    # unitsize, like v_flow.  ``duration`` = this step's length (the ramp room uses both step lengths).
    roll_end_flow_df = _roll_end_flow(sol, flex_data, last_step)
    if roll_end_flow_df is not None and snapped_off:
        roll_end_flow_df = roll_end_flow_df.with_columns(
            pl.when(pl.col("process").is_in(sorted(snapped_off))).then(0.0).otherwise(pl.col("value")).alias("value"))
    # ---- roll_end_step: the last realized step itself (with its duration) ----
    # The next roll links its first step to it (ramp rows with roll_end_flow, and the ramp output also in
    # models without ramp limits).
    roll_end_step_df = None
    if fan_online is not None:
        # The committed step under its period label (the name the complete solve's timeline links to).
        roll_end_step_df = pl.DataFrame({"period": [fan_online["label"][-1]], "step": [fan_online["t"][-1]],
                                         "duration": [_step_duration_at(flex_data, online_step)]})
    elif last_step is not None:
        roll_end_step_df = pl.DataFrame({"period": [last_step[0]], "step": [last_step[1]],
                                         "duration": [_step_duration_at(flex_data, last_step)]})

    # ---- online_history: the realized start-ups / shut-downs a minimum up / down time still covers ----
    # The next solve's first steps that continue from this solve's last realized step (its ``dt_ramp_carry``) owe
    # the obligations opened here (``_derived.apply_mintime_lookbacks``).  Each step keeps its ``hours_to_end``:
    # the hours from its start to the end of the last realized step (``online_step``: the committed end, inside a
    # forecasts-only fan the tied forecast ``d_ref``), walked back along this solve's ``dt_ramp_link`` over its
    # realized cells (``params._mintime.history_hours_to_end``), so it stops where the look-back stops (solve
    # start, a period that does not continue the previous one, a gap, a representative-block start).  The history
    # this solve started from is kept, its ``hours_to_end`` moved by the root's, when the walk reaches this solve's
    # ``dt_ramp_carry`` (the first step that continued from it).  Trimmed per process to ``hours_to_end <`` the
    # authored max min-up/down time (``flex_data.online_min_time``); a process without one is never stored.  The
    # start-ups / shut-downs are rounded: of a process with integer units online to whole units
    # (``round_whole_unit_events``), the others near 0 to 0 (``snap_carried_online``), so solver noise opens no
    # carried obligation.
    online_history_df = None
    last_pairs_on = None
    rd_path_on = sd / "realized_dispatch.csv"
    if _provider_has(provider, "solve_data/realized_dispatch", rd_path_on):
        try:
            last_pairs_on = _provider_read(
                provider, "solve_data/realized_dispatch", rd_path_on)
        except pl.exceptions.NoDataError:
            last_pairs_on = None
    if (last_pairs_on is None and flex_data is not None
            and getattr(flex_data, "realized_dispatch", None) is not None):
        last_pairs_on = flex_data.realized_dispatch
    _has_su_sd = any(
        v in sol._vars for v in
        ("v_startup_linear", "v_startup_integer",
         "v_shutdown_linear", "v_shutdown_integer"))
    online_min_time_df = (getattr(flex_data, "online_min_time", None)
                          if flex_data is not None else None)
    # The realized cells under this solve's step names: the realized dispatch and the committed cells of a
    # forecasts-only fan (the tied forecast ``d_ref``; the period label has no steps of its own).
    _hist_cells = []
    if last_pairs_on is not None and last_pairs_on.height > 0:
        _cols = last_pairs_on.columns
        _dc = "period" if "period" in _cols else "d"
        _tc = "step" if "step" in _cols else "t"
        _hist_cells.append(last_pairs_on.select(pl.col(_dc).cast(pl.Utf8).alias("d"),
                                                pl.col(_tc).cast(pl.Utf8).alias("t")))
    if fan_online is not None:
        _hist_cells.append(fan_online.select(pl.col("d_ref").alias("d"), "t"))
    if (_hist_cells
            and online_step is not None
            and _has_su_sd
            and online_min_time_df is not None
            and online_min_time_df.height > 0):
        from flextool.engine.preprocess.params._mintime import (
            check_history_continues_carried_step, history_hours_to_end)
        lmap = online_min_time_df.select(pl.col("p").cast(pl.Utf8), pl.col("value").cast(pl.Float64).alias("_L"))
        cells = pl.concat(_hist_cells).unique(maintain_order=True)
        _sdf = _step_duration_frame(sd, flex_data, provider=provider)
        dur = None
        if _sdf is not None and _sdf.height > 0:
            _d2 = "period" if "period" in _sdf.columns else "d"
            _t2 = "time" if "time" in _sdf.columns else ("step" if "step" in _sdf.columns else "t")
            _v2 = "value" if "value" in _sdf.columns else "p_step_duration"
            dur = (_sdf.select(pl.col(_d2).cast(pl.Utf8).alias("d"), pl.col(_t2).cast(pl.Utf8).alias("t"),
                               pl.col(_v2).cast(pl.Float64).alias("dur"))
                   .unique(subset=["d", "t"], keep="first"))
        cells = (cells.join(dur, on=["d", "t"], how="left", maintain_order="left") if dur is not None
                 else cells.with_columns(dur=pl.lit(None, dtype=pl.Float64)))
        cells = cells.with_columns(pl.col("dur").fill_null(1.0))
        h2e = history_hours_to_end(cells, getattr(flex_data, "dt_ramp_link", None), online_step,
                                   float(lmap["_L"].max()))
        hist_now = None
        if h2e is not None:
            from flextool.engine.output._coarse_flows import var_is_integer, var_values

            # Start-ups / shut-downs are continuous columns.  Of a process whose units online are integer they are
            # rounded to whole units together below (round_whole_unit_events); the others go to 0 near 0.
            whole = var_is_integer(sol, "v_online_integer")
            whole_procs = (set(flex_data.process_online_integer["p"].cast(pl.Utf8).to_list())
                           if whole and getattr(flex_data, "process_online_integer", None) is not None else set())

            def _pull_online_metric(vnames):
                # Every fine step: a coarse process's start-up / shut-down stays at its coarse step's first fine
                # step (the event at the step's start, 0 at its other steps; history_hours_to_end).
                frames = []
                for vn in vnames:
                    _all = var_values(sol, flex_data, vn)
                    if _all is None:
                        continue
                    _fr = (_all.with_columns(pl.col("d").cast(pl.Utf8).alias("__d"),
                                             pl.col("t").cast(pl.Utf8).alias("__t"))
                           .join(h2e, left_on=["__d", "__t"], right_on=["d", "t"], how="inner"))
                    if _fr.height == 0:
                        continue
                    _fr = _fr.select(pl.col("p").cast(pl.Utf8), pl.col("__d").alias("d"),
                                     pl.col("__t").alias("t"), pl.col("value"))
                    if not (whole and vn.endswith("_integer")):
                        _fr = snap_carried_online(_fr, False, 0.0)
                    frames.append(_fr)
                if not frames:
                    return None
                return pl.concat(frames).group_by(["p", "d", "t"]).agg(pl.col("value").sum())

            su = _pull_online_metric(("v_startup_linear", "v_startup_integer"))
            sh = _pull_online_metric(("v_shutdown_linear", "v_shutdown_integer"))
            if su is not None or sh is not None:
                hist_now = pl.concat([f.select("p", "d", "t") for f in (su, sh) if f is not None]).unique()
                for name, frame in (("startup", su), ("shutdown", sh)):
                    hist_now = (hist_now.join(frame.rename({"value": name}), on=["p", "d", "t"], how="left")
                                if frame is not None else hist_now.with_columns(pl.lit(0.0).alias(name)))
                hist_now = (hist_now
                            .join(cells.select("d", "t", pl.col("dur").alias("duration")), on=["d", "t"],
                                  how="left")
                            .join(h2e, on=["d", "t"], how="inner")
                            .with_columns(pl.col("startup").cast(pl.Float64).fill_null(0.0),
                                          pl.col("shutdown").cast(pl.Float64).fill_null(0.0),
                                          pl.col("duration").cast(pl.Float64).fill_null(1.0),
                                          pl.col("hours_to_end").cast(pl.Float64))
                            .select("p", "d", "t", "startup", "shutdown", "duration", "hours_to_end"))
                if whole_procs:
                    rounded = round_whole_unit_events(hist_now)
                    is_whole = pl.col("p").is_in(sorted(whole_procs))
                    hist_now = hist_now.with_columns(
                        pl.when(is_whole).then(rounded["startup"]).otherwise(pl.col("startup")).alias("startup"),
                        pl.when(is_whole).then(rounded["shutdown"]).otherwise(pl.col("shutdown")).alias("shutdown"))
        if hist_now is not None:
            # The history this solve started from (``read_history``: what it read from the realized timeline),
            # continued through the first step of this solve that continued from it.
            parts = [hist_now]
            prior_hist = read_history
            ramp_carry = getattr(flex_data, "dt_ramp_carry", None)
            if (prior_hist is not None and prior_hist.height > 0
                    and ramp_carry is not None and ramp_carry.height > 0):
                root = h2e.join(ramp_carry.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)).unique(),
                                on=["d", "t"], how="semi")
                if root.height > 1:
                    raise ValueError(f"online_history: the realized chain reaches several carried steps "
                                     f"{root.rows()}")
                if root.height == 1:
                    prior = prior_hist.rename({"process": "p", "period": "d", "step": "t"}).select(
                        pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8),
                        pl.col("startup").cast(pl.Float64), pl.col("shutdown").cast(pl.Float64),
                        pl.col("duration").cast(pl.Float64), pl.col("hours_to_end").cast(pl.Float64))
                    carried = ramp_carry.select(pl.col("d_previous").cast(pl.Utf8),
                                                pl.col("t_previous").cast(pl.Utf8)).unique()
                    check_history_continues_carried_step(prior, carried.row(0),
                                                         getattr(flex_data, "period_branch_full", None))
                    parts.append(prior.with_columns(pl.col("hours_to_end") + float(root["hours_to_end"][0])))
            combined = (pl.concat(parts).unique(subset=["p", "d", "t"], keep="first", maintain_order=True)
                        .join(lmap, on="p", how="inner")
                        .filter(pl.col("hours_to_end") < pl.col("_L"))
                        .drop("_L"))
            if combined.height > 0:
                online_history_df = (combined.rename({"p": "process", "d": "period", "t": "step"})
                                     .sort(["process", "hours_to_end"], descending=[False, True]))

    # ---- the window and holding history: series of the realized timeline (solve._realized_windows) ----
    from flextool.engine.model._window_rows_handoff import window_realized_handoff
    from flextool.engine.model.core._storage_holding_handoff import holding_history_handoff
    from flextool.engine.model.core._storage_windows_handoff import window_start_handoff
    from flextool.engine.solve._realized_windows import end_series

    holding = holding_history_handoff(flex_data, sol, last_step)
    series = end_series(window_start_handoff(flex_data, sol, last_step),
                        window_realized_handoff(flex_data, sol, last_step), holding)
    # The delayed units' realized input flows (solve._realized_delay); a realization sibling's parent writes none.
    if realized_dispatch_parents is None or solve_name not in realized_dispatch_parents:
        from flextool.engine.solve._realized_delay import DELAY_FLOW, delay_series

        delayed = delay_series(flex_data, sol)
        if delayed:
            series[DELAY_FLOW] = delayed
    return RealizedEnd(
        roll_end_state=roll_end_state_df,
        roll_end_online=roll_end_online_df,
        roll_end_flow=roll_end_flow_df,
        roll_end_step=roll_end_step_df,
        online_history=online_history_df,
        holding_end=holding[1] if holding is not None else None,
        series=series,
    )


__all__ = ["realized_end"]
