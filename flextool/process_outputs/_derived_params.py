"""The attributes of :func:`~flextool.process_outputs.read_parameters.read_parameters` derived from several FlexData
fields (and the solution): the ramp envelope parameters, the always-process variable cost per arc, the entity
capacity.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import polars as pl

from flextool.process_outputs._inmemory_helpers import (
    wide_multi_col,
    wide_per_entity,
)

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData

from flextool.process_outputs._param_pivots import (
    _empty_pdtX_multi_col,
    _pdt_long_multi_col,
    _solve_period_multi_col,
)


def ramp_envelope_params(flex_data: "FlexData", solve_name: str) -> dict[str, pd.DataFrame]:
    """The per-solve inputs of the ramp envelope (``calc_ramp_envelope``, ``_ramp_inputs``), solve-keyed so that
    the per-roll realized slices carry, after the union, the values of the solve that realized each step:

    * ``process_arc_cap_coef_dt`` / ``process_arc_floor_share_dt`` ``(solve, period, time)`` × ``(process,
      source, sink)``: the capacity multiplier of each unit arc's maxFlow row and its floor per unit online (the
      cells that differ from 1 / 0); ``process_arc_online_cap_coef_dt`` the same multiplier in the online rows of
      a unit with online variables (without availability);
    * ``process_ramp_limit`` ``(solve, period)`` × ``(process, source, sink, limit)``: the ramp speeds of the
      solve's ramp-limit sets (no time axis: one row per period of the solve, the same values); the envelope
      reads the row of the solve that realized each step;
    * ``process_ramp_cap_coef_dt`` ``(solve, period, time)`` × ``(process, source, sink, limit)``: the ramp row's
      capacity factor c (the cells that differ from 1);
    * ``process_coarse_step_duration_dt`` / ``process_coarse_step_last_dt`` ``(solve, period, time)`` ×
      ``process``: the coarse steps of the coarse processes.
    """
    from flextool.process_outputs import _ramp_inputs

    arc = ("process", "source", "sink")
    out = {
        "process_arc_cap_coef_dt": _pdt_long_multi_col(
            _ramp_inputs.arc_capacity_factor(flex_data), solve_name=solve_name,
            col_dims=("p", "source", "sink"), col_names=arc, flex_data=flex_data),
        "process_arc_online_cap_coef_dt": _pdt_long_multi_col(
            _ramp_inputs.arc_online_capacity_factor(flex_data), solve_name=solve_name,
            col_dims=("p", "source", "sink"), col_names=arc, flex_data=flex_data),
        "process_arc_floor_share_dt": _pdt_long_multi_col(
            _ramp_inputs.arc_floor_share(flex_data), solve_name=solve_name,
            col_dims=("p", "source", "sink"), col_names=arc, flex_data=flex_data),
    }
    speed, coef = _ramp_inputs.ramp_limits(flex_data)
    dt = getattr(flex_data, "dt", None)
    periods = ([] if dt is None or dt.height == 0
               else dt.select(pl.col("d").cast(pl.Utf8)).unique(maintain_order=True).to_series().to_list())
    out["process_ramp_limit"] = _solve_period_multi_col(
        speed, periods, solve_name=solve_name, col_dims=("p", "source", "sink", "limit"),
        col_names=(*arc, "limit"))
    out["process_ramp_cap_coef_dt"] = _pdt_long_multi_col(
        coef, solve_name=solve_name, col_dims=("p", "source", "sink", "limit"), col_names=(*arc, "limit"),
        flex_data=flex_data)
    coarse_dur, coarse_last = _ramp_inputs.coarse_steps(flex_data)
    out["process_coarse_step_duration_dt"] = _pdt_long_multi_col(
        coarse_dur, solve_name=solve_name, col_dims=("p",), col_names=("process",), flex_data=flex_data)
    out["process_coarse_step_last_dt"] = _pdt_long_multi_col(
        coarse_last, solve_name=solve_name, col_dims=("p",), col_names=("process",), flex_data=flex_data)
    return out


def _build_pssdt_varCost_alwaysProcess(
    flex_data: "FlexData",
    *,
    solve_name: str,
) -> pd.DataFrame:
    """Build the ``_alwaysProcess``-keyed varCost frame for post-processing.

    The .mod's objective splits ``other_operational_cost`` into four
    sums (``pssdt_varCost_noEff``, ``..._eff_unit_source``,
    ``..._eff_unit_sink``, ``..._eff_connection``).  Python
    post-processing collapses them into a single ``(p, source, sink)``
    multiplication against ``r.flow_dt``; because ``r.flow_dt`` is
    indexed by ``process_source_sink_alwaysProcess`` tuples, varCost
    needs the same keying.

    Reference: ``_period_params._derive_varCost_pair`` (used to
    write ``pdtProcess__source__sink__dt_varCost_alwaysProcess.csv``)
    for the exact algebra.  Replicated here directly on FlexData
    Params (``p_pdt_varCost_source``, ``p_pdt_varCost_sink``,
    ``p_pdt_varCost_process``) so we don't need to round-trip via the
    on-disk CSV.

    Returns a wide ``DataFrame`` with row index ``(solve, period, time)``
    and column MultiIndex ``(process, source, sink)``.  Tuples where
    every dt-row would be zero are dropped (matches the CSV writer's
    ``filter(value != 0.0)``).
    """
    pss_frame = flex_data.process_source_sink
    if pss_frame is None or pss_frame.height == 0:
        return _empty_pdtX_multi_col(
            col_names=("process", "source", "sink"),
        )

    # Build alwaysProcess pss: each direct-method arc (src != p, snk != p)
    # contributes BOTH ``(p, src, p)`` and ``(p, p, snk)``; arcs where p
    # already appears as endpoint pass through unchanged.  This mirrors
    # the cascade-side derivation in
    # ``flextool.process_outputs.read_sets`` ~ L380-390.
    pss_pdf = pss_frame.select("p", "source", "sink").to_pandas()
    always_rows: list[tuple[str, str, str]] = []
    for p, src, snk in zip(
        pss_pdf["p"], pss_pdf["source"], pss_pdf["sink"],
    ):
        if src == p or snk == p:
            always_rows.append((p, src, snk))
        else:
            always_rows.append((p, src, p))
            always_rows.append((p, p, snk))
    # Dedup preserving order.
    always_rows = list(dict.fromkeys(always_rows))

    # Membership sets used to gate per-side OOC contributions.  Use the
    # canonical (process, node) sets (input-arc nodes for source,
    # output-arc nodes for sink); ``process_source_sink`` itself
    # contains intermediate (p, p) entries for indirect units and so
    # cannot be projected directly.
    proc_src_pairs: set[tuple[str, str]] = set()
    if (flex_data.process_source_canonical is not None
            and flex_data.process_source_canonical.height > 0):
        for p, n in flex_data.process_source_canonical.select(
            "p", "source",
        ).iter_rows():
            proc_src_pairs.add((str(p), str(n)))
    proc_snk_pairs: set[tuple[str, str]] = set()
    if (flex_data.process_sink_canonical is not None
            and flex_data.process_sink_canonical.height > 0):
        for p, n in flex_data.process_sink_canonical.select(
            "p", "sink",
        ).iter_rows():
            proc_snk_pairs.add((str(p), str(n)))

    def _as_lookup_dt(
        param, key_cols: tuple[str, ...],
    ):
        """Materialise a FlexData Param into a lookup ``f(*full_key) → value``.

        ``broadcast_to_period_time`` returns Params whose dims
        depend on the authored Spine shape (SCALAR → ``(p, sink)``,
        MAP_PERIOD → ``(p, sink, d)``, MAP_PERIOD_TIME → ``(p, sink, d, t)``).
        Polar_high broadcasts the lower-dim Params lazily at constraint
        emission, but the output writers consume frames directly — so we
        key the dict by the Param's actual dim subset of ``key_cols`` and
        project the requested ``full_key`` onto that subset on lookup.
        """
        if param is None or param.frame.height == 0:
            return lambda *_args: 0.0
        present = tuple(c for c in key_cols if c in param.dims)
        proj_idx = [key_cols.index(c) for c in present]
        out: dict[tuple[str, ...], float] = {}
        cols = [*present, "value"] if present else ["value"]
        for row in param.frame.select(*cols).iter_rows():
            if present:
                *k, v = row
                out[tuple(str(x) for x in k)] = float(v)
            else:
                # Pure scalar — single global value.
                out[()] = float(row[0])
        def _lookup(*full_key, _out=out, _idx=proj_idx):
            return _out.get(tuple(full_key[i] for i in _idx), 0.0)
        return _lookup

    src_ooc = _as_lookup_dt(
        flex_data.p_pdt_varCost_source, ("p", "source", "d", "t"),
    )
    snk_ooc = _as_lookup_dt(
        flex_data.p_pdt_varCost_sink, ("p", "sink", "d", "t"),
    )
    proc_ooc = _as_lookup_dt(
        flex_data.p_pdt_varCost_process, ("p", "d", "t"),
    )

    # dt grid for the broadcast.
    dt_frame = flex_data.dt
    if dt_frame is None or dt_frame.height == 0:
        return _empty_pdtX_multi_col(
            col_names=("process", "source", "sink"),
        )
    dt_pairs = [
        (str(d), str(t))
        for d, t in dt_frame.select("d", "t").iter_rows()
    ]

    # Build (solve, period, time, process, source, sink, value) long frame.
    # For each alwaysProcess tuple + each (d, t), sum gated contributions.
    rec_solve: list[str] = []
    rec_d: list[str] = []
    rec_t: list[str] = []
    rec_p: list[str] = []
    rec_src: list[str] = []
    rec_snk: list[str] = []
    rec_v: list[float] = []
    # A built-in storage's connection pays ``other_operational_cost`` only on the arcs into its paying nodes
    # (``connection_cost_sink``; the objective's ``_paying_arcs`` in ``params/_direct/_process.py``).
    paying: dict[str, set[str]] = {}
    cost_sinks = getattr(flex_data, "connection_cost_sink", None)
    if cost_sinks is not None and cost_sinks.height > 0:
        for p, n in cost_sinks.select("p", "n").iter_rows():
            paying.setdefault(str(p), set()).add(str(n))
    for (p, src, snk) in always_rows:
        # Track whether this tuple ever has a non-zero value — drop if
        # universally zero (matches the CSV writer's filter).
        any_nonzero = False
        local_pairs: list[tuple[str, str, float]] = []
        for (d, t) in dt_pairs:
            v = 0.0
            if (p, src) in proc_src_pairs:
                v += src_ooc(p, src, d, t)
            if (p, snk) in proc_snk_pairs:
                v += snk_ooc(p, snk, d, t)
            # alwaysProcess gating for the process-level OOC term:
            # include only when one of the (always-process) endpoints is
            # in process_source ∪ process_sink (matches
            # ``_derive_varCost_pair`` ``if always: ... if (p, snk) in
            # proc_snk or (p, snk) in proc_src``).
            if ((p, snk) in proc_snk_pairs or (p, snk) in proc_src_pairs) and (
                    p not in paying or snk in paying[p]):
                v += proc_ooc(p, d, t)
            if v != 0.0:
                any_nonzero = True
            local_pairs.append((d, t, v))
        if not any_nonzero:
            continue
        for (d, t, v) in local_pairs:
            rec_solve.append(solve_name)
            rec_d.append(d)
            rec_t.append(t)
            rec_p.append(p)
            rec_src.append(src)
            rec_snk.append(snk)
            rec_v.append(v)

    if not rec_solve:
        return _empty_pdtX_multi_col(
            col_names=("process", "source", "sink"),
        )

    long_pl = pl.DataFrame({
        "solve": rec_solve,
        "d": rec_d,
        "t": rec_t,
        "p": rec_p,
        "source": rec_src,
        "sink": rec_snk,
        "value": rec_v,
    })
    return wide_multi_col(
        long_pl,
        row_dims=("solve", "d", "t"),
        col_dims=("p", "source", "sink"),
        dt=flex_data.dt,
        row_names=("solve", "period", "time"),
        col_names=("process", "source", "sink"),
    )


def _entity_all_capacity(
    flex_data: "FlexData",
    solution: "Solution",
    *,
    solve_name: str,
) -> pd.DataFrame:
    """``entity_all_capacity[(solve, period), entity]``: :func:`entity_capacity_long` of FlexData + the live
    solution, wide.  The in-memory ``total``-capacity parameter consumed by the rendering layer (``out_capacity``
    etc.)."""
    combined = entity_capacity_long(flex_data, solution)
    if combined.height == 0:
        idx = pd.MultiIndex.from_arrays([[], []], names=["solve", "period"])
        out = pd.DataFrame(index=idx, dtype=float)
        out.columns.name = "entity"
        return out
    pl_df = combined.with_columns(pl.lit(solve_name).alias("solve"))
    return wide_per_entity(
        pl_df.rename({"total": "value"}),
        row_dims=("solve", "d"),
        col_dim="e",
        dt=flex_data.dt,
        row_names=("solve", "period"),
        col_name="entity",
    )


def entity_capacity_long(flex_data: "FlexData", solution: "Solution") -> pl.DataFrame:
    """``[e, d, total]`` (labels Utf8): the capacity of every unit, connection and storage node in each period of a
    solve, from FlexData + its solution (polars long form end to end).

    Formula::

        entity_all_capacity[e, d] =
            existing[e, d]
              + sum over (e, d_inv, d) in edd_invest of
                v_invest[e, d_inv] * unitsize[e]
              - sum over (e, d_dv) in ed_divest with years[d_dv] <= years[d] of
                v_divest[e, d_dv] * unitsize[e]
              - v_divested_built[e, d] * unitsize[e]   (the model-built capacity retired so far)
              + v_extended[e, d] * unitsize[e]         (the capacity extended beyond its end of life)

        entity_all_capacity[e, L] = Σ_{b ∈ B(L)} pd_branch_weight[b] · entity_all_capacity[e, b]
          L a realized investment period (``realized_invest_periods``) that is the label of a stochastic fan whose
          branch periods B(L) decide investments or retirements (``invest_solve_branching_method`` other than
          ``operations_only``)

    In such a fan the label decides nothing; the capacity at the label is that of its branches, weighted as the
    reported investment (``v_invest_fan``) and the costs weight them (:mod:`._fan_labels`).  A realized label is a
    tied period (the reveal period under ``investments_after_reveal_period``), so this is the capacity of every
    branch.  An unrealized label keeps its own row: its branches' investments are per branch and not reported.
    """
    # Collect base existing — start from p_entity_all_existing if
    # available; else fall back to a (entity × period) zero frame
    # spanning the active periods.
    if (flex_data.p_entity_all_existing is not None
            and flex_data.p_entity_all_existing.frame.height > 0):
        existing_lf = flex_data.p_entity_all_existing.frame.lazy().select(
            pl.col("e").cast(pl.Utf8),
            pl.col("d").cast(pl.Utf8),
            pl.col("value").alias("existing"),
        )
    else:
        existing_lf = pl.DataFrame(
            schema={"e": pl.Utf8, "d": pl.Utf8, "existing": pl.Float64},
        ).lazy()

    # Unitsize map: process p_unitsize ∪ node p_state_unitsize.
    unitsize_pieces: list[pl.LazyFrame] = []
    if (flex_data.p_unitsize is not None
            and flex_data.p_unitsize.frame.height > 0):
        unitsize_pieces.append(
            flex_data.p_unitsize.frame.lazy().select(
                pl.col("p").cast(pl.Utf8).alias("e"),
                pl.col("value").alias("unitsize"),
            )
        )
    if (flex_data.p_state_unitsize is not None
            and flex_data.p_state_unitsize.frame.height > 0):
        unitsize_pieces.append(
            flex_data.p_state_unitsize.frame.lazy().select(
                pl.col("n").cast(pl.Utf8).alias("e"),
                pl.col("value").alias("unitsize"),
            )
        )
    if unitsize_pieces:
        unitsize_lf = pl.concat(unitsize_pieces, how="vertical")
    else:
        unitsize_lf = pl.DataFrame(
            schema={"e": pl.Utf8, "unitsize": pl.Float64},
        ).lazy()

    # Active solution slices.  ``solution.value`` returns long form
    # ``(*dims, value)``.  The polars LP splits invest/divest into
    # process-side (``v_invest_p`` / ``v_divest_p``) and node-side
    # (``v_invest_n`` / ``v_divest_n``) variables; we union them.
    def _try_value(name: str) -> "pl.DataFrame":
        if name not in solution._vars:
            return pl.DataFrame(
                schema={"e": pl.Utf8, "d": pl.Utf8, "value": pl.Float64},
            )
        df = solution.value(name)
        # The polars LP uses ``p`` / ``n`` for the entity dim; rename
        # to the canonical ``e``.  Also accept ``entity`` / ``period``.
        rename = {}
        for src, dst in (("p", "e"), ("n", "e"),
                          ("entity", "e"), ("period", "d")):
            if src in df.columns and dst not in df.columns:
                rename[src] = dst
        if rename:
            df = df.rename(rename)
        return df.select(
            pl.col("e").cast(pl.Utf8),
            pl.col("d").cast(pl.Utf8),
            "value",
        )

    invest_pieces = []
    divest_pieces = []
    for nm in ("v_invest", "v_invest_p", "v_invest_n"):
        f = _try_value(nm)
        if f.height > 0:
            invest_pieces.append(f)
    for nm in ("v_divest", "v_divest_p", "v_divest_n"):
        f = _try_value(nm)
        if f.height > 0:
            divest_pieces.append(f)
    # FlexData / solution dim columns may be Enum dtype (from
    # ``cast_flexdata_axes`` at the end of ``load_flextool``); empty
    # fallback frames declare Utf8.  ``_try_value`` casts the
    # populated side to Utf8 (see above) so every concat input shares
    # the empty-fallback dtype — no per-input cast needed here.
    invest = (pl.concat(invest_pieces, how="vertical") if invest_pieces
              else pl.DataFrame(schema={"e": pl.Utf8, "d": pl.Utf8, "value": pl.Float64}))
    divest = (pl.concat(divest_pieces, how="vertical") if divest_pieces
              else pl.DataFrame(schema={"e": pl.Utf8, "d": pl.Utf8, "value": pl.Float64}))

    # invest contribution per (e, d) — the investments in service in d (the cohort table's view)
    from flextool.engine.preprocess.params._cohorts import in_service
    frames = in_service(flex_data)
    if frames.alive.height > 0:
        edd = frames.alive.lazy().with_columns(
            pl.col("e").cast(pl.Utf8),
            pl.col("d_invest").cast(pl.Utf8),
            pl.col("d").cast(pl.Utf8),
        )
        invest_contrib = (
            edd.join(invest.lazy().rename({"d": "d_invest", "value": "v_inv"}),
                     on=["e", "d_invest"], how="inner")
               .join(unitsize_lf, on="e", how="inner")
               .select(
                    "e", "d",
                    invested=pl.col("v_inv") * pl.col("unitsize"),
                )
               .group_by(["e", "d"]).agg(pl.col("invested").sum())
        )
    else:
        invest_contrib = pl.DataFrame(
            schema={"e": pl.Utf8, "d": pl.Utf8, "invested": pl.Float64},
        ).lazy()

    # divest contribution per (e, d) — the retirements of the process / storage-node options (entity column
    # ``p`` / ``n``) counting in d.
    def _normalize_divest_active(df: pl.DataFrame) -> pl.LazyFrame:
        """``(e, d_divest, d)`` Utf8, from a frame whose entity column (the first) is ``p`` or ``n``."""
        return df.lazy().select(
            pl.col(df.columns[0]).cast(pl.Utf8).alias("e"),
            pl.col("d_divest").cast(pl.Utf8),
            pl.col("d").cast(pl.Utf8),
        )

    _divest_active_frames = [
        _normalize_divest_active(frame)
        for frame in (frames.retired_p, frames.retired_n)
        if frame.height > 0
    ]
    if _divest_active_frames:
        edd_dv = (pl.concat(_divest_active_frames, how="vertical")
                  if len(_divest_active_frames) > 1 else _divest_active_frames[0])
        divest_contrib = (
            edd_dv.join(divest.lazy().rename({"d": "d_divest", "value": "v_dv"}),
                        on=["e", "d_divest"], how="inner")
                  .join(unitsize_lf, on="e", how="inner")
                  .select(
                      "e", "d",
                      divested=pl.col("v_dv") * pl.col("unitsize"),
                  )
                  .group_by(["e", "d"]).agg(pl.col("divested").sum())
        )
    elif (flex_data.ed_divest_set is not None
              and flex_data.ed_divest_set.height > 0):
        # Fallback: each (e, d_dv) divests carry-over from d_dv onward
        # within the same period set.  Without years map, take only
        # the divestment in the same period.
        edd_dv = flex_data.ed_divest_set.lazy()
        cols = flex_data.ed_divest_set.columns
        rename = {}
        if cols[0] not in ("e", "entity"):
            rename[cols[0]] = "e"
        elif cols[0] == "entity":
            rename["entity"] = "e"
        if len(cols) > 1 and cols[1] != "d":
            rename[cols[1]] = "d"
        if rename:
            edd_dv = edd_dv.rename(rename)
        edd_dv = edd_dv.with_columns(
            pl.col("e").cast(pl.Utf8),
            pl.col("d").cast(pl.Utf8),
        )
        divest_contrib = (
            edd_dv.join(divest.lazy().rename({"value": "v_dv"}),
                        on=["e", "d"], how="inner")
                  .join(unitsize_lf, on="e", how="inner")
                  .select(
                      "e", "d",
                      divested=pl.col("v_dv") * pl.col("unitsize"),
                  )
        )
    else:
        divest_contrib = pl.DataFrame(
            schema={"e": pl.Utf8, "d": pl.Utf8, "divested": pl.Float64},
        ).lazy()

    # Combine: outer-join on (e, d) and sum.  ``how="full"`` requires
    # explicit coalesce on the join keys.  Every input has already
    # been normalised to Utf8 ``e`` / ``d`` above (so Enum-typed
    # populated frames don't clash with the Utf8 empty fallbacks).
    # The model-built capacity retired so far, counting in d (``v_divested_built``, already per (e, d)).
    built_pieces = [f for f in (_try_value("v_divested_built_p"), _try_value("v_divested_built_n")) if f.height > 0]
    built_contrib = (
        pl.concat(built_pieces, how="vertical").lazy()
          .join(unitsize_lf, on="e", how="inner")
          .select("e", "d", divested_built=pl.col("value") * pl.col("unitsize"))
        if built_pieces else
        pl.DataFrame(schema={"e": pl.Utf8, "d": pl.Utf8, "divested_built": pl.Float64}).lazy()
    )
    # The capacity extended beyond its end of life, in service in d (``v_extended``, per (e, d)).
    ext_pieces = [f for f in (_try_value("v_extended_p"), _try_value("v_extended_n")) if f.height > 0]
    ext_contrib = (
        pl.concat(ext_pieces, how="vertical").lazy()
          .join(unitsize_lf, on="e", how="inner")
          .select("e", "d", extended=pl.col("value") * pl.col("unitsize"))
        if ext_pieces else
        pl.DataFrame(schema={"e": pl.Utf8, "d": pl.Utf8, "extended": pl.Float64}).lazy()
    )
    j1 = existing_lf.join(
        invest_contrib, on=["e", "d"], how="full", coalesce=True,
    )
    j2 = (j1.join(divest_contrib, on=["e", "d"], how="full", coalesce=True)
            .join(built_contrib, on=["e", "d"], how="full", coalesce=True)
            .join(ext_contrib, on=["e", "d"], how="full", coalesce=True))
    combined = (
        j2.with_columns(
            existing=pl.col("existing").fill_null(0.0),
            invested=pl.col("invested").fill_null(0.0),
            divested=pl.col("divested").fill_null(0.0),
            divested_built=pl.col("divested_built").fill_null(0.0),
            extended=pl.col("extended").fill_null(0.0),
        )
        .with_columns(
            total=pl.col("existing") + pl.col("invested") - pl.col("divested") - pl.col("divested_built")
            + pl.col("extended"),
        )
        .filter(pl.col("e").is_not_null() & pl.col("d").is_not_null())
        .select("e", "d", "total")
        .collect()
    )
    from flextool.process_outputs._fan_labels import at_fan_labels, recourse_branch_labels

    realized = set(flex_data.realized_invest_periods or ())
    tied = [b for b, label in recourse_branch_labels(flex_data, retirements=True).items() if label in realized]
    if tied and combined.height > 0:
        at_label = at_fan_labels(combined.filter(pl.col("d").is_in(tied)), flex_data, "d",
                                 value="total").rename({"total": "at_label"})
        combined = (combined.join(at_label, on=["e", "d"], how="full", coalesce=True, maintain_order="left_right")
                            .select("e", "d", total=pl.coalesce("at_label", "total")))
    return combined
