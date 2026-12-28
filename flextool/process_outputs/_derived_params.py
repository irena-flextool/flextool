"""The capacity of every entity in a solve, from its FlexData and its solution (:func:`entity_capacity_long`)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from polar_high import Solution

    from flextool.engine.preprocess.flex_data import FlexData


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
