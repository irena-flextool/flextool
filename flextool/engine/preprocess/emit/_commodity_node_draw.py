"""The net draw of a solved step from commodity nodes, weighted per commodity: the measure the LP's commodity rows use.

For each flow ``[p, source, sink, d, t]`` (``v_flow``; the net flow of a one-variable connection, so below 0 where it runs from
sink to source) whose ``source`` is a node of commodity ``c`` — ``coef[c] · value · us ·
dur · rpw`` (noEff) or that × ``slope`` (eff: ``slope`` already carries a direct unit's conversion_flow_coeff ratio,
#10 / Q12); for each whose ``sink`` is such a node, minus the same flow piece (no slope); plus, on an eff arc of a
``min_load_efficiency`` process, ``coef · v_online · section · us · dur · rpw`` (core/'s ``_eff_fuel_input``); plus
the start-up input draw ``coef · v_startup · startup_energy · us · rpw`` at the start-up node (core/'s
``_startup_draw``: an event, no step duration).  ``rpw`` is ``timestep_weight``.

This is the right-hand side of ``commodity_ladder_balance`` per step (``coef`` 1) and the CO2 of the CO2 caps
(``coef`` the CO2 content): the realized ladder purchase (``flex_data._handoff_commodity``) and the realized CO2
(``_co2_accumulators``) both read it.  Rows with ``coef`` 0 are left out.
"""
from __future__ import annotations

import logging

import polars as pl

from flextool.engine.input._axis_enums import alias_to_axis, lit_axis, rename_to_axis, schema_dtype

_logger = logging.getLogger(__name__)


def param_frame(param, *cols: str) -> pl.DataFrame:
    """``param.frame``, or an empty frame with the given dim columns and ``value``."""
    if param is None or not hasattr(param, "frame"):
        schema = {c: schema_dtype(None, c) for c in cols}
        schema["value"] = pl.Float64
        return pl.DataFrame(schema=schema)
    return param.frame


def set_frame(df, *cols: str) -> pl.DataFrame:
    """``df``, or an empty frame with the given dim columns when it is None or empty."""
    if df is None or df.height == 0:
        return pl.DataFrame(schema={c: schema_dtype(None, c) for c in cols})
    return df


def empty_draw() -> pl.DataFrame:
    """The empty ``[c, attr_node, period, t, contribution]`` frame of :func:`commodity_node_draw`."""
    return pl.DataFrame(schema={"c": schema_dtype(None, "c"), "attr_node": schema_dtype(None, "e"),
                                "period": schema_dtype(None, "d"), "t": schema_dtype(None, "t"),
                                "contribution": pl.Float64})


def commodity_node_draw(flex_data, sol, cn: pl.DataFrame, coef: pl.DataFrame, dt: "pl.DataFrame | None", *,
                        measure: str) -> pl.DataFrame:
    """``[c, attr_node, period, t, contribution]``: the draw of each solved step from the nodes ``cn`` (``[c, n]``)
    weighted by ``coef`` (``[c, content]``), per commodity and node (module docstring).  ``dt`` (``[d, t]``)
    restricts the steps; None takes every step of the solve.  ``measure`` names the caller in the warning about a
    missing ``p_section``.  Empty when nothing is drawn."""
    from flextool.engine.output._coarse_flows import net_flow_values, var_values

    # Every fine step, also of coarse processes (one LP column per coarse step).
    v_flow = net_flow_values(sol, flex_data)
    if v_flow is None or v_flow.height == 0:
        return empty_draw()

    p_step_duration = param_frame(
        getattr(flex_data, "p_step_duration", None), "d", "t",
    ).select("d", "t", pl.col("value").alias("dur"))
    if p_step_duration.height == 0:
        return empty_draw()

    p_rp_weight = param_frame(
        getattr(flex_data, "p_timestep_weight", None), "d", "t",
    ).select("d", "t", pl.col("value").alias("rpw"))

    pss_eff = set_frame(
        getattr(flex_data, "process_source_sink_eff", None),
        "p", "source", "sink",
    ).with_columns(branch=lit_axis("eff", "branch"))
    pss_noeff = set_frame(
        getattr(flex_data, "process_source_sink_noEff", None),
        "p", "source", "sink",
    ).with_columns(branch=lit_axis("noEff", "branch"))
    pss = pl.concat([pss_eff, pss_noeff], how="diagonal")

    if coef.height == 0:
        return empty_draw()

    us_param = (getattr(flex_data, "p_all_entity_unitsize", None)
                or getattr(flex_data, "p_unitsize", None))
    # ``p_all_entity_unitsize`` is keyed on the entity-union axis ``e`` (unit ∪ node ∪ connection); ``p_unitsize`` on
    # the process axis ``p``.  Either carries the per-process unitsize joined against ``v_flow.p`` below, under a
    # different column name — read whichever entity column is present.
    us_frame = param_frame(us_param, "p")
    us_entity_col = "e" if "e" in us_frame.columns else "p"
    # Cast the unitsize entity column to ``v_flow.p``'s dtype so the ``left_on="p", right_on="p_us"`` join never mixes
    # Enum + Utf8 (the entity-union ``e`` enum and the process ``p`` enum are distinct dtypes).
    _p_dtype = v_flow.schema.get("p", pl.Utf8)
    unitsize = us_frame.select(
        pl.col(us_entity_col).cast(_p_dtype, strict=False).alias("p_us"),
        pl.col("value").alias("us"))

    slope = param_frame(
        getattr(flex_data, "p_slope", None), "p", "d", "t",
    ).select("p", "d", "t", pl.col("value").alias("slope"))

    pmle = set_frame(getattr(flex_data, "process_min_load_eff", None), "p")
    if pmle.height > 0 and getattr(flex_data, "p_section", None) is None:
        _logger.warning(
            "%s: model uses min_load_efficiency on %d process(es) but p_section is unavailable; the section fuel "
            "is left out of the realized draw (the LP counts it). Affected: %s",
            measure, pmle.height, sorted(pmle["p"].cast(pl.Utf8).to_list())[:10],
        )

    startup = _startup_draw(flex_data, sol, dt, cn, coef, unitsize, p_rp_weight)

    # Filter v_flow: the steps asked for (all without ``dt``) × incident to a node of cn × non-zero.
    nodes = list(cn["n"].cast(pl.Utf8).unique().to_list())
    vf = (v_flow
        .filter((pl.col("source").is_in(nodes))
                | (pl.col("sink").is_in(nodes)))
        .filter(pl.col("value").abs() > 0.0))
    if dt is not None:
        vf = vf.join(dt, on=["d", "t"], how="inner")
    if vf.height == 0 and startup.height == 0:
        return empty_draw()

    # Annotate every row (left joins with default fills).
    def _ljoin(frame, payload, fill, **kw):
        if payload.height == 0:
            return frame.with_columns(
                **{k: pl.lit(v) for k, v in fill.items()})
        return (frame.join(payload, how="left", **kw)
                     .with_columns(*[pl.col(k).fill_null(v)
                                     for k, v in fill.items()]))

    vf = vf.join(pss, on=["p", "source", "sink"], how="left") \
           .join(p_step_duration, on=["d", "t"], how="left") \
           .with_columns(pl.col("dur").fill_null(0.0))
    vf = _ljoin(vf, p_rp_weight, {"rpw": 1.0}, on=["d", "t"])
    vf = _ljoin(vf, unitsize, {"us": 1.0}, left_on="p", right_on="p_us")
    vf = _ljoin(vf, slope, {"slope": 1.0}, on=["p", "d", "t"])

    # Draw branch (source ∈ cn nodes).  Skip rows whose pss isn't categorised (branch null).
    cn_emis = cn.pipe(rename_to_axis, {"n": "source", "c": "c_emis"})
    co2_emis = coef.rename({"c": "c_emis", "content": "content_emis"})
    emis = (vf
        .join(cn_emis, on="source", how="inner")
        .join(co2_emis, on="c_emis", how="left")
        .with_columns(pl.col("content_emis").fill_null(0.0))
        .filter(pl.col("content_emis") != 0.0)
        .filter(pl.col("branch").is_not_null())
        .with_columns(
            # ``slope`` already carries a direct unit's conversion_flow_coeff ratio (#10 / Q12),
            # so no separate fc_sink/fc_source coefficient is applied on top of it.
            slope_used=pl.when(pl.col("branch") == "eff")
                         .then(pl.col("slope")).otherwise(1.0),
        )
        .with_columns(
            contribution=(
                pl.col("content_emis")
                * pl.col("value") * pl.col("us") * pl.col("dur")
                * pl.col("rpw") * pl.col("slope_used")),
            attr_node=pl.col("source"),
        )
        .select(pl.col("c_emis").alias("c"), "attr_node", alias_to_axis("d", "period"), "t", "contribution"))

    # Delivery branch (sink ∈ cn nodes).
    cn_rem = cn.pipe(rename_to_axis, {"n": "sink", "c": "c_rem"})
    co2_rem = coef.rename({"c": "c_rem", "content": "content_rem"})
    rem = (vf
        .join(cn_rem, on="sink", how="inner")
        .join(co2_rem, on="c_rem", how="left")
        .with_columns(pl.col("content_rem").fill_null(0.0))
        .filter(pl.col("content_rem") != 0.0)
        .with_columns(
            contribution=(
                -pl.col("content_rem")
                * pl.col("value") * pl.col("us") * pl.col("dur")
                * pl.col("rpw")),
            attr_node=pl.col("sink"),
        )
        .select(pl.col("c_rem").alias("c"), "attr_node", alias_to_axis("d", "period"), "t", "contribution"))

    # Min-load efficiency section fuel (v_online_linear / v_online_integer × section × unitsize), core/_conversion.py's
    # _eff_fuel_input section_lin / section_int terms, on top of the eff slope term above.  Only the draw branch has a
    # section term (the delivery branch has none in the LP either); restricted to eff arcs via ``pss``'s branch tag.
    minload = empty_draw()
    if pmle.height > 0 and getattr(flex_data, "p_section", None) is not None:
        section_arcs = (pss.filter(pl.col("branch") == "eff").select("p", "source", "sink")
                        .join(pmle, on="p", how="inner")
                        .join(cn_emis, on="source", how="inner"))
        if section_arcs.height > 0:
            online_long = None
            sol_vars = getattr(sol, "_vars", {}) or {}
            for var_name in ("v_online_linear", "v_online_integer"):
                if var_name in sol_vars:
                    vd = var_values(sol, flex_data, var_name)
                    if vd is not None and vd.height > 0:
                        online_long = (vd.select("p", "d", "t", "value") if online_long is None
                                       else pl.concat([online_long, vd.select("p", "d", "t", "value")],
                                                       how="vertical"))
            if online_long is not None and online_long.height > 0:
                if dt is not None:
                    online_long = online_long.join(dt, on=["d", "t"], how="inner")
                online = online_long.join(section_arcs, on="p", how="inner")
                if online.height > 0:
                    p_section = param_frame(flex_data.p_section, "p", "d", "t").select(
                        "p", "d", "t", pl.col("value").alias("section"))
                    online = (online.join(p_section, on=["p", "d", "t"], how="left")
                              .with_columns(pl.col("section").fill_null(0.0))
                              .join(p_step_duration, on=["d", "t"], how="left")
                              .with_columns(pl.col("dur").fill_null(0.0)))
                    online = _ljoin(online, p_rp_weight, {"rpw": 1.0}, on=["d", "t"])
                    online = _ljoin(online, unitsize, {"us": 1.0}, left_on="p", right_on="p_us")
                    online = (online.join(co2_emis, on="c_emis", how="left")
                        .with_columns(pl.col("content_emis").fill_null(0.0))
                        .filter(pl.col("content_emis") != 0.0)
                        .with_columns(
                            contribution=(
                                pl.col("content_emis")
                                * pl.col("value") * pl.col("section")
                                * pl.col("us") * pl.col("dur") * pl.col("rpw")),
                            attr_node=pl.col("source"))
                        .select(pl.col("c_emis").alias("c"), "attr_node", alias_to_axis("d", "period"), "t",
                                "contribution"))
                    if online.height > 0:
                        minload = online

    parts = [emis, rem]
    if minload.height > 0:
        parts.append(minload.cast({"c": emis.schema["c"], "attr_node": emis.schema["attr_node"],
                                   "period": emis.schema["period"], "t": emis.schema["t"]}))
    if startup.height > 0:
        parts.append(startup.cast({"c": emis.schema["c"], "attr_node": emis.schema["attr_node"],
                                   "period": emis.schema["period"], "t": emis.schema["t"]}))
    out = pl.concat(parts, how="vertical")
    return out if out.height > 0 else empty_draw()


def _startup_draw(flex_data, sol, dt: "pl.DataFrame | None", cn: pl.DataFrame, coef: pl.DataFrame,
                  unitsize: pl.DataFrame, p_rp_weight: pl.DataFrame) -> pl.DataFrame:
    """``[c, attr_node, period, t, contribution]``: the start-up input draws of the steps ``dt`` (all without),
    ``coef[c] · v_startup[p,d,t] · startup_energy[p,n,d] · unitsize[p] · timestep_weight[d,t]`` at the start-up node n
    of commodity c (core._conversion._startup_draw: an event, no step duration).  A coarse process's start-up stays
    at the first fine step of its coarse step (``var_values`` mode ``first``).  Empty without start-up draws."""
    from flextool.engine.input._axis_enums import cast_dim
    from flextool.engine.output._coarse_flows import var_values

    empty = pl.DataFrame(schema={"c": pl.Utf8, "attr_node": schema_dtype(None, "e"),
                                 "period": schema_dtype(None, "d"), "t": schema_dtype(None, "t"),
                                 "contribution": pl.Float64})
    pn = getattr(flex_data, "process_startup_node", None)
    se = getattr(flex_data, "p_startup_energy", None)
    if pn is None or pn.height == 0 or se is None:
        return empty
    starts = [vd.select(pl.col("p").cast(pl.Utf8), pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8),
                        pl.col("value").cast(pl.Float64))
              for name in ("v_startup_linear", "v_startup_integer")
              if (vd := var_values(sol, flex_data, name)) is not None and vd.height > 0]
    if not starts:
        return empty
    cn_u = cn.select(pl.col("c").cast(pl.Utf8), pl.col("n").cast(pl.Utf8))
    content = coef.select(pl.col("c").cast(pl.Utf8), pl.col("content").cast(pl.Float64))
    rpw = p_rp_weight.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8), pl.col("rpw").cast(pl.Float64))
    us = unitsize.select(pl.col("p_us").cast(pl.Utf8).alias("p"), pl.col("us").cast(pl.Float64))
    se_f = se.frame
    se_f = se_f.select(pl.col("p").cast(pl.Utf8), pl.col("n").cast(pl.Utf8), pl.col("d").cast(pl.Utf8),
                       pl.col("value").cast(pl.Float64).alias("se"))
    out = pl.concat(starts)
    if dt is not None:
        out = out.join(dt.select(pl.col("d").cast(pl.Utf8), pl.col("t").cast(pl.Utf8)), on=["d", "t"], how="inner")
    out = (out
           .join(pn.select(pl.col("p").cast(pl.Utf8), pl.col("n").cast(pl.Utf8)), on="p", how="inner")
           .join(se_f, on=["p", "n", "d"], how="inner")
           .join(cn_u, on="n", how="inner")
           .join(content, on="c", how="inner")
           .join(us, on="p", how="left")
           .join(rpw, on=["d", "t"], how="left")
           .with_columns(pl.col("us").fill_null(1.0), pl.col("rpw").fill_null(1.0))
           .filter((pl.col("content") != 0.0) & (pl.col("value").abs() > 0.0)))
    if out.height == 0:
        return empty
    return out.select(
        pl.col("c"),
        cast_dim(pl.col("n"), None, "e").alias("attr_node"),
        pl.col("d").cast(empty.schema["period"]).alias("period"),
        cast_dim(pl.col("t"), None, "t").alias("t"),
        (pl.col("content") * pl.col("value") * pl.col("se") * pl.col("us") * pl.col("rpw")).alias("contribution"))


__all__ = ["commodity_node_draw", "empty_draw", "param_frame", "set_frame"]
