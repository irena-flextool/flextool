"""``fixed_flow_share`` of a unit's outputs and inputs in the data of the model.

The flows with a share keep these shares of their sum (``model/core/_flows._eq_fixed_flow_share``).  So the limits of the unit, which are for the
sum, count times the share D_k at each node k, and a limit given at one of the nodes or at all of them is the same.  Where the nodes have different
ones, the tightest limit of the sum counts, at every node:

* the arc's capacity: ``max_share_of_capacity`` / ``input_share_max`` become D_k · min(1, min_j given_j / D_j), and with them the ramp limits
  (:func:`share_limits`);
* ``max_share`` of a reserve: D_k · the smallest at the nodes where the unit can hold it (:func:`reserve_share`);
* ``min_share_of_min_load`` and ``input_share_min``: D_k · the largest given (:func:`minimum_shares`).  Where all outputs have a share the floor of each is
  D_k of the minimum load, which the shares give it anyway: the ramp limits of a unit that starts read it;
* a profile at one node, or at several: a profile D_k · profile at every node with a share (:func:`apply_fixed_flow_shares`).  One with a fee stays
  at its own node: the fee is for each MWh there;
* a ramp limit at one node, or at several: the smallest speed, at every node with a share (:func:`_share_ramps`).

``inertia_constant`` is of the unit too: given at one node or at all (the same value), it is at every node with a share (:func:`_share_inertia`).  There a unit
with units online has D_k of its inertia (:func:`inertia_of_units_online`), and one without them its constant times the flow.

The model writes each limit once, at the node with the largest share and divided by it (``model/_fixed_shares``): the numbers here, at each node, are for the
readers that need the limit of a node, and D_k · profile can be far below ``small_number_threshold``."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.input._axis_enums import frame_of, keys_utf8
from flextool.engine.input._param_shapes import _run_memo
from flextool.engine.preprocess.params._projection import remap_capacity_coef
from flextool.input_derivation._fixed_flow_share import PARAMETER, SIDES, profile_name, shares_in_use

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

_ARC = ["p", "source", "sink"]
#: The node column of an arc on each side.
_NODE = {"output": "sink", "input": "source"}


def _explicit(source: "InputSource", side: str, parameter: str) -> pl.DataFrame:
    """``(p, n, value)`` (Utf8) of the explicit values of *parameter* on the *side*."""
    try:
        frame = (getattr(source, "parameter_explicit", None) or source.parameter)(SIDES[side], parameter)
    except KeyError:
        frame = None
    if frame is None or frame.height == 0:
        return pl.DataFrame(schema={"p": pl.Utf8, "n": pl.Utf8, "value": pl.Float64})
    return frame.select(p=pl.col("unit").cast(pl.Utf8), n=pl.col("node").cast(pl.Utf8), value=pl.col("value").cast(pl.Float64)).drop_nulls()


def fixed_flow_shares(source: "InputSource") -> pl.DataFrame:
    """``(p, side, n, share)`` (Utf8 keys): the shares in use of the units that split a flow, the *side* ``output`` or ``input``."""
    def read() -> pl.DataFrame:
        rows = []
        for side in SIDES:
            given: dict[str, dict[str, float]] = {}
            for unit, node, share in _explicit(source, side, PARAMETER).iter_rows():
                given.setdefault(unit, {})[node] = share
            rows += [(unit, side, node, share) for unit, shares in sorted(shares_in_use(given).items()) for node, share in shares.items()]
        return pl.DataFrame(rows, schema={"p": pl.Utf8, "side": pl.Utf8, "n": pl.Utf8, "share": pl.Float64}, orient="row")
    return _run_memo(source, ("fixed_flow_shares",), read)


def _of_side(source: "InputSource", node_col: str) -> pl.DataFrame:
    """``(__p, __n, __share)`` of the side whose arcs have their node in *node_col* (``sink``: outputs, ``source``: inputs)."""
    side = next(s for s, col in _NODE.items() if col == node_col)
    return fixed_flow_shares(source).filter(pl.col("side") == side).select(__p="p", __n="n", __share="share")


def _combined(frame: pl.DataFrame, shares: pl.DataFrame, node_col: str, value_col: str, of_sum: pl.Expr) -> pl.DataFrame:
    """*frame* ``(p, <node_col>, <value_col>)`` with ``__share`` · *of_sum* at the nodes with a share, and a row at each such node.  *of_sum*, the limit of the sum
    of the flows, is an aggregate over the nodes of a unit (``value_col``, null where a node has none, and ``__share``)."""
    keys = [pl.col("p").cast(pl.Utf8).alias("__p"), pl.col(node_col).cast(pl.Utf8).alias("__n")]
    given = frame.with_columns(keys)
    split = (shares.join(given.select("__p", "__n", value_col), on=["__p", "__n"], how="left", maintain_order="left").with_columns(__of_sum=of_sum.over("__p"))
             .select(pl.col("__p").cast(frame.schema["p"]).alias("p"), pl.col("__n").cast(frame.schema[node_col]).alias(node_col),
                     (pl.col("__share") * pl.col("__of_sum")).alias(value_col)))
    return pl.concat([given.join(shares, on=["__p", "__n"], how="anti", maintain_order="left").select(frame.columns), split.select(frame.columns)], how="vertical_relaxed")


def share_limits(source: "InputSource", frame: "pl.DataFrame | pl.LazyFrame", side: str, node_col: str, value_col: str) -> "pl.DataFrame | pl.LazyFrame":
    """*frame* ``(p, <node_col>, <value_col>)``, the ``input_share_max`` (*side* ``source``) or ``max_share_of_capacity`` (``sink``) of the units, as the
    model limits the arcs: ``_projection.remap_capacity_coef``, and D_k · min(1, min_j given_j / D_j) at a node with a share.  The same type (lazy or not) as *frame*."""
    out = remap_capacity_coef(source, frame, side, node_col, value_col)
    shares = _of_side(source, side)
    if shares.height == 0:
        return out
    eager = out.collect() if isinstance(out, pl.LazyFrame) else out
    tightest = (pl.col(value_col) / pl.when(pl.col("__share") > 0.0).then(pl.col("__share"))).min()
    eager = _combined(eager, shares, node_col, value_col, pl.min_horizontal(tightest, pl.lit(1.0)))
    return eager.lazy() if isinstance(out, pl.LazyFrame) else eager


def minimum_shares(source: "InputSource", param: "Param | None", node_col: str) -> "Param | None":
    """*param* ``(p, <node_col>)``, ``min_share_of_min_load`` or ``input_share_min``: D_k · the largest at the nodes with a share.  Of a unit whose outputs all have a share (those
    with ``conversion_flow_coeff`` 0 do not count) the floor of each is the share itself."""
    shares = _of_side(source, node_col)
    if shares.height == 0:
        return param
    whole: list[str] = []
    if node_col == "sink":
        free = _explicit(source, "output", "conversion_flow_coeff").filter(pl.col("value") == 0.0).select("p", "n")
        outputs = (source.entities(SIDES["output"]).select(p=pl.col("unit").cast(pl.Utf8), n=pl.col("node").cast(pl.Utf8))
                   .join(free, on=["p", "n"], how="anti"))
        beside = outputs.join(shares, left_on=["p", "n"], right_on=["__p", "__n"], how="anti")["p"].unique()
        whole = [p for p in shares["__p"].unique().sort() if p not in set(beside)]
    frame = (pl.DataFrame(schema={"p": pl.Utf8, node_col: pl.Utf8, "value": pl.Float64}) if param is None
             else param.frame.lazy().collect().with_columns(pl.col("value").cast(pl.Float64)))
    of_sum = pl.when(pl.col("__p").is_in(whole)).then(1.0).otherwise(pl.when(pl.col("__share") > 0.0).then("value").max())
    out = _combined(frame, shares, node_col, "value", of_sum).drop_nulls("value")
    return Param(("p", node_col), out.lazy()) if out.height > 0 else None


def reserve_share(source: "InputSource", max_share: "Param | None") -> "Param | None":
    """*max_share* ``(p, r, ud, n)`` of the reserve links: the smallest at the nodes with a share of one side where the unit has the link, times the share of the
    node.  At an input the capacity factor of the row has the share already (``_reserve._input_capacity_factor``), but for one with ``conversion_flow_coeff``
    0, which has no capacity."""
    shares = fixed_flow_shares(source)
    if max_share is None or shares.height == 0:
        return max_share
    of_node = shares.sort("side", descending=True).unique(["p", "n"], keep="first", maintain_order=True).rename({"p": "__p", "n": "__n", "share": "__share"})
    free = _explicit(source, "input", "conversion_flow_coeff").filter(pl.col("value") == 0.0).select(__p="p", __n="n", __free=True)
    frame = max_share.frame.lazy().collect()
    smallest = pl.when(pl.col("__share") > 0.0).then("value").min().over("p", "r", "ud", "side")
    times = pl.when((pl.col("side") == "input") & pl.col("__free").is_null()).then(1.0).otherwise("__share")
    out = (frame.with_columns(__p=pl.col("p").cast(pl.Utf8), __n=pl.col("n").cast(pl.Utf8)).join(of_node, on=["__p", "__n"], how="left", maintain_order="left")
           .join(free, on=["__p", "__n"], how="left", maintain_order="left")
           .with_columns(value=pl.when(pl.col("side").is_null()).then("value").otherwise(pl.coalesce(smallest, "value") * times)))
    return Param(max_share.dims, out.select(frame.columns).lazy())


def apply_fixed_flow_shares(flex_data, source: "InputSource") -> None:
    """``p_arc_fixed_flow_share`` ``(p, source, sink)`` of the arcs with a share, and the profiles of these arcs, each D_k · profile under a name of its own
    (``profile_with_share``)."""
    shares = fixed_flow_shares(source)
    flex_data.p_arc_fixed_flow_share = flex_data.profile_with_share = None
    pss = getattr(flex_data, "process_source_sink", None)
    if shares.height == 0 or pss is None or pss.height == 0:
        return
    arcs = keys_utf8(pss.select(_ARC), _ARC).with_columns(
        side=pl.when(pl.col("source") == pl.col("p")).then(pl.lit("output")).when(pl.col("sink") == pl.col("p")).then(pl.lit("input")),
        n=pl.when(pl.col("source") == pl.col("p")).then("sink").otherwise("source"))
    arcs = arcs.join(shares, on=["p", "side", "n"], how="inner").sort(_ARC).select(*_ARC, "side", "share")
    if arcs.height == 0:
        return
    flex_data.p_arc_fixed_flow_share = Param(tuple(_ARC), arcs.select(*(pl.col(c).cast(pss.schema[c]) for c in _ARC), value="share"))
    _share_profiles(flex_data, source, arcs)
    _share_ramps(flex_data, arcs)
    _share_inertia(flex_data, arcs)


def _share_inertia(flex_data, arcs: pl.DataFrame) -> None:
    """``inertia_constant`` of the *arcs* ``(p, source, sink, side, share)`` at all nodes with a share above 0 of the unit's side."""
    for side, node_col in _NODE.items():
        field, set_field = f"p_process_{node_col}_inertia_constant", f"process_{node_col}_inertia"
        constant = getattr(flex_data, field)
        if constant is None:
            continue
        frame = constant.frame.lazy().collect()
        nodes = arcs.filter((pl.col("side") == side) & (pl.col("share") > 0.0)).select("p", node_col)
        utf8 = keys_utf8(frame, ["p", node_col])
        given = utf8.join(arcs.filter(pl.col("side") == side).select("p", node_col), on=["p", node_col], how="semi").group_by("p").agg(pl.col("value").max())
        more = nodes.join(given, on="p", how="inner").join(utf8, on=["p", node_col], how="anti").sort("p", node_col)
        if more.height == 0:
            continue
        setattr(flex_data, field, Param(constant.dims, pl.concat([frame, more.select(pl.col(c).cast(t) for c, t in frame.schema.items())]).lazy()))
        nodes_with = getattr(flex_data, set_field)
        if nodes_with is not None:
            setattr(flex_data, set_field, pl.concat([nodes_with, more.select(pl.col(c).cast(t) for c, t in nodes_with.schema.items())]).unique(maintain_order=True))


def inertia_of_units_online(flex_data, side: str) -> "Param | None":
    """``inertia_constant`` ``(p, <side>)`` (``source`` or ``sink``) of a unit size online: at a node with a share, that share of it."""
    constant, shares = getattr(flex_data, f"p_process_{side}_inertia_constant"), getattr(flex_data, "p_arc_fixed_flow_share", None)
    if constant is None or shares is None:
        return constant
    other = "source" if side == "sink" else "sink"
    of_node = keys_utf8(shares.frame, _ARC).filter(pl.col(other) == pl.col("p")).select(__p="p", __n=side, __share="value")
    frame = constant.frame.lazy().collect()
    out = (frame.with_columns(__p=pl.col("p").cast(pl.Utf8), __n=pl.col(side).cast(pl.Utf8)).join(of_node, on=["__p", "__n"], how="left", maintain_order="left")
           .with_columns(value=pl.col("value") * pl.col("__share").fill_null(1.0)))
    return Param(constant.dims, out.select(frame.columns).lazy())


def _share_ramps(flex_data, arcs: pl.DataFrame) -> None:
    """The ramp limits of the *arcs* ``(p, source, sink, side, share)``: each at all nodes with a share above 0 of the unit's side, with the smallest speed given there."""
    arcs = arcs.filter(pl.col("share") > 0.0)
    for side, node_col in _NODE.items():
        for direction in ("up", "down"):
            field, speed_field = f"process_source_sink_ramp_limit_{node_col}_{direction}", f"p_ramp_speed_{direction}_{node_col}"
            limited, speed = getattr(flex_data, field), getattr(flex_data, speed_field)
            if limited is None or limited.height == 0 or speed is None:
                continue
            of_side = arcs.filter(pl.col("side") == side).select(_ARC)
            frame = speed.frame.lazy().collect()
            given = (keys_utf8(limited.select(_ARC), _ARC).join(of_side, on=_ARC, how="semi")
                     .join(keys_utf8(frame, ["p", node_col]), on=["p", node_col], how="inner").group_by("p").agg(pl.col("value").min()))
            if given.height == 0:
                continue
            every = of_side.join(given, on="p", how="inner").sort(_ARC)
            setattr(flex_data, field, pl.concat([limited, every.select(pl.col(c).cast(limited.schema[c]) for c in limited.columns)]).unique(maintain_order=True))
            new = every.select(pl.col("p").cast(frame.schema["p"]), pl.col(node_col).cast(frame.schema[node_col]), pl.col("value").cast(frame.schema["value"]))
            setattr(flex_data, speed_field, Param(speed.dims, pl.concat([frame.join(new, on=["p", node_col], how="anti", maintain_order="left"), new.select(frame.columns)]).lazy()))


def _share_profiles(flex_data, source: "InputSource", arcs: pl.DataFrame) -> None:
    """The profiles of the *arcs* ``(p, source, sink, side, share)`` (module docstring) in every field that has them."""
    taken = set(source.entities("profile")["name"].cast(pl.Utf8)) if flex_data.p_profile_value is not None else set()
    names: dict[tuple[str, float], str] = {}

    def named(rows: pl.DataFrame) -> pl.DataFrame:
        """*rows* with ``share``, their profile ``f`` by its name times the share."""
        pairs = rows.select("f", "share").rows()
        for pair in pairs:
            names.setdefault(pair, profile_name(*pair, taken))
        return rows.with_columns(f=pl.Series([names[pair] for pair in pairs], dtype=pl.Utf8))

    keys = [*_ARC, "f"]
    priced = frame_of(flex_data.process_profile_priced)
    own = pl.DataFrame(schema=dict.fromkeys(keys, pl.Utf8)) if priced is None else keys_utf8(priced.select(keys), keys)
    for field in ("process_profile_upper", "process_profile_lower", "process_profile_fixed"):
        rows = frame_of(getattr(flex_data, field))
        if rows is None or rows.height == 0:
            continue
        given = keys_utf8(rows.select(keys), keys)
        with_share = given.join(arcs, on=_ARC, how="inner")
        if with_share.height == 0:
            continue
        with_fee = with_share.join(own, on=keys, how="semi")
        everywhere = with_share.join(own, on=keys, how="anti").select("p", "side", "f").unique().join(arcs, on=["p", "side"], how="inner")
        split = named(pl.concat([with_fee.select(*keys, "share"), everywhere.select(*keys, "share")])).select(keys).unique()
        out = pl.concat([given.join(arcs, on=_ARC, how="anti"), split]).sort(keys)
        setattr(flex_data, field, out.select(pl.col(c).cast(rows.schema[c]) for c in rows.columns))
    for field in ("process_profile_priced", *(f"p_process_profile_fee_{side}{q}" for side in ("above", "below") for q in ("", "_quantity"))):
        value = getattr(flex_data, field)
        rows = frame_of(value)
        if rows is None or rows.height == 0:
            continue
        utf8 = rows.with_columns(pl.col(c).cast(pl.Utf8) for c in keys).join(arcs.select(*_ARC, "share"), on=_ARC, how="left", maintain_order="left")
        out = pl.concat([utf8.filter(pl.col("share").is_null()), named(utf8.filter(pl.col("share").is_not_null()))])
        out = out.select(pl.col(c).cast(rows.schema[c]) for c in rows.columns)
        out = out.sort([c for c in out.columns if c not in ("value", "method")])
        setattr(flex_data, field, Param(value.dims, out, name=value.name) if isinstance(value, Param) else out)
    if not names:
        return
    given_as = pl.DataFrame([(name, f, share) for (f, share), name in sorted(names.items())],
                            schema={"f": pl.Utf8, "profile": pl.Utf8, "__share": pl.Float64}, orient="row")
    flex_data.profile_with_share = given_as.select("f", "profile")
    values = flex_data.p_profile_value.frame.lazy().collect()
    times = (values.with_columns(profile=pl.col("f").cast(pl.Utf8)).drop("f").join(given_as, on="profile", how="inner")
             .with_columns(pl.col("f").cast(values.schema["f"]), value=pl.col("value") * pl.col("__share")).select(values.columns))
    flex_data.p_profile_value = Param(flex_data.p_profile_value.dims, pl.concat([values, times]).sort("f", "d", "t"), name=flex_data.p_profile_value.name)
