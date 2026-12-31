"""How much of a plant, a connection or a storage fails at once (``large_failure_method``).

The large-failure requirement (``_reserve``: ``reserveBalance_{up,down}_n_1_eq`` and its shortfall scale), the reserve report
(``engine/output/_reserve_report``) and the N-1 security of a DC power-flow network (``_n_1_injection``) count the failure with these rules.
For a failing process f with the flow x = Σ flow · ratio at the nodes of the group, ``own`` = Σ reserve · reliability that it holds itself for
the requirement and X = the largest x + own of one full subunit, what fails takes away, its own reserve included::

    whole_flow                 F = x + own                                 every process without a row in process_reserve_failure_method
    equal_subunit_share,
    equal_circuit_share        F = (x + own) / n                           n = max(1, a · N), the subunits (circuits) in service
    full_subunit_always        F = X · min(1, a · N)                       data, also for a plant that stands still
    full_subunit_when_online   F = X · min(1, a · N) · z                   z = 1 where a subunit is online
    exact_subunit              F = min(x + own, X)                         with a binary of its own

    N = the subunits there before the solve decides (p_process_existing_count), a = availability, in n at most 1      (_line_capacity.units_in_service);
        of a line or link in whole units that the solve can retire, in n the fewest that it can leave (:func:`_units`)

A subunit is one unit of ``virtual_unitsize``; of a connection it is a circuit, of a built-in storage one of its ``number_of_existing_storages``.
On the coarse step of a coarse process, whose flow is one mean, ``availability`` is its mean too, as in its capacity rows.

**Which method a solve counts with** (:func:`methods_in_use`).  *full_subunit_when_online* needs integer units online: with linear start-ups, without
start-ups, and where the solve relaxes or leaves out integers it works as *full_subunit_always*, and for a delayed unit whose input can fail while none is
online (:func:`_draws_before_online`).  So does *exact_subunit* where the solve
relaxes integers.

**Equal shares** (:func:`failing_share`).  N holds the investments and retirements of earlier solves, not those of this one: the plant then fails as
the subunits that it has before the solve, and a new plant as a whole.  Nor does it hold what a life extension decided in this solve keeps: such
a unit or storage fails as a new one from the end of its lifetime.  A line or link then has the number of circuits that it had
(``former_count``), as in the N-1 rows, also where this solve builds again what is gone.  The outages of an N-1
secure DC power-flow network lose the same share: a line with one circuit in service fails whole there and here, which can split the network.

**A full subunit** (:func:`full_subunit`).  Where a · N < 1 less than one is available.  The inputs of a unit with a min_load_efficiency can be more than
that share: subunits online that are not available draw their section all the same (:func:`_with_draw`).

*full_subunit_always* with capacity that the solve decides: the subunits in service k are a variable, and X · min(1, a · k) is concave in k, so no
linear row gives it.  Where a subunit is certain (a · N ≥ 1 and the solve can retire nothing) F is X.  Elsewhere the plant fails whole,
x + own: 0 for a plant that is not built, and never below the loss of one subunit.

*full_subunit_when_online*: v_any_subunit_online ≥ units online / the most that can be online.  No more than the units built are online, so a plant
that is not built asks for nothing.  Where at most one can be online the online variable itself is z.

**exact_subunit** (:func:`exact_subunit`) has a binary z, "one subunit is full"::

    v_reserve_failure ≥ x + own − (T − X) · z                           T = the most x + own of the subunits built before the solve
    v_reserve_failure ≥ X · z                                           so it is min(x + own, X)

z = 0: all of the plant's output is one subunit's, which holds all of its reserve; z = 1: one subunit is full, and the first row asks for no more
than X.  The result is exact for every T that is large enough, also with an n that is no whole number.  T is n · X, but larger for a
consumer with a min_load_efficiency: it draws slope · output + section · units online, and ``availability`` limits the output, not the units
online, so x can be above n · X by section · (N − n).  More can only come from capacity that the same solve builds: it fails with the
subunit, the safe side.  No row limits x: the variable for the loss is free upwards, and the shortfall covers it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool import run_warnings
from flextool.engine.input._axis_enums import keys_utf8, utf8_select
from flextool.engine.input._param_shapes import promote_param_to_dt
from flextool.engine.model._common import _availability_factor, _connection_procs, _has_rows, _var_view
from flextool.engine.preprocess._reserve_methods import EQUAL_SHARE_METHODS, EXACT_SUBUNIT, FULL_SUBUNIT_ALWAYS, FULL_SUBUNIT_WHEN_ONLINE
from flextool.engine.preprocess.flex_data._line_capacity import ONE_UNIT, TOO_MANY_UNITS, fewest_units, line_capacity, units_in_service

if TYPE_CHECKING:
    from flextool.engine.model.core._context import _Build

_ARC = ["p", "source", "sink"]
_PDT = ["p", "d", "t"]
_ROW = ["r", "ud", "g", "p_fail"]
#: The rule of the equal-share methods in :func:`methods_in_use`.
EQUAL_SHARE = "equal_share"
#: Note W-0115 (many yes/no variables of *exact_subunit*) in a solve with more hours than this.
MANY_HOURS = 72.0


def methods_in_use(d) -> "dict[str, list[str]]":
    """``{EQUAL_SHARE or a method: its processes}`` as this solve counts them (module docstring); the processes that fail whole are not in it."""
    frame = getattr(d, "process_reserve_failure_method", None)
    if not _has_rows(frame):
        return {}
    relaxed = bool(getattr(d, "relax_integrality", False))
    integer = getattr(d, "process_online_integer", None)
    whole = set(integer["p"].cast(pl.Utf8).to_list()) - _draws_before_online(d) if _has_rows(integer) and not relaxed else set()
    out: dict[str, list[str]] = {}
    for p, method in frame.select(pl.col("p", "method").cast(pl.Utf8)).sort("p").iter_rows():
        if method in EQUAL_SHARE_METHODS:
            method = EQUAL_SHARE
        elif method == FULL_SUBUNIT_WHEN_ONLINE and p not in whole or method == EXACT_SUBUNIT and relaxed:
            method = FULL_SUBUNIT_ALWAYS
        out.setdefault(method, []).append(p)
    return out


def _draws_before_online(d) -> set[str]:
    """The units with a delay that can draw power without a unit online at an input with a downward ratio.  The units online go with the output, which
    comes later; only at an input where the unit holds downward reserve they limit the draw too (maxInputFlow_online)."""
    delayed = utf8_select(getattr(d, "process_delayed", None), ("p",))
    ratios = utf8_select(getattr(d, "process_reserve_upDown_node_large_failure_ratio", None), ("p", "ud", "n"))
    if delayed is None or ratios is None:
        return set()
    found = ratios.filter(pl.col("ud") == "down").join(delayed, on="p", how="semi")
    if (held := utf8_select(getattr(d, "process_reserve_upDown_node_active", None), ("p", "ud", "n"))) is not None:
        found = found.join(held, on=["p", "ud", "n"], how="anti")
    return set(found["p"])


def has_caps(d) -> bool:
    """Some process loses at most a full subunit in this solve (:func:`full_subunit`, :func:`exact_subunit`)."""
    return bool(methods_in_use(d).keys() - {EQUAL_SHARE})


def _units(d, *methods: str) -> "pl.LazyFrame | None":
    """``units_in_service`` ``(p, d, t, built, available, value)`` of the processes of *methods* (:func:`methods_in_use`); None without rows.

    Of a line or link in whole units that this solve decides on: the fewest circuits or poles that it can leave, at least 1, as in the N-1 outages
    (``flex_data/_n_1_security``).  The loss of one of more is a smaller share, so the requirement holds for every number that the solve keeps."""
    use = methods_in_use(d)
    members = [p for method in methods for p in use.get(method, ())]
    units = units_in_service(d, pl.DataFrame({"p": members}, schema={"p": pl.Utf8})) if members else None
    fewest = None if units is None or getattr(d, "process_whole_units", None) is None else fewest_units(d, set(members))
    if fewest is None:
        return units
    left = pl.min_horizontal("built", pl.max_horizontal("left", pl.lit(1.0)))
    return (units.join(fewest.lazy(), on=["p", "d"], how="left")
            .with_columns(value=pl.when(pl.col("left").is_null()).then(pl.col("value")).otherwise(left * pl.col("available").clip(upper_bound=1.0))).drop("left"))


def failing_share(d) -> "Param | None":
    """``1 / n[p,d,t]`` (module docstring) of the processes that lose an equal share, only where n > 1; None when there are none."""
    units = _units(d, EQUAL_SHARE)
    if units is None:
        return None
    frame = units.filter(pl.col("value") > ONE_UNIT).select(*_PDT, value=1.0 / pl.col("value")).sort(_PDT).collect()
    return Param(tuple(_PDT), frame) if frame.height > 0 else None


def periods_with_subunits_left(d) -> "pl.DataFrame | None":
    """``(p, d)`` (Utf8 keys): the processes that do not fail whole and can have more than one subunit in some step of the period.  None without any."""
    units = _units(d, EQUAL_SHARE, FULL_SUBUNIT_ALWAYS, FULL_SUBUNIT_WHEN_ONLINE, EXACT_SUBUNIT)
    return None if units is None else units.filter(pl.col("value") > ONE_UNIT).select("p", "d").unique().sort("p", "d").collect()


def full_subunit(d, fail_g: pl.DataFrame, lfr_g: pl.DataFrame, providers: pl.DataFrame, side: str, ratio: Param) -> "pl.DataFrame | None":
    """``(r, ud, g, p_fail, d, t, value, units)`` of the processes that lose a full subunit by data or by their units online: the steps where F does
    not depend on the flow (keys in the dtypes of *fail_g* and the steps); None without rows.

    ``value`` = X · min(1, a · N), MW, of outputs and inputs each their own share (:func:`_with_draw`).  ``units`` null: F = value
    (*full_subunit_always*, where a subunit is certain or the solve decides nothing).  Else F = value · z of *full_subunit_when_online* and
    ``units`` = the most that can be online in the solve, by which N is replaced where the solve decides on the capacity.  Arguments as in
    :func:`_subunit_loss`."""
    use = methods_in_use(d)
    failing = keys_utf8(fail_g, _ROW)["p_fail"].unique().to_list()
    use = {m: sorted(set(use.get(m, ())) & set(failing)) for m in (FULL_SUBUNIT_ALWAYS, FULL_SUBUNIT_WHEN_ONLINE)}
    members = use[FULL_SUBUNIT_ALWAYS] + use[FULL_SUBUNIT_WHEN_ONLINE]
    if not members:
        return None
    cells = pl.DataFrame({"p": members}, schema={"p": pl.Utf8}).join(keys_utf8(d.dt.select("d", "t"), ["d", "t"]), how="cross")
    found = units_in_service(d, cells.select("p").unique())
    counts = cells.clear().with_columns(built=pl.lit(0.0), available=pl.lit(1.0)) if found is None else found.select(*_PDT, "built", "available").collect()
    decided = line_capacity(d, cells.select("p").unique()).select("p", "d", "built", "extended", "shrinks").rename({"built": "invested"})
    cells = (cells.join(counts, on=_PDT, how="left").with_columns(pl.col("built").fill_null(0.0), pl.col("available").fill_null(1.0))
             .join(decided, on=["p", "d"], how="left")
             .with_columns(__online=pl.col("p").is_in(use[FULL_SUBUNIT_WHEN_ONLINE]),
                           __decided=pl.col("invested") | pl.col("extended") | pl.col("shrinks"),
                           __certain=~pl.col("shrinks") & (pl.col("built") * pl.col("available") >= 1.0 - 1e-9)))
    cells = cells.filter(pl.col("__online") | ~pl.col("__decided") | pl.col("__certain"))
    if cells.height == 0:
        return None
    cells = _with_draw(d, cells)
    loss = _subunit_loss(d, cells, fail_g, lfr_g, providers, side, ratio)
    rows = (keys_utf8(fail_g, _ROW).rename({"p_fail": "p"}).unique().join(cells, on="p", how="inner")
            .join(loss.drop("both"), on=["r", "ud", "g", *_PDT], how="left")
            .with_columns(pl.col("outputs", "inputs", "most").fill_null(0.0)))
    # The most units: one number per period, as the capacity.
    most = pl.when(pl.col("__decided")).then(pl.max_horizontal(pl.col("built"), pl.col("most").max().over("p", "d"))).otherwise(pl.col("built"))
    count = pl.when(pl.col("__online")).then(most).otherwise(pl.col("built"))
    rows = rows.with_columns(__count=count).with_columns(
        value=pl.col("outputs") * pl.min_horizontal(1.0, pl.col("__count") * pl.col("available"))
        + pl.col("inputs") * pl.min_horizontal(1.0, pl.col("__count") * pl.col("draws")),
        units=pl.when(pl.col("__online")).then(pl.col("__count")))
    return _on_rows(d, fail_g, rows, ["value", "units"])


def _on_rows(d, fail_g: pl.DataFrame, rows: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """The *columns* of *rows* ``(r, ud, g, p, d, t, …)`` (Utf8 keys) with the keys ``(r, ud, g, p_fail, d, t)`` in the dtypes and order of *fail_g* and
    the steps."""
    keys = [*_ROW, "d", "t"]
    native = fail_g.select(_ROW).unique(maintain_order=True).join(d.dt.select("d", "t"), how="cross")
    return (native.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
            .join(rows.rename({"p": "p_fail"}).select(*(pl.col(k).alias(f"__{k}") for k in keys), *columns),
                  on=[f"__{k}" for k in keys], how="inner", maintain_order="left")
            .select(*keys, *columns))


def exact_subunit(d, fail_g: pl.DataFrame, lfr_g: pl.DataFrame, providers: pl.DataFrame, side: str, ratio: Param) -> "pl.DataFrame | None":
    """``(r, ud, g, p_fail, d, t, full, beside, most, certain)`` of the failing units with *exact_subunit*, where the unit can lose more than one full
    subunit (keys in the dtypes of *fail_g* and the steps); None without rows.

    ``full`` = X, MW: the most x + own of one subunit (:func:`_subunit_loss`), ``beside`` = T − X: the most of the subunits beside a full one,
    ``most`` = X · (1 + the subunits that the solve can build), MW: the most that the rule asks for (its scale), ``certain``: the data
    alone say that one subunit can be full, a lower-limit or fixed profile keeps x at X or more (:func:`_least_output`)::

        T = n · (the outputs of X) + m · (the inputs of X),     m = max(n, N · a_in),  a_in = :func:`_with_draw`
          + (N − n) · (the reserve in X at flows without a limit), which units that are not available hold too"""
    members = sorted(set(methods_in_use(d).get(EXACT_SUBUNIT, ())) & set(keys_utf8(fail_g, _ROW)["p_fail"].to_list()))
    units = units_in_service(d, pl.DataFrame({"p": members}, schema={"p": pl.Utf8})) if members else None
    if units is None:
        return None
    # At an availability above 1 the flow of the subunits is above that of their number.
    n = pl.when(pl.col("value") > ONE_UNIT).then(pl.col("built") * pl.col("available")).otherwise(1.0)
    units = _with_draw(d, units.filter(pl.col("built") > ONE_UNIT).collect()).with_columns(value=n).with_columns(
        drawn=pl.when(pl.col("draws") > pl.col("available")).then(pl.max_horizontal("value", pl.col("built") * pl.col("draws"))).otherwise(pl.col("value")))
    units = units.filter((pl.col("value") > 1.0) | (pl.col("drawn") > 1.0 + 1e-9)).sort(_PDT)
    if units.height == 0:
        return None
    cells = ["r", "ud", "g", *_PDT]
    out = (_subunit_loss(d, units, fail_g, lfr_g, providers, side, ratio).join(units, on=_PDT, how="inner")
           .with_columns(full=pl.col("both"))
           .filter((pl.col("full") > 0.0) & ((pl.col("value") > 1.0) | (pl.col("drawn") > 1.0) & (pl.col("inputs") > 0.0)))
           .with_columns(beside=(pl.col("value") - 1.0) * pl.col("full") + (pl.col("drawn") - pl.col("value")) * pl.col("inputs")
                         + (pl.col("built") - pl.col("value")).clip(lower_bound=0.0) * pl.col("apart"),
                         most=pl.col("full") * (1.0 + (pl.col("most") - pl.col("built")).fill_null(0.0).clip(lower_bound=0.0))))
    least = _least_output(d, _weights(d, lfr_g, fail_g, ratio, "__lost")) if side == "sink" else None
    if least is None:
        out = out.with_columns(certain=pl.lit(False))
    else:
        out = (out.join(least, on=cells, how="left")
               .with_columns(certain=(pl.col("__least") >= pl.col("full") * (1.0 - 1e-9)).fill_null(False)))
    return _on_rows(d, fail_g, out, ["full", "beside", "most", "certain"]) if out.height > 0 else None


def _weights(d, links: pl.DataFrame, fail_g: pl.DataFrame, value: "Param | None", name: str) -> pl.DataFrame:
    """``(p, r, ud, n, g, name)``: *value* ``(p, r, ud, n)`` of those of the *links* ``(p, r, ud, n, g)`` whose process fails in the group."""
    link = ["p", "r", "ud", "n"]
    failing = keys_utf8(fail_g.select(_ROW), _ROW).rename({"p_fail": "p"})
    out = keys_utf8(links.select(*link, "g"), [*link, "g"]).join(failing, on=["r", "ud", "g", "p"], how="semi")
    if value is None:
        return out.head(0).with_columns(pl.lit(0.0).alias(name))
    return out.join(keys_utf8(value.frame.lazy().select(*link, pl.col("value").alias(name)).collect(), link), on=link, how="inner")


def _subunit_loss(d, units: pl.DataFrame, fail_g: pl.DataFrame, lfr_g: pl.DataFrame, providers: pl.DataFrame, side: str, ratio: Param) -> pl.DataFrame:
    """``(r, ud, g, p, d, t, outputs, inputs, both, apart, most)`` (Utf8 keys) at the cells ``(p, d, t)`` of *units*: X = ``both`` = ``outputs`` + ``inputs``, MW,
    the most x + own of one full subunit, by the ends of its arcs, ``apart``: the part of it that is reserve at flows without a limit, and
    ``most``: the subunits that can be online in the solve.

    *fail_g* ``(r, ud, g, p_fail)``, *lfr_g* and *providers* ``(p, r, ud, n, g)`` as in ``_reserve._n_1_failing``.  With *side* (``sink`` for
    up, ``source`` for down) the node of the group that the arc's failing flow is at::

        near_a  = unitsize · max(ratio[n], reliability[n]) · full_a       a ∈ N: side of a = n ∈ g
        other_a = unitsize · reliability[n] · full_a                      a ∈ O: other side of a = n ∈ g
              either = unitsize · reliability[n] · max_share[n] · full_a      a flow that the size of the unit does not limit (conversion_flow_coeff 0)
        X       = Σ_{a ∈ N} near_a + Σ_{a ∈ O} other_a                    a unit
                  max_{a ∈ N} near_a                                      a storage: a subunit charges or discharges, and what it can hold
                                                                          beside a charge is no loss

    full_a = the largest flow of one subunit at node n of the arc (``max_share_of_capacity``; for an input its draw at full load).  The outputs
    of an indirect unit are together at most 1, its inputs at most the full-load draw (:func:`_full_flows`): both are filled up to that from
    the arc that counts most.  Reserve held by an input that takes more is limited per input only (maxInputFlow_online), so it is not
    filled: the inputs then count reliability · full_a each, and the fill adds what a lost flow counts above it.  reliability counts only
    where the process can hold the reserve (``max_share`` above 0).  A weight of max(ratio, reliability) is never too low; it is too high for
    a unit that could hold reserve but holds none, where reliability > ratio.  A flow without a limit is no part of a full subunit: only the reserve
    held there counts, one subunit's share of what reserve_process_* allows, and a ratio on it is an input error
    (validate_large_failure_methods)."""
    link = ["p", "r", "ud", "n"]
    held = _weights(d, providers, fail_g, d.p_process_reserve_upDown_node_reliability, "__held")
    share = getattr(d, "p_process_reserve_upDown_node_max_share", None)
    held = held.head(0).with_columns(__share=pl.lit(0.0)) if share is None else held.join(
        keys_utf8(share.frame.lazy().filter(pl.col("value") > 0.0).select(*link, __share="value").collect(), link), on=link, how="inner")
    near = (_weights(d, lfr_g, fail_g, ratio, "__lost").join(held, on=[*link, "g"], how="full", coalesce=True)
            .with_columns(pl.col("__lost", "__held", "__share").fill_null(0.0))
            .with_columns(__weight=pl.max_horizontal("__lost", "__held")))
    other = "source" if side == "sink" else "sink"
    arcs = _full_flows(d, units, side)
    parts = [near.join(arcs.filter(pl.col("at") == side), on=["p", "n"], how="inner"),
             held.with_columns(__weight=pl.col("__held"), __lost=pl.lit(0.0)).join(arcs.filter(pl.col("at") == other), on=["p", "n"], how="inner")]
    cells = ["r", "ud", "g", "p", "d", "t"]
    if (lost := parts[0].filter(pl.col("__free") & (pl.col("__lost") > 0.0))).height > 0:
        raise ValueError("a full subunit has no part of a flow with conversion_flow_coeff 0, but it has a large_failure_ratio: "
                         f"{lost.select('p', 'n').unique().sort('p', 'n').rows()}")
    # Inputs that can take more to hold reserve: reliability · full each, and the fill of what the lost flow counts above it.
    more = (pl.col("__fill") == "in") & (pl.col("at") == side)
    of_limit = pl.when(pl.col("__free")).then(pl.col("__held") * pl.col("__share")).otherwise(pl.col("__weight"))
    filled = (pl.concat([p.select(*cells, "n", of_limit.alias("__weight"), "__held", "__full", "__free", "__fill", "__part", "__can", *_ARC[1:], "at") for p in parts])
              .with_columns(__each=pl.when(more).then(pl.col("__held") * pl.col("__full")).otherwise(0.0),
                            __rate=pl.when(more).then(pl.col("__weight") - pl.col("__held")).otherwise(pl.col("__weight"))
                            * pl.when(pl.col("__fill") == "").then(pl.col("__full"))
                            .when(pl.col("__part") > 0.0).then(pl.col("__full") / pl.col("__part")).otherwise(0.0))
              .sort(*cells, "__fill", "__rate", *_ARC[1:], "at", descending=[False] * 7 + [True] + [False] * 3)
              .with_columns(__before=pl.col("__part").cum_sum().over(*cells, "__fill") - pl.col("__part"))
              .with_columns(__mw=pl.col("__each") + pl.col("__rate") * pl.when(pl.col("__fill") == "").then(1.0).otherwise(
                  pl.min_horizontal(pl.col("__part"), (1.0 - pl.col("__before")).clip(lower_bound=0.0)))))
    storages = _connection_procs(d)
    storage = pl.col("p").is_in(storages["p"].cast(pl.Utf8).to_list() if _has_rows(storages) else [])
    drawn = pl.col("at") == "source"
    size = keys_utf8(d.p_unitsize.frame.lazy().select("p", pl.col("value").alias("__us")).collect(), ["p"])
    return (filled.group_by(cells, maintain_order=True)
            .agg(outputs=pl.when(storage.first()).then(pl.col("__mw").filter(pl.col("at") == side).max()).otherwise(pl.col("__mw").filter(~drawn).sum()),
                 inputs=pl.when(storage.first()).then(0.0).otherwise(pl.col("__mw").filter(drawn).sum()),
                 apart=pl.col("__mw").filter(pl.col("__free")).sum(), most=pl.col("__can").max())
            .join(size, on="p").with_columns(pl.col("outputs").fill_null(0.0) * pl.col("__us"), pl.col("inputs", "apart") * pl.col("__us"))
            .with_columns(both=pl.col("outputs") + pl.col("inputs")).select(*cells, "outputs", "inputs", "both", "apart", "most"))


def _with_draw(d, units: pl.DataFrame) -> pl.DataFrame:
    """*units* ``(p, d, t, built, available, …)`` (Utf8 keys) with ``draws``: the most that the inputs of the units built can take, per unit built and per
    full-load input of one unit, all of them online while ``availability`` derates the output::

        draws = (slope · availability + section) / (slope + section)     a direct unit with a positive section
                x(availability) of ``_online._fuel_share``               an indirect unit: the limit of its inputs (maxFlow)
                availability                                             the others, and at availability 0 where no unit can be online
                                                                         (:func:`_none_online`)"""
    from flextool.engine.model import _online
    from flextool.engine.model._reserve import _with_section

    rows = _with_section(d, units.lazy().rename({"p": "__p"})).rename({"__p": "p"})
    slope = getattr(d, "p_slope", None)
    rows = (rows.with_columns(__slope=pl.lit(1.0)) if slope is None else
            rows.join(keys_utf8(promote_param_to_dt(slope, d.dt).select(*_PDT, pl.col("value").alias("__slope")), _PDT), on=_PDT, how="left")
            .with_columns(pl.col("__slope").fill_null(1.0)))
    section = pl.col("__sec").fill_null(0.0)
    rows = rows.with_columns(__a=pl.when(section > 0.0).then(
        (pl.col("__slope") * pl.col("available") + section) / (pl.col("__slope") + section)))
    indirect = getattr(d, "process_indirect", None)
    if _has_rows(indirect):
        levels = units.lazy().join(keys_utf8(indirect.lazy().select("p"), ["p"]).unique(), on="p", how="semi")
        online = utf8_select(getattr(d, "process_online", None), ("p",))
        online = pl.DataFrame(schema={"_p": pl.Utf8}) if online is None else online.rename({"p": "_p"}).unique()
        drawn = _online._fuel_share(d, levels.select(_p="p", _d="d", _t="t", __y="available"), online.lazy())
        rows = (rows.join(drawn.select(p="_p", d="_d", t="_t", __x="__x"), on=_PDT, how="left")
                .with_columns(__a=pl.coalesce("__x", "__a")))
    # Rounding of a = availability must not show in the rows.
    above = (pl.col("__a") > pl.col("available") * (1.0 + 1e-9)).fill_null(False)
    out = rows.with_columns(draws=pl.when(above).then(pl.col("__a")).otherwise(pl.col("available"))).select(*units.columns, "draws").sort(_PDT).collect()
    none = _none_online(d) if out.filter((pl.col("available") <= 0.0) & (pl.col("draws") > 0.0)).height > 0 else None
    if none is None:
        return out
    return (out.join(none.with_columns(__none=pl.lit(True)), on=_PDT, how="left", maintain_order="left")
            .with_columns(draws=pl.when(pl.col("__none") & (pl.col("available") <= 0.0)).then(0.0).otherwise(pl.col("draws"))).drop("__none"))


def _none_online(d) -> "pl.DataFrame | None":
    """``(p, d, t)`` (Utf8 keys): the steps whose ``min_load`` leaves no unit online where ``availability`` is 0, because a unit online must produce at least
    that (``_mintime.online_limit_cells``; of a coarse process all fine steps of the coarse step)."""
    from flextool.engine.preprocess.params._mintime import online_limit_cells

    limit = online_limit_cells(d)
    if limit is None:
        return None
    none = limit.filter(pl.col("cap") <= 0.0).select(_PDT)
    if _has_rows(coarse := getattr(d, "process_coarse_step", None)):
        steps = keys_utf8(coarse.select(*_PDT, "b_first"), [*_PDT, "b_first"])
        none = pl.concat([none, steps.join(none.rename({"t": "b_first"}), on=["p", "d", "b_first"], how="semi").select(_PDT)]).unique()
    return none


def _full_flows(d, units: pl.DataFrame, side: str) -> pl.DataFrame:
    """``(p, source, sink, at, n, d, t, __full, __free, __fill, __part, __can)`` of every arc of the processes at the cells ``(p, d, t)`` of *units*, once
    for each end: ``__full`` the largest flow of one unit at the node n of the end *at* (``source`` or ``sink``), per unitsize; ``__can``: the
    units that can be online in the solve (p_flow_upper).  ``__free``: a flow with ``conversion_flow_coeff`` 0, which the size of the unit does not
    limit (its p_flow_upper is max_flow_for_unconstrained_variables): ``__full`` is that of a flow with a limit, by which reserve_process_* counts the
    reserve held there, and it says nothing of the units online.  ``__fill``: the flows that one unit fills together, ``__part`` the part of it that
    ``__full`` takes, together at most 1: ``out``, the outputs of an indirect unit (``maxOutputSum_online``); ``in``, its inputs, whose part is
    ``input_share_max`` of the full-load draw (``conversion_indirect``); "" for the others.  The inputs of a unit with a delay (they arrive at
    several steps), several lines of a part-load curve (it can burn more than the curve asks for) or a negative ``conversion_flow_coeff`` are
    not tied to the full-load draw of one step, and count in full each.  The reverse flow of a one-variable connection is an arc of its own."""
    from flextool.engine.model._common import _indirect_sum_arcs
    from flextool.engine.model._reserve import _back_arcs, _with_full_load_draw

    cells = [*_ARC, "d", "t"]
    mine = units.select("p").unique()
    arcs = keys_utf8(d.process_source_sink.select(_ARC), _ARC).join(mine, on="p", how="semi").join(units.select(_PDT), on="p", how="inner")
    out = arcs.with_columns(value=pl.lit(1.0))
    full, inputs, free = (getattr(d, k, None) for k in ("p_arc_max_cap_coef", "p_indirect_input_cap", "process_source_sink_uncapped"))
    for param, keys in ((full, _ARC), (inputs, cells)):
        if param is not None:
            frame = keys_utf8(param.frame.lazy().select(*keys, pl.col("value").alias("__v")).collect(), keys)
            out = out.join(frame, on=keys, how="left").with_columns(value=pl.col("__v").fill_null(pl.col("value"))).drop("__v")
    upper = keys_utf8(promote_param_to_dt(d.p_flow_upper, d.dt).select(*cells, pl.col("value").alias("__v")), cells).collect()

    def among(frame: "pl.DataFrame | None") -> pl.Expr:
        if not _has_rows(frame):
            return pl.lit(False)
        return pl.struct(_ARC).is_in(keys_utf8(frame.select(_ARC), _ARC).select(pl.struct(_ARC)).to_series().implode())

    out = (out.join(upper, on=cells, how="left").with_columns(__free=among(free))
           .with_columns(__can=pl.when(~pl.col("__free") & (pl.col("value") > 0.0)).then(pl.col("__v") / pl.col("value")).otherwise(0.0)).drop("__v"))
    summed = pl.when(among(_indirect_sum_arcs(d))).then(pl.lit("out")).otherwise(pl.lit(""))
    drawn = _with_full_load_draw(d, out.lazy()).collect().select(out.columns)
    together = _inputs_together(d)
    share = getattr(d, "p_process_source_input_share_max", None)
    part = (pl.DataFrame(schema={"p": pl.Utf8, "source": pl.Utf8, "__part": pl.Float64}) if share is None else
            keys_utf8(share.frame.lazy().select("p", "source", pl.col("value").alias("__part")).collect(), ["p", "source"]))
    ends = [out.with_columns(at=pl.lit("sink"), n=pl.col("sink"), __fill=summed, __part=pl.col("value")),
            drawn.join(part, on=["p", "source"], how="left")
            .with_columns(at=pl.lit("source"), n=pl.col("source"), __fill=pl.when(among(together)).then(pl.lit("in")).otherwise(pl.lit("")),
                          __part=pl.col("__part").fill_null(1.0))]
    ends[1] = ends[1].select(ends[0].columns)
    back = _back_arcs(d)
    if back is not None:
        reverse = out.join(keys_utf8(back.select(_ARC), _ARC), on=_ARC, how="semi")
        ends += [reverse.with_columns(at=pl.lit(at), n=pl.col(node), __fill=pl.lit(""), __part=pl.lit(1.0))
                 for at, node in (("sink", "source"), ("source", "sink"))]
    return pl.concat(ends).rename({"value": "__full"})


def _inputs_together(d) -> "pl.DataFrame | None":
    """``(p, source, sink)`` (Utf8 keys): the inputs that one unit fills together (:func:`_full_flows`)."""
    indirect, flows = getattr(d, "process_indirect", None), getattr(d, "process_input_flows", None)
    if not _has_rows(indirect) or not _has_rows(flows):
        return None
    out = keys_utf8(flows.select(_ARC), _ARC).join(keys_utf8(indirect.select("p"), ["p"]), on="p", how="semi")
    for left_out in ("process_piecewise", "process_delayed"):
        if _has_rows(getattr(d, left_out, None)):
            out = out.join(keys_utf8(getattr(d, left_out).select("p"), ["p"]), on="p", how="anti")
    coeff = getattr(d, "p_process_source_conversion_flow_coeff", None)
    if coeff is None:
        return out
    signs = keys_utf8(coeff.frame.lazy().select("p", "source", "value").collect(), ["p", "source"])
    return (out.join(signs.filter(pl.col("value") < 0.0).select("p"), on="p", how="anti")
            .join(signs.filter(pl.col("value") == 0.0), on=["p", "source"], how="anti"))


def _least_output(d, lost: pl.DataFrame) -> "pl.DataFrame | None":
    """``(r, ud, g, p, d, t, __least)``, MW: the x that a lower-limit or fixed profile asks of the outputs of a unit, over its failing nodes *lost*
    ``(p, r, ud, n, g, __lost)``: Σ ratio · profile · availability · existing capacity.  Only fine units that the solve cannot retire and
    that no fee lets below their profile; None without any."""
    limits = [f.select(*_ARC, "f") for f in (getattr(d, "process_profile_lower", None), getattr(d, "process_profile_fixed", None))
              if _has_rows(f) and "f" in f.columns]
    units, profile, count = getattr(d, "process_unit", None), getattr(d, "p_profile_value", None), getattr(d, "p_process_existing_count", None)
    if not limits or not _has_rows(units) or profile is None or count is None:
        return None
    keys = [*_ARC, "f"]
    arcs = pl.concat([keys_utf8(f, keys) for f in limits]).join(keys_utf8(units.select("p"), ["p"]), on="p", how="semi")
    for frame, name in (("pd_divest_set", "p"), ("cohort_divest_built", "e"), ("processCoarse", "p"), ("p_process_profile_fee_below", "p")):
        rows = getattr(d, frame, None)
        rows = rows.frame.lazy().collect() if isinstance(rows, Param) else rows
        if _has_rows(rows):
            arcs = arcs.join(keys_utf8(rows.select(p=name), ["p"]), on="p", how="anti")
    arcs = arcs.with_columns(n=pl.col("sink")).join(lost, on=["p", "n"], how="inner")
    if arcs.height == 0:
        return None
    member = arcs.select("p").unique()
    rows = (arcs.join(keys_utf8(profile.frame.lazy().select("f", "d", "t", pl.col("value").alias("__profile")).collect(), ["f", "d", "t"]),
                      on="f", how="inner")
            .join(keys_utf8(promote_param_to_dt(count, d.dt).select(*_PDT, pl.col("value").alias("__count")), _PDT).collect(), on=_PDT, how="inner")
            .join(keys_utf8(d.p_unitsize.frame.lazy().select("p", pl.col("value").alias("__us")).collect(), ["p"]), on="p", how="inner"))
    available = pl.lit(1.0)
    if getattr(d, "p_process_availability", None) is not None:
        rows = rows.join(keys_utf8(_availability_factor(d, member).frame.lazy().select(*_PDT, pl.col("value").alias("__av")), _PDT).collect(),
                         on=_PDT, how="left")
        available = pl.col("__av").fill_null(1.0)
    cell = ["r", "ud", "g", *_PDT]
    return (rows.with_columns(__mw=pl.col("__lost") * pl.col("__profile") * available * pl.col("__count") * pl.col("__us"))
            .group_by(*cell, *_ARC[1:]).agg(pl.col("__mw").max())
            .sort(*cell, *_ARC[1:]).group_by(cell, maintain_order=True).agg(__least=pl.col("__mw").sum()))


def exact_subunit_terms(b: "_Build", exact: "pl.DataFrame | None") -> "tuple[dict, dict]":
    """The terms ``{"lhs": …, "rhs": …}`` of the cells *exact* (:func:`exact_subunit`) in the rows reserve_failure_share, (T − X) · z on
    the left, and reserve_failure_full, −X · z on the left; the constant on the right where z is certain to be 1."""
    keys = (*_ROW, "d", "t")
    out: tuple[dict, dict] = ({}, {})
    if exact is None:
        return out
    z = None if b.v_full_unit_fails is None else _var_view(b.v_full_unit_fails, "", {"p": "p_fail"}, to_axis=True)
    for terms, value in zip(out, (pl.col("beside"), -pl.col("full"))):
        coef = {certain: exact.filter(pl.col("certain") == certain).select(*keys, value=value) for certain in (False, True)}
        if z is not None and coef[False].height > 0:
            terms["lhs"] = {"full_unit": z * Param(keys, coef[False])}
        terms["rhs"] = ({"full_unit_certain": Param(keys, coef[True].with_columns(-pl.col("value")))} if coef[True].height > 0
                        else {"zero": 0.0})
    return out


def full_subunit_terms(b: "_Build", full: "pl.DataFrame | None") -> dict:
    """The terms of the cells *full* (:func:`full_subunit`) on the right of the requirement row: X, X · v_any_subunit_online, or X · v_online_integer where
    at most one subunit can be online."""
    if full is None:
        return {}
    keys = (*_ROW, "d", "t")
    several = pl.col("units") > ONE_UNIT
    terms: dict = {}
    for name, rows, column in (("full_subunit", pl.col("units").is_null(), None), ("one_online", ~several, b.v_online_integer),
                               ("any_online", several, b.v_any_subunit_online)):
        coef = full.filter(rows.fill_null(False) & (pl.col("value") > 0.0)).select(*keys, "value")
        if coef.height > 0:
            x = Param(keys, coef)
            terms[name] = x if column is None else _var_view(column, "", {"p": "p_fail"}, to_axis=True) * x
    return terms


def share_of(share: "Param | None", failing: pl.DataFrame, dt: pl.DataFrame, full: "pl.DataFrame | None") -> "Param | None":
    """*share* on every step *dt* of the processes ``p_fail`` of *failing*, 1 where a process fails whole, in their dtypes with the
    dims ``(p_fail, d, t)``, and no row at the steps of *full* (:func:`full_subunit`), where the flow does not count; None when all of them always
    fail whole."""
    keys = ["p_fail", "d", "t"]
    if share is None and full is None:
        return None
    rows = failing.select("p_fail").unique(maintain_order=True).join(dt.select("d", "t"), how="cross")
    if full is not None:
        rows = rows.join(full.select(keys).unique(), on=keys, how="anti", maintain_order="left")
    if share is None:
        return Param(tuple(keys), rows.with_columns(value=pl.lit(1.0)))
    utf = rows.with_columns(pl.col(k).cast(pl.Utf8).alias(f"__{k}") for k in keys)
    out = utf.join(share.frame.lazy().collect().rename({"p": "__p_fail", "d": "__d", "t": "__t"}), on=["__p_fail", "__d", "__t"],
                   how="left", maintain_order="left").select(*rows.columns, "value")
    if full is None and out["value"].null_count() == out.height:
        return None
    return Param(tuple(keys), out.with_columns(pl.col("value").fill_null(1.0)))


def note_methods(b: "_Build", failing: dict) -> None:
    """The notes and the warning on the methods of the units with a requirement row (*failing*: ``_reserve._n_1_failing``), once the variables are there.

    W-0114: those whose method works as *full_subunit_always* in this solve.  W-0115: those with yes/no variables of *exact_subunit*, in a solve of more than
    :data:`MANY_HOURS` (:func:`_hours`).  W-0116: those with *full_subunit_when_online* of which more than ``TOO_MANY_UNITS`` subunits can be online: one of
    them is then less of that most than the solver tells from 0, so the yes/no variable can stay 0 while it is online."""
    d = b.d
    there = {p for part in failing.values() for p in part["fail_g"]["p_fail"].cast(pl.Utf8).to_list()}
    chosen = dict(d.process_reserve_failure_method.select(pl.col("p", "method").cast(pl.Utf8)).iter_rows()) if _has_rows(
        getattr(d, "process_reserve_failure_method", None)) else {}
    always = {p: chosen[p] for p in methods_in_use(d).get(FULL_SUBUNIT_ALWAYS, ()) if p in there and chosen[p] != FULL_SUBUNIT_ALWAYS}
    if always:
        run_warnings.note("W-0114", sorted(always), per_run=True, details=always)
    if b.v_full_unit_fails is not None and _hours(d) > MANY_HOURS:
        binaries = b.v_full_unit_fails.frame["p"].cast(pl.Utf8)
        run_warnings.note("W-0115", sorted(binaries.unique()), per_run=True, count=binaries.len())
    many: dict[str, float] = {}
    for part in failing.values():
        if part["full"] is not None:
            for p, most in part["full"].filter(pl.col("units") > TOO_MANY_UNITS).group_by(pl.col("p_fail").cast(pl.Utf8)).agg(pl.col("units").max()).iter_rows():
                many[p] = max(most, many.get(p, 0.0))
    if many:
        run_warnings.warn("W-0116", sorted(many), per_run=True, details={p: f"up to {most:.3g} subunits" for p, most in many.items()})


def _hours(d) -> float:
    """The hours of the solve: of the steps that several branches of a period have, one."""
    steps = keys_utf8(d.dt.select("d", "t"), ["d", "t"])
    if (branches := utf8_select(getattr(d, "period_branch_full", None), ("d", "b"))) is not None:
        anchor = branches.filter(pl.col("b") != pl.col("d")).unique("b").rename({"d": "__anchor", "b": "d"})
        steps = steps.join(anchor, on="d", how="left").with_columns(__anchor=pl.coalesce("__anchor", "d"))
    else:
        steps = steps.with_columns(__anchor=pl.col("d"))
    if d.p_step_duration is None:
        return float(steps.unique(["__anchor", "t"]).height)
    length = keys_utf8(d.p_step_duration.frame.lazy().select("d", "t", "value").collect(), ["d", "t"])
    return float(steps.join(length, on=["d", "t"]).group_by("__anchor", "t").agg(pl.col("value").max())["value"].sum())
