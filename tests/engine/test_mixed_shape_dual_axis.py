"""Mixed period/time Map shapes within one parameter (spec fix_map_reading.md).

Builds a real Spine DB in ``tmp_path`` per case and exercises
:class:`SpineDbReader` per-row period/time placement (§3.1),
``parameter_shape_info`` / ``parameter_shape_variants`` (§3.2) and the
resolver's per-variant allow-list check (§3.3).

Every case is parametrised over **row order × reader mode** — "without
enums" (unit-test setup, label-only classification) and "with enums"
(production path: ``axis_enums`` + ``contract`` + ``scenario`` so
silent-label value-domain classification + scenario trim are active).

Implements the 13 cases of spec §4.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import polars as pl
import pytest

from flextool.engine import SpineDbReader
from flextool.engine.input._axis_enums import (
    reset_global_axis_enums,
    set_global_axis_enums,
)
from flextool.engine.input._limit_coverage import PeriodNeed, require_period_coverage_time
from flextool.engine.input._param_shapes import (
    PARAM_ALLOWED_SHAPES,
    Shape,
    broadcast_to_period_time,
    resolve_param_shape,
)
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.spinedb_backend._axis_enums import FlexDataIntegrityError
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import shipped_definition_default
from tests.db_utils import add_class

PERIODS = ["p2025", "p2030"]
TIMESTEPS = ["t01", "t02"]

ORDERS = ["as_is", "reversed"]
MODES = ["no_enums", "with_enums"]


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _m(keys, values, index_name=None):
    """Build a spinedb_api Map with an optional explicit index_name."""
    from spinedb_api.parameter_value import Map
    if index_name is None:
        return Map(list(keys), list(values))
    return Map(list(keys), list(values), index_name=index_name)


def _ts(stamps, values):
    """Build a spinedb_api TimeSeries (variable-resolution)."""
    from spinedb_api.parameter_value import TimeSeriesVariableResolution
    return TimeSeriesVariableResolution(list(stamps), list(values), False, False)


def _build_db(
    path: Path,
    class_name: str,
    param: str,
    rows: list[tuple[str, object]],
    *,
    order: str = "as_is",
) -> str:
    """Build a one-class / one-parameter Spine DB; return the sqlite URL."""
    return _build_db_of(path, [(class_name, param)], rows, order=order)


def _build_db_of(path: Path, keys: list[tuple[str, str]], rows: list[tuple[str, object]], *,
                 order: str = "as_is") -> str:
    """Build a Spine DB in which every (class, parameter) of ``keys`` has the values ``rows`` (each class with a
    single name dimension); return the sqlite URL."""
    from spinedb_api.parameter_value import to_database

    if order == "reversed":
        rows = list(reversed(rows))
    url = f"sqlite:///{path}"
    with open_database_mapping(url, create=True) as db:
        db.add_scenario(name="s")
        db.add_scenario_alternative(
            scenario_name="s", alternative_name="Base", rank=1,
        )
        add_class(db, "model")
        for class_name in dict.fromkeys(c for c, _p in keys):
            add_class(db, class_name)
            for ent, _v in rows:
                _add_active(db, class_name, ent)
        for class_name, param in keys:
            default, default_type = to_database(shipped_definition_default(class_name, param))
            db.add_parameter_definition(entity_class_name=class_name, name=param,
                                        default_value=default, default_type=default_type)
            for ent, v in rows:
                val, typ = to_database(v)
                db.add_parameter_value(
                    entity_class_name=class_name, entity_byname=(ent,),
                    parameter_definition_name=param, alternative_name="Base",
                    value=val, type=typ,
                )
        db.commit_session("x")
    return url


def _add_active(db, class_name: str, entity: str) -> None:
    db.add_or_update_entity(entity_class_name=class_name, name=entity)
    db.add_or_update_entity_alternative(entity_class_name=class_name, entity_byname=(entity,), alternative_name="Base",
                                        active=True)


def _add_values(url: str, entity_class: str, parameter: str, values: dict) -> None:
    """Add the parameter with *values* ``{entity: value}`` to a database of :func:`_build_db_of`; the class and the entities
    are added when missing."""
    from spinedb_api.parameter_value import to_database

    with open_database_mapping(url) as db:
        add_class(db, entity_class)
        db.add_parameter_definition(entity_class_name=entity_class, name=parameter)
        for entity, value in values.items():
            packed, kind = to_database(value)
            _add_active(db, entity_class, entity)
            db.add_parameter_value(entity_class_name=entity_class, entity_byname=(entity,), value=packed, type=kind,
                                   parameter_definition_name=parameter, alternative_name="Base")
        db.commit_session(parameter)


def _add_timeline(url: str, timesteps=TIMESTEPS, periods=PERIODS) -> None:
    """Add the timeline of *timesteps* (one hour each) and a solve over *periods* to a database of :func:`_build_db_of`."""
    _add_values(url, "timeline", "timestep_duration", {"tl": _m(timesteps, [1.0] * len(timesteps), "time")})
    _add_values(url, "solve", "period_timeset", {"s1": _m(periods, ["ts"] * len(periods), "period")})


def _reader(url, mode, *, periods=PERIODS, timesteps=TIMESTEPS):
    """Return (reader, enums) for the requested mode."""
    if mode == "with_enums":
        enums = {"d": pl.Enum(periods), "t": pl.Enum(timesteps)}
        return SpineDbReader(url, "s", axis_enums=enums), enums
    return SpineDbReader(url, "s"), None


def _dt(enums, *, periods=PERIODS, timesteps=TIMESTEPS):
    """Build a dense (d, t) period_filter frame covering periods×timesteps."""
    d_col, t_col = [], []
    for p in periods:
        for t in timesteps:
            d_col.append(p)
            t_col.append(t)
    if enums is not None:
        return pl.DataFrame({
            "d": pl.Series(d_col, dtype=enums["d"]),
            "t": pl.Series(t_col, dtype=enums["t"]),
        })
    return pl.DataFrame({"d": d_col, "t": t_col})


@contextmanager
def _maybe_global(enums):
    """Activate the cascade-wide axis enums when running the enum mode."""
    if enums is None:
        yield
        return
    tok = set_global_axis_enums(enums)
    try:
        yield
    finally:
        reset_global_axis_enums(tok)


def _broadcast_rows(reader, enums, class_name, param, entity_alias="group",
                    *, periods=PERIODS, timesteps=TIMESTEPS):
    """Resolve + broadcast a parameter to a materialised (e, d, t) frame."""
    dt = _dt(enums, periods=periods, timesteps=timesteps)
    with _maybe_global(enums):
        res = resolve_param_shape(reader, class_name, param, period_filter=dt)
        param_obj = broadcast_to_period_time(res, entity_alias, dt)
        mat = (param_obj.lazy.collect()
               if param_obj is not None else None)
    return res, mat


def _cells(mat, *, periods=PERIODS, timesteps=TIMESTEPS, entity="group"):
    """``{entity: [value per (d, t), d first]}``; an axis the frame lacks repeats, each cell must have one value."""
    grid = pl.DataFrame([(d, t) for d in periods for t in timesteps], schema=["d", "t"], orient="row")
    mat = mat.with_columns(pl.col(c).cast(pl.Utf8) for c in mat.columns if c != "value")
    on = [c for c in ("d", "t") if c in mat.columns]
    mat = mat.join(grid, on=on, how="inner") if on else mat.join(grid, how="cross")
    assert not mat.select(entity, "d", "t").is_duplicated().any(), "several values in one cell"
    out: dict = {}
    for row in mat.sort(entity, "d", "t").iter_rows(named=True):
        out.setdefault(row[entity], []).append(row["value"])
    return out


# ---------------------------------------------------------------------------
# Case 1 — labelled period map + labelled time map → 8 rows, order-stable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case01_labelled_period_plus_time(tmp_path, order, mode):
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_period", _m(PERIODS, [50.0, 60.0], "period")),
         ("fg_time", _m(TIMESTEPS, [10.0, 20.0], "time"))],
        order=order,
    )
    reader, enums = _reader(url, mode)
    res, mat = _broadcast_rows(reader, enums, "flowGroup", "min_instant_flow")
    assert res is not None and res.shape is Shape.MAP_PERIOD_TIME
    assert mat.height == 8
    # fg_period: constant per period across both timesteps.
    fp = mat.filter(pl.col("group") == "fg_period").sort("d", "t")
    assert fp.get_column("value").to_list() == [50.0, 50.0, 60.0, 60.0]
    # fg_time: constant per timestep across both periods.
    ft = mat.filter(pl.col("group") == "fg_time").sort("d", "t")
    assert ft.get_column("value").to_list() == [10.0, 20.0, 10.0, 20.0]


# ---------------------------------------------------------------------------
# Case 2 — scalar + period map + time map + 2-D map on four entities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case02_four_shapes(tmp_path, order, mode):
    two_d = _m(PERIODS, [_m(TIMESTEPS, [1.0, 2.0], "time"),
                         _m(TIMESTEPS, [3.0, 4.0], "time")], "period")
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_scalar", 7.0),
         ("fg_period", _m(PERIODS, [50.0, 60.0], "period")),
         ("fg_time", _m(TIMESTEPS, [10.0, 20.0], "time")),
         ("fg_2d", two_d)],
        order=order,
    )
    reader, enums = _reader(url, mode)
    res, mat = _broadcast_rows(reader, enums, "flowGroup", "min_instant_flow")
    assert res is not None and res.shape is Shape.MAP_PERIOD_TIME
    # Each entity fully covers the 2×2 grid = 4 rows ⇒ 16 total.
    assert mat.height == 16
    assert set(mat.get_column("group").to_list()) == {
        "fg_scalar", "fg_period", "fg_time", "fg_2d"}
    sc = mat.filter(pl.col("group") == "fg_scalar")
    assert sc.get_column("value").to_list() == [7.0, 7.0, 7.0, 7.0]
    d2 = mat.filter(pl.col("group") == "fg_2d").sort("d", "t")
    assert d2.get_column("value").to_list() == [1.0, 2.0, 3.0, 4.0]


# ---------------------------------------------------------------------------
# Case 3 — 2-D Map(period,time) + 1-D Map(time): the time row lands in t
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case03_2d_plus_1d_time(tmp_path, order, mode):
    two_d = _m(PERIODS, [_m(TIMESTEPS, [1.0, 2.0], "time"),
                         _m(TIMESTEPS, [3.0, 4.0], "time")], "period")
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_2d", two_d),
         ("fg_time", _m(TIMESTEPS, [10.0, 20.0], "time"))],
        order=order,
    )
    reader, enums = _reader(url, mode)
    # The explicit (placed) frame: the time row has null period.
    expl = reader.parameter_explicit("flowGroup", "min_instant_flow")
    ft = expl.filter(pl.col("name") == "fg_time")
    assert ft.get_column("period").to_list() == [None, None]
    assert [str(x) for x in ft.get_column("t").to_list()] == TIMESTEPS
    res, mat = _broadcast_rows(reader, enums, "flowGroup", "min_instant_flow")
    assert res.shape is Shape.MAP_PERIOD_TIME
    ft_b = mat.filter(pl.col("group") == "fg_time").sort("d", "t")
    assert ft_b.get_column("value").to_list() == [10.0, 20.0, 10.0, 20.0]


# ---------------------------------------------------------------------------
# Case 4 — silent "x" period map + silent "x" time map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case04_silent_period_plus_time(tmp_path, order, mode):
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_period", _m(PERIODS, [50.0, 60.0])),   # silent index_name
         ("fg_time", _m(TIMESTEPS, [10.0, 20.0]))],
        order=order,
    )
    reader, enums = _reader(url, mode)
    res, mat = _broadcast_rows(reader, enums, "flowGroup", "min_instant_flow")
    assert res.shape is Shape.MAP_PERIOD_TIME
    assert _cells(mat) == {"fg_period": [50.0, 50.0, 60.0, 60.0], "fg_time": [10.0, 20.0, 10.0, 20.0]}


# ---------------------------------------------------------------------------
# Case 5 — silent "x" time map next to a labelled period map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case05_silent_time_plus_labelled_period(tmp_path, order, mode):
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_period", _m(PERIODS, [50.0, 60.0], "period")),
         ("fg_time", _m(TIMESTEPS, [10.0, 20.0]))],  # silent, timestep keys
        order=order,
    )
    reader, enums = _reader(url, mode)
    res, mat = _broadcast_rows(reader, enums, "flowGroup", "min_instant_flow")
    assert res.shape is Shape.MAP_PERIOD_TIME
    assert _cells(mat) == {"fg_period": [50.0, 50.0, 60.0, 60.0], "fg_time": [10.0, 20.0, 10.0, 20.0]}


# ---------------------------------------------------------------------------
# Case 6 — silent 1-D row next to a labelled 2-D row (works today)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case06_silent_1d_plus_labelled_2d(tmp_path, order, mode):
    two_d = _m(PERIODS, [_m(TIMESTEPS, [1.0, 2.0], "time"),
                         _m(TIMESTEPS, [3.0, 4.0], "time")], "period")
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_2d", two_d),
         ("fg_period", _m(PERIODS, [50.0, 60.0], "period"))],
        order=order,
    )
    reader, enums = _reader(url, mode)
    res, mat = _broadcast_rows(reader, enums, "flowGroup", "min_instant_flow")
    assert res.shape is Shape.MAP_PERIOD_TIME
    assert mat.height == 8
    fp = mat.filter(pl.col("group") == "fg_period").sort("d", "t")
    assert fp.get_column("value").to_list() == [50.0, 50.0, 60.0, 60.0]


# ---------------------------------------------------------------------------
# Case 7 — commodity.price mixed period/time accepted; real 2-D rejected
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case07_commodity_price_mixed_accepted(tmp_path, order, mode):
    url = _build_db(
        tmp_path / "db.sqlite", "commodity", "price",
        [("c_period", _m(PERIODS, [50.0, 60.0], "period")),
         ("c_time", _m(TIMESTEPS, [10.0, 20.0], "time"))],
        order=order,
    )
    reader, enums = _reader(url, mode)
    res, mat = _broadcast_rows(reader, enums, "commodity", "price",
                               entity_alias="commodity")
    # Combined shape is MAP_PERIOD_TIME (not in commodity.price's allow-list)
    # yet accepted because every per-row variant is allowed.
    assert res.shape is Shape.MAP_PERIOD_TIME
    assert mat.height == 8


@pytest.mark.parametrize("mode", MODES)
def test_case07_commodity_price_real_2d_rejected(tmp_path, mode):
    two_d = _m(PERIODS, [_m(TIMESTEPS, [1.0, 2.0], "time"),
                         _m(TIMESTEPS, [3.0, 4.0], "time")], "period")
    url = _build_db(
        tmp_path / "db.sqlite", "commodity", "price",
        [("c_2d", two_d)],
    )
    reader, enums = _reader(url, mode)
    dt = _dt(enums)
    with _maybe_global(enums):
        with pytest.raises(FlexToolConfigError):
            resolve_param_shape(reader, "commodity", "price", period_filter=dt)


# ---------------------------------------------------------------------------
# Case 8 — keys hit BOTH vocabularies → FlexDataIntegrityError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
def test_case08_keys_hit_both_vocabs(tmp_path, order):
    # "shared" appears in BOTH the period and timestep vocabulary.
    periods = ["shared", "p2030"]
    timesteps = ["shared", "t02"]
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_ambig", _m(["shared"], [5.0]))],  # silent label, ambiguous key
        order=order,
    )
    reader, _enums = _reader(url, "with_enums",
                             periods=periods, timesteps=timesteps)
    with pytest.raises(FlexDataIntegrityError):
        reader.parameter_explicit("flowGroup", "min_instant_flow")


# ---------------------------------------------------------------------------
# Case 9 — multi-solve: out-of-active-solve period keys classify stably
# ---------------------------------------------------------------------------


def test_case09_multisolve_stable_dims(tmp_path):
    # Global vocabulary spans three periods; entity authors p2040 only.
    periods = ["p2025", "p2030", "p2040"]
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_future", _m(["p2040"], [99.0], "period")),
         ("fg_now", _m(["p2025", "p2030"], [1.0, 2.0], "period"))],
    )
    reader, enums = _reader(url, "with_enums", periods=periods)
    # Sub-solve A: active periods {p2025, p2030} (fg_future outside).
    dtA = _dt(enums, periods=["p2025", "p2030"])
    # Sub-solve B: active periods {p2040}.
    dtB = _dt(enums, periods=["p2040"])
    with _maybe_global(enums):
        resA = resolve_param_shape(reader, "flowGroup", "min_instant_flow",
                                   period_filter=dtA)
        resB = resolve_param_shape(reader, "flowGroup", "min_instant_flow",
                                   period_filter=dtB)
        pA = broadcast_to_period_time(resA, "group", dtA)
        pB = broadcast_to_period_time(resB, "group", dtB)
    assert resA.shape is resB.shape is Shape.MAP_PERIOD
    # Param dims stable across sub-solves (does not raise on out-of-solve).
    assert pA.dims == pB.dims == ("group", "d")


# ---------------------------------------------------------------------------
# Case 10 — TimeSeries row mixed with a Map(period) row
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", MODES)
def test_case10_timeseries_plus_period(tmp_path, order, mode):
    ts = _ts(["2025-01-01T00:00:00", "2025-01-01T01:00:00"], [10.0, 20.0])
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_ts", ts),
         ("fg_period", _m(PERIODS, [50.0, 60.0], "period"))],
        order=order,
    )
    reader, _enums = _reader(url, mode)
    # The TimeSeries level classifies to the t axis regardless of enums
    # (classification of a TimeSeries level is label-free).
    assert reader.parameter_shape_info(
        "flowGroup", "min_instant_flow") == ["period", "time"]
    assert reader.parameter_shape_variants("flowGroup", "min_instant_flow") == {
        ("period",), ("time",)}
    if mode == "no_enums":
        # Without the scenario trim, the placed frame shows the TimeSeries
        # row in the t column with a null period.
        expl = reader.parameter_explicit("flowGroup", "min_instant_flow")
        fts = expl.filter(pl.col("name") == "fg_ts")
        assert fts.get_column("period").to_list() == [None, None]
        assert fts.get_column("t").null_count() == 0


# ---------------------------------------------------------------------------
# Case 11 — null-split fix: inactive tokens are not broadcast (no dup keys)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_case11_inactive_token_not_broadcast(tmp_path, mode):
    # fg_time authors an out-of-vocabulary / inactive timestep t99.
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_time", _m(["t01", "t99"], [10.0, 20.0], "time")),
         ("fg_period", _m(PERIODS, [50.0, 60.0], "period"))],
    )
    reader, enums = _reader(url, mode)
    _res, mat = _broadcast_rows(reader, enums, "flowGroup", "min_instant_flow")
    # No duplicate (group, d, t) keys produced by a broadcast of t99.
    assert mat.height == mat.select("group", "d", "t").unique().height
    ft = mat.filter(pl.col("group") == "fg_time")
    # t99 is inactive ⇒ only the t01 column survives (one per period).
    assert set(str(x) for x in ft.get_column("t").to_list()) == {"t01"}


# ---------------------------------------------------------------------------
# Case 12 — period-only parameter with a time map → FlexToolConfigError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_case12_period_only_explicit_time_map_rejected(tmp_path, mode):
    url = _build_db(
        tmp_path / "db.sqlite", "group", "co2_max_annual",
        [("g_time", _m(TIMESTEPS, [10.0, 20.0], "time"))],
    )
    reader, enums = _reader(url, mode)
    dt = _dt(enums)
    with _maybe_global(enums):
        with pytest.raises(FlexToolConfigError):
            resolve_param_shape(reader, "group", "co2_max_annual",
                                period_filter=dt)


def test_case12_period_only_silent_time_keys_rejected(tmp_path):
    # Silent index_name but keys are timesteps → classified t → rejected.
    url = _build_db(
        tmp_path / "db.sqlite", "group", "co2_max_annual",
        [("g_silent_time", _m(TIMESTEPS, [10.0, 20.0]))],
    )
    reader, enums = _reader(url, "with_enums")
    dt = _dt(enums)
    with _maybe_global(enums):
        with pytest.raises(FlexToolConfigError):
            resolve_param_shape(reader, "group", "co2_max_annual",
                                period_filter=dt)


# ---------------------------------------------------------------------------
# Case 13 — explicit non-axis label → FlexToolConfigError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_case13_explicit_non_axis_label_rejected(tmp_path, mode):
    url = _build_db(
        tmp_path / "db.sqlite", "flowGroup", "min_instant_flow",
        [("fg_branch", _m(["b1", "b2"], [1.0, 2.0], "branch"))],
    )
    reader, _enums = _reader(url, mode)
    with pytest.raises(FlexToolConfigError):
        reader.parameter_explicit("flowGroup", "min_instant_flow")


# ---------------------------------------------------------------------------
# An unnamed map never changes how another entity's map is read (production reader: no enums)
# ---------------------------------------------------------------------------

#: Node names that the storage view gives to storage parameters: a database holds them as the ``storage`` parameter,
#: which is in :data:`BOTH_AXES`.
STORAGE_VIEW_NAMES = {("node", "availability"), ("node", "self_discharge_loss"),
                      ("node", "storage_state_reference_value"), ("node__profile", "fee_above"),
                      ("node__profile", "fee_below")}
#: Every database parameter that takes a one-level map over periods and one over time, from the registry.
BOTH_AXES = sorted(k for k, shapes in PARAM_ALLOWED_SHAPES.items()
                   if {Shape.MAP_PERIOD, Shape.MAP_TIME} <= shapes and k not in STORAGE_VIEW_NAMES)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows, want", [
    pytest.param([("a", _m(TIMESTEPS, [1.0, 2.0])), ("b", _m(PERIODS, [5.0, 6.0], "period"))],
                 {"a": [1.0, 2.0, 1.0, 2.0], "b": [5.0, 5.0, 6.0, 6.0]}, id="unnamed-time-named-period"),
    pytest.param([("a", _m(PERIODS, [5.0, 6.0])), ("b", _m(TIMESTEPS, [1.0, 2.0], "time"))],
                 {"a": [5.0, 5.0, 6.0, 6.0], "b": [1.0, 2.0, 1.0, 2.0]}, id="unnamed-period-named-time"),
    pytest.param([("a", _m(TIMESTEPS, [1.0, 2.0])), ("b", _m(PERIODS, [5.0, 6.0], "period")),
                  ("c", _m(TIMESTEPS, [3.0, 4.0], "time")), ("d", 9.0)],
                 {"a": [1.0, 2.0, 1.0, 2.0], "b": [5.0, 5.0, 6.0, 6.0], "c": [3.0, 4.0, 3.0, 4.0], "d": [9.0] * 4},
                 id="three-maps-and-a-constant"),
])
def test_unnamed_map_beside_maps_of_the_other_axis(tmp_path, order, rows, want):
    """Every parameter with both axes gives each entity its own values, in both database orders."""
    assert len(BOTH_AXES) == 38, "the registry changed: check that the new parameter is meant to take both axes"
    url = _build_db_of(tmp_path / "db.sqlite", BOTH_AXES, rows, order=order)
    reader, _ = _reader(url, "no_enums")
    got = {}
    for cls, par in BOTH_AXES:
        _res, mat = _broadcast_rows(reader, None, cls, par)
        got[cls, par] = _cells(mat)
    assert {k: v for k, v in got.items() if v != want} == {}


@pytest.mark.parametrize("order", ORDERS)
def test_unnamed_map_without_a_key_in_the_solve_beside_a_period_time_map(tmp_path, order):
    """A solve of p2030 only: a's unnamed map has p2025 alone, so a has no row (its consumer takes the default) and the
    parameter's default is not written over the others.  Before: b and c had the default 10000 besides their own values."""
    two_d = _m(PERIODS, [_m(TIMESTEPS, [1.0, 2.0], "time"), _m(TIMESTEPS, [3.0, 4.0], "time")], "period")
    url = _build_db(tmp_path / "db.sqlite", "node", "penalty_up",
                    [("a", _m(PERIODS[:1], [5000.0])), ("b", two_d), ("c", 700.0)], order=order)
    reader, _ = _reader(url, "no_enums")
    _res, mat = _broadcast_rows(reader, None, "node", "penalty_up", periods=PERIODS[1:])
    assert _cells(mat, periods=PERIODS[1:]) == {"b": [3.0, 4.0], "c": [700.0, 700.0]}


@pytest.mark.parametrize("order", ORDERS)
def test_unnamed_map_with_keys_of_both_axes_beside_named_maps_stops(tmp_path, order):
    """Keys that are periods and time steps of the solve cannot be placed: the input error names the entity, whatever
    maps stand beside it."""
    url = _build_db(tmp_path / "db.sqlite", "node", "penalty_up",
                    [("a", _m(["p2025", "t01"], [1.0, 2.0])), ("b", _m(PERIODS, [5.0, 6.0], "period")),
                     ("c", _m(TIMESTEPS, [3.0, 4.0], "time"))], order=order)
    reader, _ = _reader(url, "no_enums")
    with pytest.raises(FlexToolConfigError) as err:
        resolve_param_shape(reader, "node", "penalty_up", period_filter=_dt(None))
    assert str(err.value) == (
        "node 'a', parameter 'penalty_up': the map keys match both periods and time steps; set the map's "
        "index name to 'period' or 'time'.")


@pytest.mark.parametrize("order", ORDERS)
def test_stochastic_time_map_beside_unnamed_and_named_maps(tmp_path, order):
    """The entities beside a stochastic-time map (its own values come from the solve's emit) keep their own values."""
    stochastic = _m(["real"], [_m(["t01"], [_m(TIMESTEPS, [0.1, 0.2], "time")], "analysis_time")], "branch")
    url = _build_db(tmp_path / "db.sqlite", "unit", "availability",
                    [("s", stochastic), ("a", _m(TIMESTEPS, [0.5, 0.6])), ("b", _m(PERIODS, [0.7, 0.8], "period"))],
                    order=order)
    reader, _ = _reader(url, "no_enums")
    res = resolve_param_shape(reader, "unit", "availability", period_filter=_dt(None))
    assert res.stochastic_entities == {("s",)}
    rows = res.frame.sort("name", "period", "t").select("name", "period", "t", "value").rows()
    assert rows == [("a", None, "t01", 0.5), ("a", None, "t02", 0.6),
                    ("b", "p2025", None, 0.7), ("b", "p2030", None, 0.8)]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("beside", ["alone", "unnamed", "named"])
def test_map_over_time_then_periods_is_refused_by_name(tmp_path, order, beside):
    """No parameter takes a map over time and then periods.  The error names the entity, whatever stands beside it and
    in both database orders.  Before: "authored by (unknown)", and beside an unnamed map one order read it."""
    def two_d(outer_keys, outer, inner_keys, inner):
        return _m(outer_keys, [_m(inner_keys, [1.0, 2.0], inner) for _ in outer_keys], outer)
    rows = [("a", two_d(TIMESTEPS, "time", PERIODS, "period")), ("c", 5.0)]
    if beside != "alone":
        names = ("period", "time") if beside == "named" else (None, None)
        rows.insert(1, ("b", two_d(PERIODS, names[0], TIMESTEPS, names[1])))
    url = _build_db(tmp_path / "db.sqlite", "node", "penalty_up", rows, order=order)
    reader, _ = _reader(url, "no_enums")
    with pytest.raises(FlexToolConfigError) as err:
        resolve_param_shape(reader, "node", "penalty_up", period_filter=_dt(None))
    assert str(err.value).startswith("node 'a', parameter 'penalty_up': the index levels of the value are named "
                                     "level 1 'time', level 2 'period'. This parameter takes ")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("named", ["none", "period", "time"])
def test_a_key_that_is_a_period_and_a_step_stops_whatever_stands_beside_it(tmp_path, order, named):
    """The period ``t01`` has the name of a time step.  The unnamed {t01: 0.5} stops alone, and so it does beside a named
    map in both database orders: another entity's name does not decide what it means.  Before: the order decided."""
    rows = [("b", _m(["t01"], [0.5]))]
    if named != "none":
        rows.insert(0, ("a", _m(["t01"], [0.6], named)))
    url = _build_db(tmp_path / "db.sqlite", "unit", "efficiency", rows, order=order)
    reader, _ = _reader(url, "no_enums")
    with pytest.raises(FlexToolConfigError, match="unit 'b', parameter 'efficiency': the map keys match both periods and "
                                                  "time steps;"):
        resolve_param_shape(reader, "unit", "efficiency", period_filter=_dt(None, periods=["t01"]))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("period_name", ["period", None], ids=["named", "unnamed"])
def test_unnamed_time_map_of_another_roll_beside_a_period_map(tmp_path, order, period_name):
    """A roll of t01 only: b's unnamed limit has the step t02 of the timeline alone, so b has no limit in this roll, as a
    map named ``time`` would have none, and a keeps 50.  Before: "the period map has no value for period(s)" for b."""
    limit = ("flowGroup", "max_instant_flow")
    url = _build_db_of(tmp_path / "db.sqlite", [limit], [
        ("a", _m(PERIODS, [50.0, 60.0], period_name)), ("b", _m(TIMESTEPS[1:], [30.0]))], order=order)
    _add_timeline(url)
    reader, _ = _reader(url, "no_enums")
    dt = _dt(None, periods=PERIODS[:1], timesteps=TIMESTEPS[:1])
    resolved = resolve_param_shape(reader, *limit, period_filter=dt)
    param = require_period_coverage_time(resolved, "g", dt, entity_class=limit[0], parameter_name=limit[1],
                                         need_periods=PeriodNeed(frozenset(PERIODS[:1])))
    assert _cells(param.frame, periods=PERIODS[:1], timesteps=TIMESTEPS[:1], entity="g") == {"a": [50.0]}


def _read_limit(url: str, dt: pl.DataFrame) -> dict:
    """``{flow group: [limit per (d, t)]}`` of ``max_instant_flow`` in the solve *dt*, with its coverage check."""
    limit = ("flowGroup", "max_instant_flow")
    periods, steps = (dt.get_column(c).unique(maintain_order=True).to_list() for c in ("d", "t"))
    resolved = resolve_param_shape(_reader(url, "no_enums")[0], *limit, period_filter=dt)
    param = require_period_coverage_time(resolved, "g", dt, entity_class=limit[0], parameter_name=limit[1],
                                         need_periods=PeriodNeed(frozenset(periods)))
    return {} if param is None else _cells(param.frame, periods=periods, timesteps=steps, entity="g")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("beside", [
    pytest.param([], id="alone"),
    pytest.param([("a", _m(PERIODS, [7.0, 8.0], "period")), ("c", _m(["t01"], [3.0]))], id="step-of-another-roll"),
    pytest.param([("a", _m(PERIODS, [7.0, 8.0], "period")), ("c", _m(["t02"], [3.0]))], id="step-of-this-roll"),
    pytest.param([("a", _m(PERIODS, [7.0, 8.0])), ("c", _m(["t01"], [3.0]))], id="all-unnamed"),
    pytest.param([("c", _m(TIMESTEPS, [1.0, 2.0], "time"))], id="named-time")])
def test_a_limit_without_the_period_stops_whatever_stands_beside_it(tmp_path, order, beside):
    """The solve is p2030 with the step t02.  b's unnamed limit has p2025 only: the error names b, and b alone, as if its
    map were named ``period``.  Before, a time map beside it (or no other map) made b's limit disappear without a word."""
    url = _build_db_of(tmp_path / "db.sqlite", [("flowGroup", "max_instant_flow")],
                       [("b", _m(["p2025"], [5.0])), *beside], order=order)
    _add_timeline(url)
    dt = _dt(None, periods=["p2030"], timesteps=["t02"])
    with pytest.raises(FlexToolConfigError, match="flowGroup 'b'.*no value for period.*p2030") as err:
        _read_limit(url, dt)
    assert "flowGroup 'a'" not in str(err.value) and "flowGroup 'c'" not in str(err.value)


@pytest.mark.parametrize("order", ORDERS)
def test_a_key_that_is_a_period_of_the_run_and_a_step_of_another_roll_stops(tmp_path, order):
    """The run has the periods t01 and p2; the solve is p2 with the step t02.  b's unnamed {t01} is a period and a step of the
    run, neither of this solve: it stops as in the roll that holds them.  Before: b had no limit here, without a word."""
    url = _build_db_of(tmp_path / "db.sqlite", [("flowGroup", "max_instant_flow")],
                       [("a", _m(["t01", "p2"], [7.0, 8.0], "period")), ("b", _m(["t01"], [5.0]))], order=order)
    _add_timeline(url, periods=["t01", "p2"])
    with pytest.raises(FlexToolConfigError, match="flowGroup 'b', parameter 'max_instant_flow': the map keys match both "
                                                  "periods and time steps; set the map's index name"):
        _read_limit(url, _dt(None, periods=["p2"], timesteps=["t02"]))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("name", [None, "time"], ids=["unnamed", "named"])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-a-period-map"])
@pytest.mark.parametrize("key", [("flowGroup", "max_instant_flow"), ("commodity", "price"), ("unit", "efficiency")])
def test_a_time_map_on_base_steps_inside_coarse_steps(tmp_path, order, name, beside, key):
    """Steps of 2 h: t1 holds t1 and t2, t3 holds t3 and t4.  b has the values 3 at t2 and 4 at t4 only.  They are the only
    values in their coarse steps, so each is the step's mean: 3 and 4, with or without the name.  Before: an unnamed map
    without a key among the coarse steps was not used."""
    from flextool.engine.input import _solve_step_aggregation as steps
    base = ["t1", "t2", "t3", "t4"]
    rows = [("b", _m(["t2", "t4"], [3.0, 4.0], name))] + ([("a", _m(PERIODS, [7.0, 8.0], "period"))] if beside else [])
    url = _build_db_of(tmp_path / "db.sqlite", [key], rows, order=order)
    _add_timeline(url, timesteps=base)
    token = steps.activate_solve_step_aggregation(pl.DataFrame({
        "time": base, "new_step": ["t1", "t1", "t3", "t3"], "value": [2.0] * 4, "duration": [1.0] * 4, "pos": [0, 1, 2, 3]}))
    try:
        dt = _dt(None, periods=PERIODS[:1], timesteps=["t1", "t3"])
        reader, _ = _reader(url, "no_enums")
        param = broadcast_to_period_time(resolve_param_shape(reader, *key, period_filter=dt), "g", dt)
        got = _cells(param.lazy.collect(), periods=PERIODS[:1], timesteps=["t1", "t3"], entity="g")
    finally:
        steps.deactivate_solve_step_aggregation(token)
    assert got == {"b": [3.0, 4.0], **({"a": [7.0, 7.0]} if beside else {})}


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("name", [None, "period", "time"])
def test_an_empty_map_is_no_value_and_changes_no_other_entity(tmp_path, order, name):
    """Before: an unnamed empty map left the constants of all other entities out, a named one stopped with a polars
    SchemaError."""
    from spinedb_api.parameter_value import Map
    empty = Map([], [], index_type=str) if name is None else Map([], [], index_type=str, index_name=name)
    nested = _m(PERIODS, [empty, empty], "period")
    constants = {"b": [20.0] * 4, "c": [21.0] * 4}
    maps = {"b": [1.0, 2.0, 1.0, 2.0], "c": [5.0, 5.0, 6.0, 6.0]}
    for i, (gone, others, want) in enumerate([
            (empty, [("b", 20.0), ("c", 21.0)], constants), (nested, [("b", 20.0), ("c", 21.0)], constants),
            (empty, [("b", _m(TIMESTEPS, [1.0, 2.0])), ("c", _m(PERIODS, [5.0, 6.0], "period"))], maps)]):
        url = _build_db(tmp_path / f"{i}.sqlite", "node", "penalty_up", [("a", gone), *others], order=order)
        reader, _ = _reader(url, "no_enums")
        _res, mat = _broadcast_rows(reader, None, "node", "penalty_up")
        assert _cells(mat) == want


def test_the_positions_of_a_period_array_are_no_periods(tmp_path):
    """Solve s1 lists its invest_periods as an array, s2 as a map (one of two levels, as a sequence of investment solves).
    The timeline's steps are named 0 and 1, as the array's positions: the unnamed {0: 1, 1: 2} is a time map.  The names in
    the array and in both levels of the map are periods."""
    from spinedb_api.parameter_value import Array

    from flextool.engine.input._param_shapes._unnamed import _run_vocabulary

    url = _build_db_of(tmp_path / "db.sqlite", [("node", "penalty_up")], [("a", _m(["0", "1"], [1.0, 2.0]))])
    _add_timeline(url, timesteps=["0", "1"], periods=["p2025"])
    _add_values(url, "solve", "invest_periods", {
        "s1": Array(["p2030", "p2035"], index_name="period"),
        "s2": _m(["p2040"], [_m(["p2045"], ["yes"])])})
    reader, _ = _reader(url, "no_enums")
    assert _run_vocabulary(reader) == ({"p2025", "p2030", "p2035", "p2040", "p2045"}, {"0", "1"})
    resolved = resolve_param_shape(reader, "node", "penalty_up",
                                   period_filter=_dt(None, periods=["p2030"], timesteps=["0", "1"]))
    assert resolved.shape is Shape.MAP_TIME
    assert resolved.frame.sort("t").select("t", "value").rows() == [("0", 1.0), ("1", 2.0)]
