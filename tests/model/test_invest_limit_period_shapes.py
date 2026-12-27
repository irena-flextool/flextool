"""Per-period invest / retire limits: a constant means the same as the equivalent period map (#66).

``cumulative_max_capacity`` / ``cumulative_min_capacity`` are "constant or period" (docs/reference/), and the
engine reads every ``{invest,retire}_{max,min}_period`` limit through the shape resolver, so a constant applies to
every period:

    limit[e, d] = authored[e, d]           (period map)
                | authored[e]              (constant)
                | authored[e, anchor(d)]   (recourse branch period without its own value)

#66: a constant ``invest_max_period`` or ``cumulative_max_capacity`` gave no ``p_entity_max_units`` row.  The
max-units producer detected the period axis by column name and skipped the constant, so the cap defaulted to 0,
``p_flow_upper`` (built from it) was 0 and the entity could not use any capacity.  So did the seed that nested
sub-solves kept at the time.

The criterion: units that differ in the shape of one limit stand side by side, ``<limit>_const`` with a constant,
``_map`` with the same value in every period and ``_x`` with that map under Spine's silent ``x`` index (how the shipped
fixtures author ``cumulative_max_capacity``).  They have identical rows in every ``FlexData`` field and the same part of
the LP.  ``_own`` has another value in each period, which its rows must show.  One model each, deterministic, under
recourse and in nested sub-solves, from a JSON fixture (never a checked-in ``.sqlite``).

A parameter whose values have several shapes is read as one table; one that has a single shape in the whole model takes a
path of that shape.  So each shape is solved on its own too, under recourse, against the hand values.
"""
from __future__ import annotations

import dataclasses

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.db_utils import FIXTURES, b64_map
from tests.engine._lp_rows import assert_same_part
from tests.engine._unit_db import RunCache, b64, make_db, run, utf8
from tests.model._weekly_rolling import NESTED_CHAIN, NESTED_PERIODS, NO_CHILD_SOLVES

_RUNS = RunCache()
RECOURSE_JSON = FIXTURES / "stoch_two_period_invest.json"

DET_PERIODS = ["p2035", "p2040"]
#: Under recourse the invest axis is the forecast branches only: a period label has no invest column.
REC_INVEST_PERIODS = [f"{a}_{b}" for a in DET_PERIODS for b in ("high", "low")]
CHAINS = {"det": (["init", "base"], DET_PERIODS), "rec": (["init", "base", "stoch", "recourse"], REC_INVEST_PERIODS)}

#: The values that every unit has (the fixture's ``peaker``).
UNIT = {"efficiency": 1.0, "existing": 0.0, "virtual_unitsize": 1.0, "invest_cost": 1.0, "discount_rate": 0.05,
        "lifetime_technical": 1.0, "lifetime_method": "reinvest_automatic"}
#: A divest variable needs existing capacity (the net_salvage_value only sets its annuity).
RETIRABLE = {"existing": 100.0, "net_salvage_value": 1.0}

#: limit -> (the class that has it, invest_method, the unit's other values, the constant, the unequal values of p2035 and
#: p2040, the FlexData field with its rows and that field's entity column).
LIMITS = {
    "invest_max_period": ("unit", "invest_period", {}, 20.0, (20.0, 26.0), "p_entity_max_units", "e"),
    "cumulative_max_capacity": ("unit", "cumulative_limits", {}, 20.0, (20.0, 30.0), "p_entity_max_units", "e"),
    "invest_min_period": ("unit", "invest_period", {"invest_max_period": 50.0}, 30.0, (30.0, 36.0),
                          "ed_invest_min_period", "e"),
    "retire_max_period": ("unit", "retire_period", {**RETIRABLE, "fixed_cost": 1000.0}, 20.0, (20.0, 12.0),
                          "ed_divest_max_period", "e"),
    "retire_min_period": ("unit", "retire_period", {**RETIRABLE, "retire_max_period": 50.0}, 10.0, (10.0, 15.0),
                          "ed_divest_min_period", "e"),
    "cumulative_min_capacity": ("unit", "cumulative_limits", {"cumulative_max_capacity": 50.0}, 30.0, (30.0, 40.0),
                                "ed_cumulative_min_capacity", "e"),
    "group_invest_max_period": ("group", "invest_period", {"invest_max_period": 100.0}, 20.0, (20.0, 26.0),
                                "p_group_invest_max_period", "g"),
    "group_invest_min_period": ("group", "invest_period", {"invest_max_period": 100.0}, 30.0, (30.0, 36.0),
                                "p_group_invest_min_period", "g"),
}
SHAPES = {"_const": lambda v, own: b64(v), "_map": lambda v, own: b64_map(dict.fromkeys(DET_PERIODS, v)),
          "_x": lambda v, own: b64_map(dict.fromkeys(DET_PERIODS, v), None),
          "_own": lambda v, own: b64_map(dict(zip(DET_PERIODS, own))),
          "_own_x": lambda v, own: b64_map(dict(zip(DET_PERIODS, own)), None)}
MIXED = ("_const", "_map", "_x", "_own")


def _side_by_side(shapes: tuple[str, ...]) -> tuple[list, list]:
    """A unit per limit and shape; the other limits it has take the shape too."""
    entities, values = [], []
    for limit, (cls, method, others, v, own, _field, _col) in LIMITS.items():
        for shape in shapes:
            unit, pack = f"{limit}{shape}", SHAPES[shape]
            entities += [["unit", unit, None], ["unit__outputNode", [unit, "elec"], None]]
            values += [["unit", unit, name, pack(value, (value, value)) if name in LIMITS else b64(value)]
                       for name, value in {**UNIT, "invest_method": method, **others}.items()]
            if cls == "group":
                entities += [["group", unit, None], ["group__unit", [unit, unit], None]]
                values.append(["group", unit, "invest_method", b64(method)])
                if limit == "group_invest_min_period":
                    # the group's maximum its method reads: inf, no limit
                    values.append(["group", unit, "invest_max_period", pack(float("inf"), (float("inf"),) * 2)])
            values.append([cls, unit, limit.removeprefix("group_"), pack(v, own)])
    return entities, values


def _solve(tmp_path_factory, chain: str, shapes: tuple[str, ...] = MIXED):
    entities, values = _side_by_side(shapes)
    steps, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"limits_{chain}{''.join(shapes)}", values=values,
                                          entities=entities, base_chain=CHAINS[chain][0], fixture_json=RECOURSE_JSON)
    return list(steps.values())[-1]


def _frame(x) -> pl.DataFrame | None:
    f = getattr(x, "frame", x)
    if isinstance(f, pl.LazyFrame):
        f = f.collect()
    return f if isinstance(f, pl.DataFrame) else None


def _fields_of(fd, suffix: str) -> dict[str, list[tuple]]:
    """The rows of every DataFrame / Param field of a ``FlexData`` that name an entity ending with *suffix*, written
    ``*``."""
    out = {}
    for field in dataclasses.fields(fd):
        frame = _frame(getattr(fd, field.name, None))
        if frame is None or not frame.width:
            continue
        rows = [row for row in utf8(frame).iter_rows() if any(isinstance(x, str) and x.endswith(suffix) for x in row)]
        if rows:
            out[field.name] = sorted((tuple(f"{x.removesuffix(suffix)}*" if isinstance(x, str) and x.endswith(suffix)
                                            else x for x in row) for row in rows), key=repr)
    return out


def _assert_same_shape(step, constant: str, other: str) -> None:
    a, b = _fields_of(step.flex_data, constant), _fields_of(step.flex_data, other)
    assert len(a) > 20 and a.keys() == b.keys()
    assert not [name for name in a if a[name] != b[name]], f"fields differ between {constant} and {other}"
    assert_same_part(step, constant, other)


def _rows(fd, field: str, col: str, ent: str) -> dict[str, float]:
    f = _frame(getattr(fd, field, None))
    return {} if f is None else dict(utf8(f).filter(pl.col(col) == ent).select("d", "value").iter_rows())


def _assert_limit_per_period(step, chain: str, limit: str, shape: str) -> None:
    """The rows of the limit by hand: its own value in every period of the invest axis.  For the two maxima of a unit
    ``p_entity_max_units``, which is the cap (existing 0, unit size 1), and which a constant did not reach before."""
    _cls, _method, _others, v, own, field, col = LIMITS[limit]
    value = dict(zip(DET_PERIODS, own if shape.startswith("_own") else (v, v)))
    rows, periods = _rows(step.flex_data, field, col, f"{limit}{shape}"), CHAINS[chain][1]
    assert {d: rows.get(d) for d in periods} == {d: value[d.split("_")[0]] for d in periods}, (limit, shape)
    # under recourse a limit may keep the rows of the period labels too (bookkeeping); p_entity_max_units has none
    assert rows.keys() <= ({*periods} if field == "p_entity_max_units" else {*periods, *DET_PERIODS})


@pytest.mark.parametrize("chain", list(CHAINS))
@pytest.mark.parametrize("limit", list(LIMITS))
def test_a_constant_equals_the_map_of_every_period(tmp_path_factory, limit, chain) -> None:
    step = _solve(tmp_path_factory, chain)
    for shape in ("_map", "_x"):
        _assert_same_shape(step, f"{limit}_const", f"{limit}{shape}")
    for shape in ("_const", "_own"):
        _assert_limit_per_period(step, chain, limit, shape)


@pytest.mark.parametrize("shape", ["_const", "_own", "_own_x"])
def test_one_shape_in_the_whole_model(tmp_path_factory, shape) -> None:
    step = _solve(tmp_path_factory, "rec", (shape,))
    for limit in LIMITS:
        _assert_limit_per_period(step, "rec", limit, shape)


def test_recourse_cumulative_rows_on_the_invest_axis(tmp_path_factory) -> None:
    """Under recourse the cumulative-capacity rows sit on the forecast branch periods (the invest axis), never
    on a period label: the label has no invest column, so a label row read ``0 >= cumulative_min_capacity``
    and made the solve infeasible.  The floor binds on every branch path:

        v_invest[p2035_b] >= 30                        (cumulative capacity in p2035_b)
        v_invest[p2035_b] + v_invest[p2040_b] >= 30    (in p2040_b, the p2035_b investment still alive)
    """
    step, unit = _solve(tmp_path_factory, "rec"), "cumulative_min_capacity_map"
    rows = utf8(step.flex_data.ed_invest_cumulative).filter(pl.col("e") == unit)
    assert set(rows["d"].to_list()) == set(REC_INVEST_PERIODS)
    inv = dict(utf8(step.solution.value("v_invest_p")).filter(pl.col("p") == unit).select("d", "value").iter_rows())
    assert set(inv) == set(REC_INVEST_PERIODS)
    for b in ("high", "low"):
        assert inv[f"p2035_{b}"] >= 30.0 - 1e-6, inv
        assert inv[f"p2035_{b}"] + inv[f"p2040_{b}"] >= 30.0 - 1e-6, inv


#: unit -> its caps in MW per period of the nested solve; ``cap_const`` has the constant.
NESTED_CAPS = {"cap_const": (300.0,) * 4, "cap_map": (300.0,) * 4, "cap_own": (300.0, 400.0, 100.0, 200.0)}


@pytest.mark.parametrize("units", [["cap_const"], list(NESTED_CAPS)], ids=["constant", "side_by_side"])
def test_invest_max_period_on_synthetic_sub_solves(tmp_path_factory, units) -> None:
    """``invest_5weeks`` with nested ``invest_periods`` runs as the synthetic sub-solves ``invest_5weeks_<p>``.  By
    hand: 500 MW existing (+ earlier steps' investment) and a unit size of 500, so a cap of 300 MW adds 0.6 units; the
    unequal caps 300, 400, 100 and 200 MW add 0.6, 0.8, 0.2 and 0.4."""
    entities, values = [], [NO_CHILD_SOLVES, ["unit", "coal_plant", "invest_method", b64("not_allowed")]]
    for unit in units:
        caps = NESTED_CAPS[unit]
        entities += [["unit", unit, None], ["unit__inputNode", [unit, "coal_market"], None],
                     ["unit__outputNode", [unit, "west"], None]]
        values += [*(["unit", unit, name, b64(value)] for name, value in {
            **UNIT, "efficiency": 0.4, "existing": 500.0, "virtual_unitsize": 500.0, "lifetime_technical": 30.0,
            "invest_method": "invest_period"}.items()),
            ["unit", unit, "invest_max_period",
             b64(caps[0]) if unit == "cap_const" else b64_map(dict(zip(NESTED_PERIODS, caps)))]]
    steps, _folder, _scenario = _RUNS.get(tmp_path_factory, alt=f"limits_nested_{len(units)}", values=values,
                                          entities=entities, base_chain=[a for a in NESTED_CHAIN if a != "coal_invest"])
    assert list(steps) == [f"invest_5weeks_{p}" for p in NESTED_PERIODS]
    for name, step in steps.items():
        if "cap_map" in units:
            _assert_same_shape(step, "_const", "_map")
        for unit in units:
            rows = _rows(step.flex_data, "p_entity_max_units", "e", unit)
            existing = _rows(step.flex_data, "p_entity_all_existing", "e", unit)
            assert rows, name
            for d, v in rows.items():
                cap = NESTED_CAPS[unit][NESTED_PERIODS.index(d)]
                assert v == pytest.approx((existing.get(d, 0.0) + cap) / 500.0, rel=1e-12), (name, unit, d)


# ---------------------------------------------------------------------------
# apply_derived_c: an error from the producer is not hidden behind the CSV seed (which misses recourse branch periods)


def test_p_entity_max_units_config_error_propagates(tmp_path_factory, monkeypatch) -> None:
    import flextool.engine.preprocess.params._derived as D

    def boom(*args, **kwargs):
        raise FlexToolConfigError("bad shape")

    monkeypatch.setattr(D._invest_apply, "p_entity_max_units_from_source", boom)
    url, scen = make_db(tmp_path_factory, alt="c7_raise", base_chain=CHAINS["det"][0], fixture_json=RECOURSE_JSON,
                        values=[["unit", "peaker", "invest_method", b64("invest_period")],
                                ["unit", "peaker", "invest_max_period", b64(20.0)]])
    with pytest.raises(FlexToolConfigError, match="bad shape"):
        run(tmp_path_factory, url, scen)


# ---------------------------------------------------------------------------
# #5, B-Q3 — group invest/retire limit SETS follow invest_method, not "any group with a
# positive value of the matching max parameter".


def test_group_min_total_only_group_is_no_longer_silently_dropped(tmp_path_factory):
    """Covers B-Q3: ``g_invest_total`` used to be "any group with a positive
    invest_max_total" (ignoring ``invest_method``), not method-gated.  Two groups share
    ``invest_method = invest_total``: ``ga`` sets ``invest_max_total`` (so the DB-direct override
    of ``g_invest_total`` is non-empty and wins over the CSV-emit seed, which already computes the
    correct, method-gated set — the override must agree with it); ``gb`` sets only
    ``invest_min_total``, no max at all.

    Before the fix, the override's ``_g_param_set(source, "invest_max_total")`` picked up only
    ``ga`` (the one with a positive value) — ``gb`` silently dropped out of ``g_invest_total``
    even though its ``invest_method`` qualifies, so its ``invest_min_total`` floor was silently
    never enforced (no ``minInvestGroup_entity_total_path_p`` row, no error, just a wrong
    optimum).  After the fix, ``gb`` is correctly in the set — and FA-12 (unaffected by
    this fix) then correctly refuses to leave its max ambiguous: once ``ga`` sets
    ``invest_max_total``, a total-method group in the set with no value of its own reads as 0
    (silently forbidding investment) unless given one explicitly, so the solve now raises asking
    for ``gb``'s own ``invest_max_total`` (or a non-total method) instead of silently dropping the
    floor.  Both are correct; the silent, wrong-answer failure mode is gone either way.
    """
    entities = [["group", "ga", None], ["group", "gb", None],
                ["group__unit", ["ga", "peaker"], None],
                ["group__unit", ["gb", "peaker"], None]]
    values = [
        ["unit", "peaker", "invest_method", b64("invest_period")],
        ["unit", "peaker", "invest_max_period", b64(100.0)],
        ["group", "ga", "invest_method", b64("invest_total")],
        ["group", "ga", "invest_max_total", b64(50.0)],
        ["group", "gb", "invest_method", b64("invest_total")],
        ["group", "gb", "invest_min_total", b64(95.0)],
    ]
    url, scen = make_db(tmp_path_factory, alt="group_min_total_only", values=values, base_chain=CHAINS["det"][0],
                        entities=entities, fixture_json=RECOURSE_JSON)
    with pytest.raises(FlexToolConfigError, match="gb"):
        run(tmp_path_factory, url, scen)
