"""Round-trip tests for the ``spinedb`` output write-method.

These build a tiny synthetic ``results`` dict + a faithful stub ``s`` (no
full solve) and assert the SpineDB round-trips entities, alternatives, and
nested Map parameter values per the schema.
"""

import multiprocessing as mp
import sys

import pandas as pd
import polars as pl
import pytest
from spinedb_api import Map, from_database

from flextool.process_outputs.solve_order import SolveLabels
from flextool.process_outputs.spinedb_replay import (
    _CONNECTION_PREFIX,
    _collect_process_names,
    _process_node_map,
    build_replay_s,
)
from flextool.process_outputs.write_spinedb import (
    SPINEDB_OUTPUT_SPEC,
    _Map,
    ensure_results_db,
    write_spinedb,
)
from flextool.result_table import ResultTable
from flextool.update_flextool.db_handle import open_database_mapping

from tests._support.result_frames import table, tables


#: The parameters of a results database: 86 of FlexTool 4.8.4, and of N-1 security ``n_1_loading`` and ``n_1_worst_outage`` of a connection and ``n_1_lost`` of the
#: model, each by period and by step (``_t``): 6.
N_PARAMETERS = 92

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

def _members(rows: list, *levels: str) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=dict.fromkeys(levels, pl.String), orient="row")


class StubS:
    """Minimal faithful stand-in for the engine ``s`` (sets) namespace.

    Exposes only the attributes the writer reads: ``solve_period_time``,
    ``solve_period``, ``process_unit``, ``process_connection`` and
    ``process_source`` / ``process_sink`` (connection topology).
    """

    def __init__(self):
        # One solve "s1" with one period "p2020" and two timesteps.
        self.solve_period_time = _members([("s1", "p2020", "t01"), ("s1", "p2020", "t02")], "solve", "period", "time")
        self.solve_period = _members([("s1", "p2020")], "solve", "period")
        self.solve_invest_period = _members([], "solve", "period")
        self.process_unit = _members([("u1",)], "process")
        self.process_connection = _members([("c1",)], "process")
        self.storage_flow = _members([], "storage", "process")
        # connection topology: c1 connects n1 (left) and n2 (right)
        self.process_source = _members([("c1", "n1")], "process", "source")
        self.process_sink = _members([("c1", "n2")], "process", "sink")


def _dt_index():
    return pd.MultiIndex.from_tuples(
        [("p2020", "t01"), ("p2020", "t02")], names=["period", "time"],
    )


def _flow_df(value_t01=42.0, value_t02=7.0):
    """unit_outputNode_dt_ee: (period, time) index, (unit, node) cols."""
    cols = pd.MultiIndex.from_tuples([("u1", "n1")], names=["unit", "node"])
    return pd.DataFrame(
        {("u1", "n1"): [value_t01, value_t02]}, index=_dt_index(), columns=cols,
    )


def _capacity_df():
    """unit_capacity_ed_p: (unit, period) index, capacity-category cols."""
    idx = pd.MultiIndex.from_tuples([("u1", "p2020")], names=["unit", "period"])
    df = pd.DataFrame(
        {
            "existing": [100.0],
            "invested": [float("nan")],
            "divested": [10.0],
            "total": [90.0],
        },
        index=idx,
    )
    df.columns.name = "parameter"
    return df


def _cost_by_entity_df(level_name="unit"):
    """cost_<kind>_<flavour>_d_ec: (period, entity) index, category cols.

    Mirrors out_costs.cost_breakdown_by_entity: the entity is the SECOND
    index level (period first), unlike the capacity frames whose entity is
    first — the entity_index serializer groups by level NAME, so order is
    irrelevant.
    """
    entity = "u1" if level_name == "unit" else (
        "c1" if level_name == "connection" else "n1")
    idx = pd.MultiIndex.from_tuples(
        [("p2020", entity)], names=["period", level_name])
    df = pd.DataFrame(
        {
            "commodity_cost": [3.5],
            "co2": [1.25],
            "starts": [float("nan")],  # all-NaN category dropped
        },
        index=idx,
    )
    df.columns.name = "category"
    return df


def _read_value(db, ec, byname, param, alternative):
    pvs = db.get_parameter_value_items(
        entity_class_name=ec, alternative_name=alternative,
    )
    for pv in pvs:
        if pv["entity_byname"] == byname and pv["parameter_definition_name"] == param:
            return from_database(pv["value"], pv["type"])
    return None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_ensure_results_db_creates_schema(tmp_path):
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    ensure_results_db(url)
    with open_database_mapping(url) as db:
        assert len(db.get_entity_class_items()) == 14
        assert len(db.get_parameter_definition_items()) == N_PARAMETERS
        assert [a["name"] for a in db.get_alternative_items()] == ["Base"]
    # idempotent: second call is a no-op and does not raise
    ensure_results_db(url)
    with open_database_mapping(url) as db:
        assert len(db.get_entity_class_items()) == 14


def test_round_trip_scalar_and_map(tmp_path):
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    s = StubS()
    results = {
        "unit_outputNode_dt_ee": _flow_df(),
        "unit_capacity_ed_p": _capacity_df(),
    }
    count = write_spinedb(tables(results), s, url, "scenA", "s1")
    assert count > 0

    with open_database_mapping(url) as db:
        # alternative present
        alt_names = {a["name"] for a in db.get_alternative_items()}
        assert "scenA" in alt_names

        # relationship + member entities present
        ents = {
            (e["entity_class_name"], e["entity_byname"])
            for e in db.get_entity_items()
        }
        assert ("unit__node", ("u1", "n1")) in ents
        assert ("unit", ("u1",)) in ents
        assert ("node", ("n1",)) in ents

        # flow_t nested Map solve -> period -> time
        flow = _read_value(db, "unit__node", ("u1", "n1"), "flow_t", "scenA")
        assert flow is not None
        assert flow.get_value("s1").get_value("p2020").get_value("t01") == 42.0
        assert flow.get_value("s1").get_value("p2020").get_value("t02") == 7.0

        # capacity Map has total + divested keys, NaN invested dropped
        cap = _read_value(db, "unit", ("u1",), "capacity", "scenA")
        assert cap is not None
        cap_cats = set(cap.indexes)
        assert "total" in cap_cats
        assert "divested" in cap_cats
        assert "existing" in cap_cats
        assert "invested" not in cap_cats  # all-NaN dropped
        assert cap.get_value("total").get_value("s1").get_value("p2020") == 90.0


def test_cost_breakdown_by_entity_round_trips(tmp_path):
    """The six per-entity cost break-down tables emit as
    Map(category -> solve -> period -> value) on unit/connection/node."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    s = StubS()
    results = {
        "cost_unit_annualized_d_ec": _cost_by_entity_df("unit"),
        "cost_unit_discounted_d_ec": _cost_by_entity_df("unit"),
        "cost_connection_annualized_d_ec": _cost_by_entity_df("connection"),
        "cost_connection_discounted_d_ec": _cost_by_entity_df("connection"),
        "cost_node_annualized_d_ec": _cost_by_entity_df("node"),
        "cost_node_discounted_d_ec": _cost_by_entity_df("node"),
    }
    count = write_spinedb(tables(results), s, url, "scenC", "s1")
    assert count > 0

    with open_database_mapping(url) as db:
        for ec, byname, param in (
            ("unit", ("u1",), "cost_annualized"),
            ("unit", ("u1",), "cost_discounted"),
            ("connection", ("c1",), "cost_annualized"),
            ("connection", ("c1",), "cost_discounted"),
            ("node", ("n1",), "cost_annualized"),
            ("node", ("n1",), "cost_discounted"),
        ):
            val = _read_value(db, ec, byname, param, "scenC")
            assert val is not None, f"missing {ec}/{param}"
            cats = set(val.indexes)
            assert "commodity_cost" in cats
            assert "co2" in cats
            assert "starts" not in cats  # all-NaN category dropped
            assert (val.get_value("commodity_cost")
                    .get_value("s1").get_value("p2020") == 3.5)
            assert (val.get_value("co2")
                    .get_value("s1").get_value("p2020") == 1.25)


def _capacity_margin_frames():
    """``nodeGroup_capacity_margin_d_g`` and ``_entity_d_g`` as ``out_ancillary.capacity_margin`` builds them: rows
    (solve, period, group, binding_time), columns the measures / (class, entity)."""
    idx = pd.MultiIndex.from_tuples([("s1", "p2020", "g1", "t02")],
                                    names=["solve", "period", "group", "binding_time"])
    summary = pd.DataFrame({"requirement": [1050.0], "firm": [1000.0], "shortfall": [50.0]}, index=idx)
    summary.columns = pd.Index(summary.columns, name="parameter")
    cols = pd.MultiIndex.from_tuples([("firm", "u1"), ("connection", "c1")], names=["class", "entity"])
    entity = pd.DataFrame([[1000.0, -20.0]], index=idx, columns=cols)
    return summary, entity


def test_capacity_margin_tables_round_trip(tmp_path):
    """``group.capacity_margin`` and ``group.capacity_margin_contribution`` are Map(category -> solve -> period);
    the binding step is not carried (it is in the CSV / parquet tables, as the schema description says)."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    summary, entity = _capacity_margin_frames()
    results = {"nodeGroup_capacity_margin_d_g": summary, "nodeGroup_capacity_margin_entity_d_g": entity}
    assert write_spinedb(tables(results), StubS(), url, "scenCM", "s1") > 0
    with open_database_mapping(url) as db:
        margin = _read_value(db, "group", ("g1",), "capacity_margin", "scenCM")
        assert set(margin.indexes) == {"requirement", "firm", "shortfall"}
        assert margin.get_value("shortfall").get_value("s1").get_value("p2020") == 50.0
        assert margin.get_value("requirement").get_value("s1").get_value("p2020") == 1050.0
        contribution = _read_value(db, "group", ("g1",), "capacity_margin_contribution", "scenCM")
        assert set(contribution.indexes) == {"firm__u1", "connection__c1"}
        assert contribution.get_value("connection__c1").get_value("s1").get_value("p2020") == -20.0


def test_ramp_envelope_tables_round_trip(tmp_path):
    """``node.ramp_envelope_t`` / ``group.ramp_envelope_t`` are Map(band -> solve -> period -> time) (category =
    band); the down bands stay negative."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    bands = ["ramp_net_load", "units_up", "units_down"]
    node = pd.DataFrame([[10.0, 30.0, -20.0], [5.0, 25.0, -15.0]], index=_dt_index(),
                        columns=pd.MultiIndex.from_product([["n1"], bands], names=["node", "band"]))
    group = pd.DataFrame([[11.0, 31.0, -21.0], [6.0, 26.0, -16.0]], index=_dt_index(),
                         columns=pd.MultiIndex.from_product([["g1"], bands], names=["group", "band"]))
    results = {"node_ramp_envelope_dt_ep": node, "nodeGroup_ramp_envelope_dt_gp": group}
    assert write_spinedb(tables(results), StubS(), url, "scenRE", "s1") > 0
    with open_database_mapping(url) as db:
        at_node = _read_value(db, "node", ("n1",), "ramp_envelope_t", "scenRE")
        assert set(at_node.indexes) == set(bands)
        assert at_node.get_value("units_down").get_value("s1").get_value("p2020").get_value("t01") == -20.0
        at_group = _read_value(db, "group", ("g1",), "ramp_envelope_t", "scenRE")
        assert at_group.get_value("units_up").get_value("s1").get_value("p2020").get_value("t02") == 26.0


def test_timestep_hours_round_trip(tmp_path):
    """``model.timestep_hours_t`` (entity ``model``) is Map(solve -> period -> time) of the hours a year of each
    step (the ramp histogram weight), one value column, no category level."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    hours = pd.DataFrame({"timestep_hours": [100.0, 50.0]}, index=_dt_index())
    hours.columns.name = "param"
    assert write_spinedb(tables({"timestep_hours_dt": hours}), StubS(), url, "scenTH", "s1") > 0
    with open_database_mapping(url) as db:
        value = _read_value(db, "model", ("model",), "timestep_hours_t", "scenTH")
        assert list(value.indexes) == ["s1"]
        assert value.get_value("s1").get_value("p2020").get_value("t01") == 100.0
        assert value.get_value("s1").get_value("p2020").get_value("t02") == 50.0


def test_transition_hours_round_trip(tmp_path):
    """``model.transition_hours_t``: Map(solve -> period -> time) of the transition length (dt + dt+)/2, h."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    hours = pd.DataFrame({"transition_hours": [2.0, 1.5]}, index=_dt_index())
    hours.columns.name = "param"
    assert write_spinedb(tables({"transition_hours_dt": hours}), StubS(), url, "scenTR", "s1") > 0
    with open_database_mapping(url) as db:
        value = _read_value(db, "model", ("model",), "transition_hours_t", "scenTR")
        assert value.get_value("s1").get_value("p2020").get_value("t01") == 2.0
        assert value.get_value("s1").get_value("p2020").get_value("t02") == 1.5


def test_reserve_requirement_tables_round_trip(tmp_path):
    """#234: ``group__reserve__upDown.requirement_t`` is Map(quantity -> solve -> period -> time) and
    ``requirement`` Map(quantity -> solve -> period), keyed (reserve, upDown, group); the per-provider table has no
    mapping (it would need a five-dimensional class)."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    cols = pd.MultiIndex.from_tuples([("r1", "up", "g1", "requirement"), ("r1", "up", "g1", "shortfall")],
                                     names=["reserve", "updown", "node_group", "quantity"])
    dt = pd.DataFrame([[30.0, 10.0], [50.0, 30.0]], index=_dt_index(), columns=cols)
    pcols = pd.MultiIndex.from_tuples([("r1", "up", "g1", "requirement_avg"), ("r1", "up", "g1", "shortfall_max")],
                                      names=["reserve", "updown", "node_group", "quantity"])
    period = pd.DataFrame([[40.0, 30.0]], index=pd.Index(["p2020"], name="period"), columns=pcols)
    results = {"nodeGroup_reserve_dt_eegp": dt, "nodeGroup_reserve_d_eegp": period}
    assert write_spinedb(tables(results), StubS(), url, "scenR", "s1") > 0
    assert "nodeGroup_reserve_provider_dt_eegee" not in SPINEDB_OUTPUT_SPEC
    with open_database_mapping(url) as db:
        per_step = _read_value(db, "group__reserve__upDown", ("r1", "up", "g1"), "requirement_t", "scenR")
        assert set(per_step.indexes) == {"requirement", "shortfall"}
        assert per_step.get_value("shortfall").get_value("s1").get_value("p2020").get_value("t02") == 30.0
        per_period = _read_value(db, "group__reserve__upDown", ("r1", "up", "g1"), "requirement", "scenR")
        assert per_period.get_value("requirement_avg").get_value("s1").get_value("p2020") == 40.0


def test_reserve_price_round_trip(tmp_path):
    """#28: ``group__reserve__upDown.price_t`` is Map(solve -> period -> time) of ``reserve_prices_dt_ppg``, keyed
    (reserve, upDown, group), one value column."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    cols = pd.MultiIndex.from_tuples([("r1", "up", "g1")], names=["reserve", "updown", "node_group"])
    prices = pd.DataFrame([[12.5], [900.0]], index=_dt_index(), columns=cols)
    assert write_spinedb(tables({"reserve_prices_dt_ppg": prices}), StubS(), url, "scenP", "s1") > 0
    with open_database_mapping(url) as db:
        value = _read_value(db, "group__reserve__upDown", ("r1", "up", "g1"), "price_t", "scenP")
        assert list(value.indexes) == ["s1"]
        assert value.get_value("s1").get_value("p2020").get_value("t01") == 12.5
        assert value.get_value("s1").get_value("p2020").get_value("t02") == 900.0
        # CUR per MW held for one hour: the reserve rows are in MW and their shortfall costs penalty_reserve
        # [CUR/MW per hour] · Δt, and the price divides the dual by Δt.
        (definition,) = db.get_parameter_definition_items(entity_class_name="group__reserve__upDown", name="price_t")
        assert definition["description"].startswith("[CUR/MWh] ")


def test_two_runs_two_alternatives(tmp_path):
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    s = StubS()
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(42.0, 7.0)}), s, url,
                  "scenA", "s1")
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(99.0, 1.0)}), s, url,
                  "scenB", "s1")

    with open_database_mapping(url) as db:
        alt_names = {a["name"] for a in db.get_alternative_items()}
        assert {"scenA", "scenB"} <= alt_names

        a = _read_value(db, "unit__node", ("u1", "n1"), "flow_t", "scenA")
        b = _read_value(db, "unit__node", ("u1", "n1"), "flow_t", "scenB")
        assert a.get_value("s1").get_value("p2020").get_value("t01") == 42.0
        assert b.get_value("s1").get_value("p2020").get_value("t01") == 99.0


def test_rerun_purges_alternative(tmp_path):
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    s = StubS()
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(42.0, 7.0)}), s, url,
                  "scenA", "s1")
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(55.0, 7.0)}), s, url,
                  "scenA", "s1")

    with open_database_mapping(url) as db:
        pvs = [
            pv for pv in db.get_parameter_value_items(
                entity_class_name="unit__node", alternative_name="scenA")
            if pv["parameter_definition_name"] == "flow_t"
            and pv["entity_byname"] == ("u1", "n1")
        ]
        # no duplicate rows
        assert len(pvs) == 1
        val = from_database(pvs[0]["value"], pvs[0]["type"])
        # second value wins
        assert val.get_value("s1").get_value("p2020").get_value("t01") == 55.0


def test_an_error_while_a_rerun_is_written_leaves_the_earlier_values(tmp_path, monkeypatch):
    """The second write of the scenario fails after the values were handed over: the database still has 42 of the first."""
    from flextool.process_outputs import write_spinedb as module

    url, s = "sqlite:///" + str(tmp_path / "results.sqlite"), StubS()
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(42.0, 7.0)}), s, url, "scenA", "s1")
    real = module.import_data
    monkeypatch.setattr(module, "import_data", lambda db, **data: (real(db, **data)[0], ["no room on the disk"]))
    with pytest.raises(RuntimeError, match="no room on the disk"):
        write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(55.0, 7.0)}), s, url, "scenA", "s1")
    with open_database_mapping(url) as db:
        value = _read_value(db, "unit__node", ("u1", "n1"), "flow_t", "scenA")
    assert value is not None and value.get_value("s1").get_value("p2020").get_value("t01") == 42.0


def test_a_rerun_leaves_nothing_of_the_earlier_run(tmp_path):
    """The second run of the scenario has no table of the slack: its values of the first run are gone, those of another scenario stay."""
    url, s = "sqlite:///" + str(tmp_path / "results.sqlite"), StubS()
    flow = {"unit_outputNode_dt_ee": _flow_df(42.0, 7.0)}
    entity_costs = {"cost_unit_annualized_d_ec": _cost_by_entity_df("unit")}
    for scenario in ("scenA", "scenB"):
        write_spinedb(tables(flow | entity_costs), s, url, scenario, "s1")
    write_spinedb(tables(flow), s, url, "scenA", "s1")
    with open_database_mapping(url) as db:
        left = {alternative: {v["parameter_definition_name"] for v in db.find_parameter_values(alternative_name=alternative)}
                for alternative in ("scenA", "scenB")}
    assert left["scenA"] and left["scenB"] - left["scenA"] and left["scenA"] < left["scenB"]


def test_a_unit_with_an_input_and_an_output_at_one_node_has_its_net_flow(tmp_path):
    """u1 gives 42 and 7 MW to n1 and takes 50 and 3 MW from it: -8 and 4 MW, a change of 12 (-35 of the output less -47 of the input); 100 - 120 = -20 MWh a
    year.  Its capacity factor there is that of the output, on whose side the capacity is.  Its input from n2 and the output of u2 are as ever."""
    def of(columns: dict, side: str, index=None) -> pd.DataFrame:
        frame = pd.DataFrame(dict(enumerate(columns.values())), index=_dt_index() if index is None else index, dtype=float)
        return frame.set_axis(pd.MultiIndex.from_tuples(list(columns), names=["unit", side]), axis=1)

    period = pd.Index(["p2020"], name="period")
    here, other, second = ("u1", "n1"), ("u1", "n2"), ("u2", "n1")
    results = {
        "unit_outputNode_dt_ee": of({here: [42, 7], second: [5, 6]}, "node"), "unit_inputNode_dt_ee": of({other: [-1, -2], here: [-50, -3]}, "node"),
        "unit_ramp_outputs_dt_ee": of({here: [None, -35], second: [None, 1]}, "sink"), "unit_ramp_inputs_dt_ee": of({other: [None, 1], here: [None, -47]}, "source"),
        "unit_outputNode_d_ee": of({here: [100]}, "node", period), "unit_inputNode_d_ee": of({here: [-120]}, "node", period),
        "unit_outputs_cf_d_ee": of({here: [0.5]}, "sink", period), "unit_inputs_cf_d_ee": of({here: [0.6], other: [0.7]}, "source", period)}
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    write_spinedb(tables(results), StubS(), url, "scenA", "s1")
    with open_database_mapping(url) as db:
        found = {(v["parameter_definition_name"], tuple(v["entity_byname"])): v["parsed_value"].values[0].values[0] for v in db.find_parameter_values()}
    steps = {key: list(value.values) for key, value in found.items() if key[0] in ("flow_t", "ramp_t")}
    assert steps == {("flow_t", here): [-8, 4], ("flow_t", other): [-1, -2], ("flow_t", second): [5, 6],
                     ("ramp_t", here): [12], ("ramp_t", other): [1], ("ramp_t", second): [1]}
    assert {key: value for key, value in found.items() if key not in steps} == {
        ("flow_annualized", here): -20, ("cf", here): 0.5, ("cf", other): 0.7}


def test_unknown_table_ignored(tmp_path):
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    s = StubS()
    results = {
        "unit_outputNode_dt_ee": _flow_df(),
        "some_unknown_table_xyz": pd.DataFrame(
            {"a": [1, 2]}, index=pd.Index([0, 1], name="x")),
    }
    # must not crash on the non-whitelisted table
    count = write_spinedb(tables(results), s, url, "scenA", "s1")
    assert count > 0

    with open_database_mapping(url) as db:
        # only the whitelisted table produced params
        flow = _read_value(db, "unit__node", ("u1", "n1"), "flow_t", "scenA")
        assert flow is not None
        # no entity class / param exists for the unknown table
        ec_names = {e["name"] for e in db.get_entity_class_items()}
        assert "some_unknown_table_xyz" not in ec_names


# ---------------------------------------------------------------------------
# Replay shim: tables with a single column (#5)
# ---------------------------------------------------------------------------

def test_process_names_and_nodes_of_tables_with_one_column():
    """A connection table with a single column still contributes its process and node, a set its processes, and one that is a
    total (no column label) nothing."""
    bare = pd.DataFrame([[1.0], [2.0]], index=_dt_index(), columns=pd.Index(["conn_only"], name="connection"))
    pair = pd.DataFrame([[3.0], [4.0]], index=_dt_index(),
                        columns=pd.MultiIndex.from_tuples([("conn_and_node", "nodeA")], names=["process", "node"]))
    members = pd.MultiIndex.from_tuples([("conn_of_a_set", "g")], names=["connection", "group"])
    results = tables({"connection_dt_eee": bare, "connection_leftward_dt_eee": pair, "connection_members": members,
                      "connection_total": pd.Series([1.0, 2.0], index=_dt_index())})
    assert set(_collect_process_names(results, _CONNECTION_PREFIX)) == {"conn_only", "conn_and_node", "conn_of_a_set"}
    assert _process_node_map(results, "leftward") == {"conn_and_node": "nodeA"}


# ---------------------------------------------------------------------------
# Replay shim: connection ends from the leftward / rightward results
# ---------------------------------------------------------------------------

def _conn_dir_df(direction_node):
    """connection_<direction>_dt_eee with one (process, node) column."""
    cols = pd.MultiIndex.from_tuples([direction_node], names=["process", "node"])
    return pd.DataFrame(
        {direction_node: [1.0, 1.0]}, index=_dt_index(), columns=cols,
    )


def test_replay_connection_ends_are_the_leftward_and_rightward_nodes():
    """The first node of a connection is its leftward node, the second its rightward node, whatever their names'
    text order (``west`` > ``battery``) and the flow direction."""
    results = {
        "connection_leftward_dt_eee": _conn_dir_df(("cBi", "west")),
        "connection_rightward_dt_eee": _conn_dir_df(("cBi", "battery")),
    }
    s = build_replay_s(tables(results))
    assert s.process_source.rows() == [("cBi", "west")]
    assert s.process_sink.rows() == [("cBi", "battery")]


# ---------------------------------------------------------------------------
# Concurrent cold-start safety on a shared results DB (#4)
# ---------------------------------------------------------------------------

def _ensure_worker(url: str) -> str:
    """Subprocess entry point: ensure the schema DB, return 'ok' or the error
    repr.  Module-level so it is picklable under the 'spawn' start method."""
    try:
        ensure_results_db(url)
        return "ok"
    except Exception as exc:  # noqa: BLE001
        return f"ERR:{type(exc).__name__}:{exc}"


def test_concurrent_cold_start_creates_one_valid_db(tmp_path):
    """Many processes cold-starting the SAME shared results DB must converge
    on ONE valid schema DB (the lock serializes the create; no temp clobbers a
    DB another process is using)."""
    url = "sqlite:///" + str(tmp_path / "shared_results.sqlite")
    ctx = mp.get_context("spawn")
    n = 6
    with ctx.Pool(n) as pool:
        outcomes = pool.map(_ensure_worker, [url] * n)
    assert all(o == "ok" for o in outcomes), f"worker failures: {outcomes}"

    # Exactly one DB file, valid schema, no leftover temp / lock churn that
    # would indicate a clobber.
    path = tmp_path / "shared_results.sqlite"
    assert path.exists()
    leftovers = list(tmp_path.glob(".results-*.sqlite.tmp"))
    assert not leftovers, f"leftover temp DBs: {leftovers}"
    with open_database_mapping(url) as db:
        assert len(db.get_entity_class_items()) == 14
        assert len(db.get_parameter_definition_items()) == N_PARAMETERS

    # The DB stays usable for an append after the concurrent create.
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df()}), StubS(), url,
                  "scenA", "s1")
    with open_database_mapping(url) as db:
        flow = _read_value(db, "unit__node", ("u1", "n1"), "flow_t", "scenA")
        assert flow is not None


# ---------------------------------------------------------------------------
# Regression: solve-level injection must key off NAMED 'period'/'time' levels,
# not positional index slots. Entity-first indexes (e.g. (unit, period, time))
# previously read the wrong levels and injected a blank solve on every row.
# ---------------------------------------------------------------------------

def _with_solve(index: pd.Index) -> ResultTable:
    """A table of one column on the rows *index*, with the solve level of :class:`StubS`."""
    df = pd.DataFrame({"v": [float(i + 1) for i in range(len(index))]}, index=index)
    return SolveLabels.of(StubS()).added_to(table(df), "unit_outputNode_dt_ee")


@pytest.mark.parametrize("order", ["pt", "ept"])
def test_solve_level_dt_index_orders(order):
    """(period, time)-first AND (entity, period, time)-first tables both get
    the correct per-(period,time) solve injected. ``s1`` is the only solve."""
    if order == "pt":
        idx = pd.MultiIndex.from_tuples(
            [("p2020", "t01"), ("p2020", "t02")],
            names=["period", "time"])
    else:  # entity-first
        idx = pd.MultiIndex.from_tuples(
            [("u1", "p2020", "t01"), ("u1", "p2020", "t02")],
            names=["unit", "period", "time"])
    assert _with_solve(idx).rows["solve"].to_list() == ["s1", "s1"]


@pytest.mark.parametrize("order", ["p", "ep"])
def test_solve_level_period_index_orders(order):
    """period-only AND (entity, period)-first tables both get the correct
    per-period solve injected."""
    if order == "p":
        idx = pd.Index(["p2020"], name="period")
    else:  # entity-first
        idx = pd.MultiIndex.from_tuples(
            [("u1", "p2020")], names=["unit", "period"])
    assert _with_solve(idx).rows["solve"].to_list() == ["s1"]


def test_solve_level_no_period_is_noop():
    """A table with no 'period' level is returned unchanged (no crash)."""
    idx = pd.MultiIndex.from_tuples(
        [("u1", "n1")], names=["unit", "node"])
    assert _with_solve(idx).rows.columns == ["unit", "node"]


# ---------------------------------------------------------------------------
# What the values of a table become: written by hand
# ---------------------------------------------------------------------------

class _TwoSolves(StubS):
    """The rolls r0 and r1 realize the steps of two periods, p10 before p5; r1 comes back for the last step."""

    def __init__(self):
        super().__init__()
        self.solve_period_time = _members([("r0", "p10", "t1"), ("r1", "p10", "t2"), ("r1", "p5", "t1"), ("r0", "p5", "t2")], "solve", "period", "time")
        self.solve_period = _members([("r0", "p10"), ("r1", "p10"), ("r1", "p5"), ("r0", "p5")], "solve", "period")


def _plain(value):
    """A Map as nested dicts, its keys in their order."""
    return {str(i): _plain(v) for i, v in zip(value.indexes, value.values)} if hasattr(value, "indexes") else value


TWO_PERIODS = pd.MultiIndex.from_tuples([("p10", "t1"), ("p10", "t2"), ("p5", "t1"), ("p5", "t2")], names=["period", "time"])


def test_values_by_solve_period_and_step(tmp_path):
    """Solves and periods in the order the rows have them (p10 before p5), a solve that comes back in the place it had first; an
    empty cell has no key, and neither has a solve or a period of empty cells only, nor an entity without a value."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    nothing = float("nan")
    flow = pd.DataFrame([[1.0, nothing, nothing], [2.0, 5.0, nothing], [nothing, 0.0, nothing], [-4.0, nothing, nothing]], index=TWO_PERIODS,
                        columns=pd.MultiIndex.from_tuples([("u1", "n1"), ("u1", "n2"), ("u2", "n1")], names=["unit", "node"]))
    write_spinedb(tables({"unit_outputNode_dt_ee": flow}), _TwoSolves(), url, "S", "s1")
    with open_database_mapping(url) as db:
        assert _plain(_read_value(db, "unit__node", ("u1", "n1"), "flow_t", "S")) == {
            "r0": {"p10": {"t1": 1.0}, "p5": {"t2": -4.0}}, "r1": {"p10": {"t2": 2.0}}}
        assert _plain(_read_value(db, "unit__node", ("u1", "n2"), "flow_t", "S")) == {"r1": {"p10": {"t2": 5.0}, "p5": {"t1": 0.0}}}
        assert _read_value(db, "unit__node", ("u2", "n1"), "flow_t", "S") is None


def test_a_text_table(tmp_path, monkeypatch):
    """The name of the worst outage of a group in each step: a value is a text, and a step without an outage has none."""
    monkeypatch.setitem(SPINEDB_OUTPUT_SPEC, "n_1_worst_outage_dt_e",
                        dict(ec="node", param="price_t", entity_dims=1, has_time=True, category=None))
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    worst = ResultTable(pl.DataFrame(TWO_PERIODS.to_list(), schema=["period", "time"], orient="row"), pl.DataFrame({"group": ["south", "north"]}),
                        pl.DataFrame({"a": ["line 1", None, "1.5", None], "b": pl.Series([None] * 4, dtype=pl.String)}), "n_1_worst_outage_dt_e")
    write_spinedb({worst.name: worst}, _TwoSolves(), url, "S", "s1")
    with open_database_mapping(url) as db:
        assert _plain(_read_value(db, "node", ("south",), "price_t", "S")) == {"r0": {"p10": {"t1": "line 1"}}, "r1": {"p5": {"t1": "1.5"}}}
        assert _read_value(db, "node", ("north",), "price_t", "S") is None


def test_the_database_form_of_a_value_is_that_of_spinedb_api():
    """The writer's maps convert each level once instead of twice; the bytes, and those of a second call, are those of ``Map``."""
    def nested(kind):
        steps = kind(["t1", "t2"], [1.5, "text"])
        return kind(["cost", "co2"], [kind(["r0"], [kind(["p10", "p5"], [steps, steps])]), kind(["r0"], [2.0])])

    ours = nested(_Map)
    assert ours.to_database() == nested(Map).to_database() == ours.to_database()


# ---------------------------------------------------------------------------
# Schema top-up on a pre-existing (stale) results DB.
#
# A results.sqlite built by an older FlexTool lags the current schema: the
# cold-start create short-circuits on the existing file, so additive params /
# classes never reach it and write_spinedb crashes referencing a missing def.
# ensure_results_db must detect the gap and top it up in place.
# ---------------------------------------------------------------------------

def _remove_param_def(url, ec, name):
    """Delete one parameter definition and commit; return its removal."""
    with open_database_mapping(url) as db:
        it = db.get_parameter_definition_item(entity_class_name=ec, name=name)
        assert it, f"expected {ec}/{name} to exist before removal"
        db.remove_item("parameter_definition", it["id"])
        db.commit_session("test: remove param def")


def test_top_up_restores_missing_param_def(tmp_path):
    """Regression: a stale DB missing node/cost_annualized is repaired in
    place (correct derived-unit description) and write_spinedb round-trips."""
    from flextool.process_outputs.write_spinedb import (
        _unit_tag,
        derived_param_unit_map,
    )

    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    ensure_results_db(url)

    # Simulate staleness: drop the param def a newer schema would add.
    _remove_param_def(url, "node", "cost_annualized")
    with open_database_mapping(url) as db:
        assert not db.get_parameter_definition_item(
            entity_class_name="node", name="cost_annualized")

    # Top-up restores it.
    ensure_results_db(url)
    expected_unit = _unit_tag(derived_param_unit_map()[("node", "cost_annualized")])
    with open_database_mapping(url) as db:
        it = db.get_parameter_definition_item(
            entity_class_name="node", name="cost_annualized")
        assert it, "top-up did not restore node/cost_annualized"
        assert it["description"].startswith(expected_unit), (
            f"restored description missing derived unit {expected_unit!r}: "
            f"{it['description']!r}")
        assert len(db.get_parameter_definition_items()) == N_PARAMETERS

    # End-to-end: the previously-crashing write now round-trips.
    s = StubS()
    write_spinedb(tables({"cost_node_annualized_d_ec": _cost_by_entity_df("node")}),
                  s, url, "scenD", "s1")
    with open_database_mapping(url) as db:
        val = _read_value(db, "node", ("n1",), "cost_annualized", "scenD")
        assert val is not None
        assert (val.get_value("commodity_cost")
                .get_value("s1").get_value("p2020") == 3.5)


def test_top_up_steady_state_no_write(tmp_path, monkeypatch):
    """A current DB is a genuine no-op: counts unchanged and import_data is
    never invoked (patched to fail if it were)."""
    import flextool.process_outputs.write_spinedb as ws

    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    ensure_results_db(url)
    with open_database_mapping(url) as db:
        ec_before = len(db.get_entity_class_items())
        pd_before = len(db.get_parameter_definition_items())

    def _boom(*a, **k):
        raise AssertionError("import_data must not be called on a current DB")

    monkeypatch.setattr(ws, "import_data", _boom)
    ensure_results_db(url)  # must not raise -> no write attempted

    with open_database_mapping(url) as db:
        assert len(db.get_entity_class_items()) == ec_before
        assert len(db.get_parameter_definition_items()) == pd_before


def test_top_up_restores_missing_entity_class(tmp_path):
    """A stale DB missing an entire entity class (and its param defs) is
    restored to the full schema."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    ensure_results_db(url)

    with open_database_mapping(url) as db:
        ec = db.get_entity_class_item(name="group")
        assert ec
        db.remove_item("entity_class", ec["id"])
        db.commit_session("test: remove entity class")
    with open_database_mapping(url) as db:
        assert not db.get_entity_class_item(name="group")
        assert not any(p["entity_class_name"] == "group"
                       for p in db.get_parameter_definition_items())

    ensure_results_db(url)
    with open_database_mapping(url) as db:
        assert db.get_entity_class_item(name="group")
        assert any(p["entity_class_name"] == "group"
                   for p in db.get_parameter_definition_items())
        assert len(db.get_entity_class_items()) == 14
        assert len(db.get_parameter_definition_items()) == N_PARAMETERS


def test_top_up_excludes_alternatives(tmp_path):
    """Top-up imports schema classes/params but NOT alternatives: user run
    alternatives are untouched and no spurious alternative is seeded."""
    url = "sqlite:///" + str(tmp_path / "results.sqlite")
    s = StubS()
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(42.0, 7.0)}), s, url,
                  "scenA", "s1")
    write_spinedb(tables({"unit_outputNode_dt_ee": _flow_df(99.0, 1.0)}), s, url,
                  "scenB", "s1")

    # Force a top-up by dropping a param def.
    _remove_param_def(url, "node", "cost_annualized")
    ensure_results_db(url)

    with open_database_mapping(url) as db:
        alt_names = {a["name"] for a in db.get_alternative_items()}
        assert alt_names == {"Base", "scenA", "scenB"}, (
            f"top-up disturbed alternatives: {alt_names}")
        assert db.get_parameter_definition_item(
            entity_class_name="node", name="cost_annualized")


@pytest.mark.platform  # the file lock is the platform's own
def test_concurrent_top_up_on_stale_shared_db(tmp_path):
    """Many processes topping up the SAME stale shared DB must converge on ONE
    top-up: the missing def is restored exactly once (no duplicate, no
    UNIQUE-violation), and no temp/held-lock detritus is left behind."""
    url = "sqlite:///" + str(tmp_path / "shared_results.sqlite")
    ensure_results_db(url)
    _remove_param_def(url, "node", "cost_annualized")
    with open_database_mapping(url) as db:
        assert len(db.get_parameter_definition_items()) == N_PARAMETERS - 1

    ctx = mp.get_context("spawn")
    n = 6
    with ctx.Pool(n) as pool:
        outcomes = pool.map(_ensure_worker, [url] * n)
    assert all(o == "ok" for o in outcomes), f"worker failures: {outcomes}"

    with open_database_mapping(url) as db:
        defs = db.get_parameter_definition_items(
            entity_class_name="node", name="cost_annualized")
        assert len(defs) == 1, f"expected exactly one def, got {len(defs)}"
        assert len(db.get_parameter_definition_items()) == N_PARAMETERS
        assert len(db.get_entity_class_items()) == 14

    # No leftover temp DBs; the sidecar lock (if present) is not held.
    assert not list(tmp_path.glob(".results-*.sqlite.tmp"))
    lock_path = tmp_path / "shared_results.sqlite.lock"
    if lock_path.exists() and sys.platform != "win32":
        import fcntl  # POSIX-only lock double-check; the top-up itself is portable
        with open(lock_path, "a", encoding="utf-8") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
