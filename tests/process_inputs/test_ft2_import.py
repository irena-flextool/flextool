"""FlexTool 2 (.xlsm) → FlexTool 4 importer, end to end.

The FT2 workbook is generated here with openpyxl in the 18-sheet FT2 layout
(the layout of ``InputData/*.xlsm`` in the FT2 distribution), so the test
needs no file outside the repository.  One small model, 24 hourly steps:

* node ``elec/nodeA``, demand 60 MW every step;
* ``coal`` (min load + startup cost), ``wind`` (cf profile);
* ``battery`` (charger / discharger, ``invested storage (MWh)`` = 20,
  ``max invest (MWh)`` = 100, ``storage start`` = 0.5);
* ``gas_mustrun``: 40 MW, ``fix unit generation`` = 1 with ts_unit
  ``fix_generation`` 0.5 / 0.6 alternating;
* ``engine``: 30 MW, ``use min generation`` / ``use max generation`` = 1
  with ts_unit ``min_generation`` 0.2 and ``max_generation`` 0.8;
* ``chp``: 20 MW back-pressure CHP on coal (efficiency 0.4) with output2
  ``heat/nodeH`` (heat demand 30 MW): output2 gt coeff 1.4, lt coeff 2.0 with
  lt constant 0.1, max capacity ratio 1.6;
* ``coal`` has availability 0.9 (FT2: capacity margin only);
* ``time_in_years`` = 24 / 8760, the hours the 24 steps cover.

Expected values come from the FT2 definitions (``flexModel.mod``
``fix_unit_generation`` / ``min_generation_ts`` / ``upwardLimitNotOnline``:
the ts value is a share of capacity), not from importer output:
must-run flow = share × 40 MW = 20 / 24 MW.  CHP (``flexModel.mod``
``output2_*_output1_times_x``, ``upwardLimitOutput2``, ``fueluse``): with
C = 20 MW, 1.4 × elec <= heat <= 2.0 × elec + 0.1 × C and heat <= 1.6 × C;
fuel = elec / 0.4 (output2 has no fuel and is outside the capacity limit).

An import writes data version 56 and migrates it to the current one, which takes ten times as long as the import.  So
three workbooks are imported once for many tests (``imported``, ``storage_imported``, ``sensitivity_imported``), and a
test with a workbook of its own that reads only the report and what the importer itself writes leaves the migration
out (``migrate=False``: the names are those of version 56).

One import is solved on a pull request (``test_imported_model_solves_with_must_run``).  The other solves, each of a
workbook of its own, are ``nightly_heavy``: they show that a mapping gives what FlexTool 2 gives; the mapping itself is
checked in a test that stays on the pull request.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest
from spinedb_api import Map

from flextool.process_inputs.write_old_flextool_to_db import (
    ImportReport,
    _require_master_workbook,
    import_old_flextool_xlsm,
)
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_handle import open_database_mapping

STEPS = [f"t{i:04d}" for i in range(24)]
FIX_SHARE = [0.5 if i % 2 == 0 else 0.6 for i in range(24)]

UNIT_TYPE_HEADER = [
    "unit type", "efficiency", "min load", "eff at min load",
    "ramp up (p.u. per min)", "ramp down (p.u. per min)", "O&M cost/MWh",
    "availability", "max reserve", "inertia constant (MWs/MW)",
    "fixed cost/kW/year", "inv.cost/kW", "inv.cost/kWh", "fixed kW/kWh ratio",
    "conversion eff", "startup cost", "min uptime (h)", "min downtime (h)",
    "eff charge", "self discharge loss", "lifetime", "interest", "annuity",
    "non synchronous",
]

UNITS_HEADER = [
    "unitGroup", "unit type", "fuel", "cf profile", "inflow", "input grid",
    "input node", "output grid", "output node", "capacity (MW)",
    "invested capacity (MW)", "max invest (MW)", "storage (MWh)",
    "invested storage (MWh)", "max invest (MWh)", "storage start",
    "storage finish", "reserve increase ratio", "use efficiency time series",
    "fix unit generation", "use min generation", "use max generation",
    "use min online", "inflow multiplier", "output2 grid", "output2 node",
    "output2 gt coeff", "output2 gt constant", "output2 lt coeff",
    "output2 lt constant", "output2_max_capacity_ratio",
    "fueluse increase eq x output2",
]


def _unit_type(name: str, **params: float) -> list:
    row = [name] + [None] * (len(UNIT_TYPE_HEADER) - 1)
    for key, value in params.items():
        row[UNIT_TYPE_HEADER.index(key)] = value
    return row


def _unit(**cols) -> list:
    row = [None] * len(UNITS_HEADER)
    for key, value in cols.items():
        row[UNITS_HEADER.index(key)] = value
    return row


def ft2_sheets() -> dict[str, list[list]]:
    """The sheets of the test workbook as rows (tests edit them before writing)."""
    master = [
        ["parameter", "value"],
        ["co2_cost", 0], ["loss_of_load_penalty", 10000],
        ["loss_of_reserves_penalty", 20000], ["lack_of_inertia_penalty", 30000],
        ["curtailment_penalty", 0], ["lack_of_capacity_penalty", 5000],
        ["time_in_years", 24 / 8760], ["time_period_duration", 60],
        ["reserve_duration", 0], ["use_capacity_margin", 0], ["use_online", 1],
        ["use_ramps", 0], ["use_non_synchronous", 0], ["use_inertia_limit", 0],
        ["mode_invest", 1], ["mode_dispatch", 1], ["print_duration", 0],
    ]
    unit_type = [
        UNIT_TYPE_HEADER,
        _unit_type("coal", **{"efficiency": 0.4, "min load": 0.3,
                              "eff at min load": 0.35, "O&M cost/MWh": 2,
                              "availability": 0.9, "startup cost": 50,
                              "lifetime": 40, "interest": 0.05}),
        _unit_type("wind", efficiency=1, availability=1, lifetime=25, interest=0.05),
        _unit_type("battery", **{"efficiency": 0.9, "eff charge": 0.9,
                                 "availability": 1, "inv.cost/kW": 300,
                                 "inv.cost/kWh": 100, "lifetime": 15,
                                 "interest": 0.05}),
        _unit_type("gas_mustrun", efficiency=0.5, availability=1),
        _unit_type("engine", efficiency=0.45, availability=1),
        _unit_type("chp", efficiency=0.4, availability=1),
    ]
    units = [
        UNITS_HEADER,
        _unit(**{"unit type": "coal", "fuel": "coal", "output grid": "elec",
                 "output node": "nodeA", "capacity (MW)": 100}),
        _unit(**{"unit type": "wind", "cf profile": "wind_A",
                 "output grid": "elec", "output node": "nodeA",
                 "capacity (MW)": 50}),
        _unit(**{"unit type": "battery", "output grid": "elec",
                 "output node": "nodeA", "capacity (MW)": 10,
                 "invested storage (MWh)": 20, "max invest (MWh)": 100,
                 "storage start": 0.5}),
        _unit(**{"unit type": "gas_mustrun", "fuel": "gas",
                 "output grid": "elec", "output node": "nodeA",
                 "capacity (MW)": 40, "fix unit generation": 1}),
        _unit(**{"unit type": "engine", "fuel": "gas", "output grid": "elec",
                 "output node": "nodeA", "capacity (MW)": 30,
                 "use min generation": 1, "use max generation": 1}),
        _unit(**{"unit type": "chp", "fuel": "coal", "output grid": "elec",
                 "output node": "nodeA", "capacity (MW)": 20,
                 "output2 grid": "heat", "output2 node": "nodeH",
                 "output2 gt coeff": 1.4, "output2 lt coeff": 2.0,
                 "output2 lt constant": 0.1,
                 "output2_max_capacity_ratio": 1.6}),
    ]
    return {
        "info": [["FlexTool 2 test workbook"]],
        "master": master,
        "nodeGroup": [["nodeGroup", "capacity margin (MW)", "non synchronous share",
                       "inertia limit (MWs)", "use ts_reserve", "use dynamic reserve"]],
        "gridNode": [
            ["grid", "node", "nodeGroup", "nodeGroup2", "nodeGroup3", "demand (MWh)",
             "import (MWh)", "capacity margin (MW)", "non synchronous share",
             "use ts_reserve", "use dynamic reserve", "print results"],
            ["elec", "nodeA", None, None, None, None, None, None, None, 0, 0, 1],
            ["heat", "nodeH", None, None, None, None, None, None, None, 0, 0, 1],
        ],
        "unit_type": unit_type,
        "fuel": [["fuel", "fuel (price/MWh)", "CO2 content (t/MWh)"],
                 ["coal", 10, 0.34], ["gas", 20, 0.2]],
        "unitGroup": [["unitGroup", "max invest MW", "min invest MW",
                       "max invest MWh", "min invest MWh", "print results"]],
        "units": units,
        "nodeNode": [["grid", "node1", "node2", "cap.rightward (MW)",
                      "cap.leftward (MW)", "invested capacity (MW)",
                      "max invest (MW)", "loss", "inv.cost/kW", "lifetime",
                      "interest", "annuity", "HVDC"]],
        "ts_cf": [[None, "cf_profile", "wind_A"], ["Time"]]
        + [[t, None, 0.3] for t in STEPS],
        "ts_inflow": [[None, "inflow"], ["time"]],
        "ts_energy": [[None, "grid", "elec", "heat"],
                      [None, "node", "nodeA", "nodeH"], ["time"]]
        + [[t, None, 60, 30] for t in STEPS],
        "ts_import": [[None, "grid"], [None, "node"], ["time"]],
        "ts_reserve_node": [[None, "node"], ["Time"]],
        "ts_reserve_nodeGroup": [[None, "nodeGroup"], ["Time"]],
        "ts_unit": [
            [None, "grid", "elec", "elec", "elec"],
            [None, "node", "nodeA", "nodeA", "nodeA"],
            [None, "unit", "gas_mustrun", "engine", "engine"],
            [None, "unit_ts_param", "fix_generation", "min_generation",
             "max_generation"],
            ["Time"],
        ] + [[t, None, FIX_SHARE[i], 0.2, 0.8] for i, t in enumerate(STEPS)],
        "ts_time": [["time", "in_use", "time_jump", "in_use_invest",
                     "time_jump_invest"]]
        + [[t, 1, 1, 1, 1] for t in STEPS],
    }


def write_workbook(path: Path, sheets: dict[str, list[list]]) -> Path:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)
    return path


def write_master_workbook(path: Path) -> Path:
    """An FT2 master workbook: no data sheets, one sensitivity that turns the
    capacity margin on (its v56 name was renamed at v65) and one that gives
    the CHP 5 MW of invested capacity."""
    return write_workbook(path, {
        "Getting Started": [["FlexTool 2"]],
        "Sensitivity definitions": [
            ["Scenario definitions master:", "Sheet", "use_capacity_margin"],
            ["Margin", "master", 1],
            [],
            ["Scenario definitions units:", "Sheet", "unittype", "output node",
             "invested capacity (MW)"],
            ["MoreChp", "units", "chp", "nodeA", 5],
            [],
        ],
    })


def _values(url: str, cls: str, param: str) -> dict[tuple[tuple[str, ...], str], object]:
    with open_database_mapping(url) as db:
        return {
            (tuple(pv["entity_byname"]), pv["alternative_name"]): pv["parsed_value"]
            for pv in db.get_items("parameter_value", entity_class_name=cls,
                                   parameter_definition_name=param)
        }


def _storage_active(url: str, name: str) -> dict[str, bool]:
    """``{alternative: active}`` of storage *name*."""
    with open_database_mapping(url) as db:
        return {ea["alternative_name"]: ea["active"]
                for ea in db.get_items("entity_alternative", entity_class_name="storage", entity_byname=(name,))}


def _sheets_with_margin() -> dict[str, list[list]]:
    sheets = ft2_sheets()
    sheets["nodeGroup"].append(["margin_group", 10, None, None, 0, 0])
    sheets["gridNode"][1][2] = "margin_group"
    return sheets


def _set_master(sheets: dict[str, list[list]], **values: float) -> None:
    """Set master parameters (``use_ramps=1`` …) of *sheets*."""
    for row in sheets["master"]:
        if row[0] in values:
            row[1] = values[row[0]]


@pytest.fixture(scope="module")
def imported_with_report(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, ImportReport]:
    folder = tmp_path_factory.mktemp("ft2_import")
    xlsm = write_workbook(folder / "model.xlsx", _sheets_with_margin())
    master = write_master_workbook(folder / "flexTool.xlsx")
    url = f"sqlite:///{folder / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, master=str(master), strict=True)
    assert not report.failed
    return url, report


@pytest.fixture(scope="module")
def imported(imported_with_report: tuple[str, ImportReport]) -> str:
    return imported_with_report[0]


#: Behaviour-change markers the migration writes on a fresh import of the
#: test workbook (the import removes them).  DESK CHECK of each against the
#: importer's v56 mapping -- does the change alter what an FT2 input means?
#: * storage_default_fix_nothing: yes, the v56 default fix_start becomes
#:   fix_nothing.  The importer always writes storage_start_end_method, so the
#:   imported meaning does not depend on the default (test_storage_start_finish).
#: * user_constraint_prebuilt_nets_retirements: the CHP rows use
#:   constraint_cumulative_pre_built_capacity_coeff, which now nets earlier
#:   retirements; the importer writes no retirement (FT2 has none) -> n/a.
#: * dc_power_flow_lines_beside_dc_links, price_ladder_periods_from_solve_periods,
#:   construction_lead_time_commissioning, coarse_process_flows,
#:   stochastic_branch_period_years, ramp_branch_point_shutdown_once,
#:   retirement_of_existing_capacity_only: the importer writes no DC power flow,
#:   price ladder, lead time, new_stepduration, stochastics or retirement -> n/a.
#: * chained_solve_costs_from_run_start: cost reporting of an FT4 solve chain,
#:   not the meaning of an input -> n/a.
#: * acceptance_ceiling_follows_tolerance: solver acceptance -> n/a.
#: * capacity_margin_counts_by_flow: written because the importer maps an FT2
#:   capacity_margin_MW to capacity_margin_method absolute (margin_group).  The
#:   new counting is FT2's own (flexModel capacityMarginNodeGroup): units at
#:   availability x capacity, the other units and transfers by their flow,
#:   exports on the demand side.  It is the pre-v79 counting that differed
#:   from FT2, so a new import has nothing to warn about -> removed like the rest.
#: * lifetime_method_written (v86): the importer writes a
#:   lifetime (lifetime_technical from v81) on the units, storages and
#:   connections and no lifetime_method; v86 writes reinvest_automatic there,
#:   the default the import was made under (FT2 pays the annuity for ever, it
#:   retires nothing at the end of life), so the imported meaning is unchanged
#:   and a new import has nothing to warn about -> removed like the rest.
#: The data-dependent markers (storage_fix_method_rewritten,
#: solve_step_series_combined, energy_margin_adder_per_original_step,
#: ladder_tier_labels_as_written, unnamed_maps_read_per_depth) are NOT written:
#: the importer gives every storage its method and writes no step series,
#: energy margin, ladder or unnamed map.  A marker added by a later migration
#: fails this test: desk-check it the same way, then add it here.
EXPECTED_MARKERS = sorted("flextool_behaviour_change:" + name for name in (
    "acceptance_ceiling_follows_tolerance", "annuity_timing", "capacity_margin_counts_by_flow",
    "chained_solve_costs_from_run_start",
    "coarse_process_flows", "construction_lead_time_commissioning",
    "dc_power_flow_lines_beside_dc_links", "lifetime_method_written", "price_ladder_periods_from_solve_periods",
    "ramp_branch_point_shutdown_once", "retirement_of_existing_capacity_only",
    "stochastic_branch_period_years", "storage_default_fix_nothing",
    "user_constraint_prebuilt_nets_retirements",
))


def test_import_reaches_current_version_without_markers(
    imported_with_report: tuple[str, ImportReport],
) -> None:
    imported, report = imported_with_report
    with open_database_mapping(imported) as db:
        version = db.get_parameter_definition_item(entity_class_name="model", name="version")
        from spinedb_api import from_database
        assert int(from_database(version["default_value"], version["default_type"])) == FLEXTOOL_DB_VERSION
        markers = [md["name"] for md in db.get_items("metadata")
                   if str(md["name"]).startswith("flextool_behaviour_change:")]
    assert markers == []
    assert report.markers_removed == EXPECTED_MARKERS



def test_lifetime_lands_under_the_current_name(imported: str) -> None:
    """The importer writes its frozen v56 name ``lifetime``; the migration carries it to ``lifetime_technical``
    (v81) with the workbook's values (unit types coal 40, wind 25; the battery's 15 on its storage, moved there at
    v85), and no pre-v81 / pre-v82 definition is left."""
    with open_database_mapping(imported) as db:
        definitions = {(d["entity_class_name"], d["name"]) for d in db.get_items("parameter_definition")}
    for cls in ("unit", "connection", "node", "storage"):
        assert (cls, "lifetime") not in definitions
        assert (cls, "salvage_value") not in definitions
    assert ("model", "inflation_rate") not in definitions
    units = {name[0]: value for (name, _alt), value in _values(imported, "unit", "lifetime_technical").items()}
    storages = list(_values(imported, "storage", "lifetime_technical").values())
    assert (units.get("coal_nodeA"), units.get("wind_nodeA"), storages) == (40, 25, [15])

def test_invested_storage_is_existing_beside_max_invest(imported: str) -> None:
    # FT2 storage capacity = storage + invested storage (20) + v_investStorage
    # with v_investStorage <= max invest (100) (flexModel.mod stateLimit).  The import writes the node's existing
    # 20 (no virtual_unitsize); the v85 migration reads it as a capacity: one unit of 20 MWh.
    storage = ("battery_nodeA_storage",)
    assert _values(imported, "storage", "unit_size_energy")[(storage, "base")] == 20
    assert _values(imported, "storage", "number_of_existing_storages")[(storage, "base")] == 1
    assert _values(imported, "storage", "invest_max_total")[(storage, "base")] == 100
    assert (storage, "base") not in _values(imported, "storage", "invest_min_total")
    assert _values(imported, "storage", "storage_method")[(storage, "base")] == "node_is_the_storage"
    assert _values(imported, "node", "node_type")[(storage, "base")] == "balance"
    assert _storage_active(imported, storage[0]) == {"base": True}


def test_invested_capacity_sensitivity_adds_to_capacity(imported: str) -> None:
    # Scenario MoreChp: invested capacity 5 on the 20 MW CHP -> C = 25 MW.
    existing = _values(imported, "unit", "existing")
    assert existing[(("chp_nodeA",), "base")] == 20
    assert existing[(("chp_nodeA",), "MoreChp")] == 25
    assert _values(imported, "unit", "invest_min_total") == {}


#: (storage start, storage finish) -> FT2 meaning (flexModel.mod stateStart,
#: stateEnd, storageBalance: a non-zero value fixes the state at that share of
#: the capacity, 0 / empty fixes nothing; the balance wraps unless both are set).
STORAGE_CASES = {
    "st_start": ((0.5, None), "fix_start", "bind_within_solve", 0.5, None),
    "st_zero": ((0, None), "fix_nothing", "bind_within_solve", None, None),
    "st_finish": ((None, 0.4), "fix_end", "bind_within_solve", None, 0.4),
    "st_both": ((0.5, 0.4), "fix_start_end", "bind_forward_only", 0.5, 0.4),
}


@pytest.fixture(scope="module")
def storage_imported(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, ImportReport]:
    """The test workbook with more storages, each a unit type of its own on nodeA:

    * those of :data:`STORAGE_CASES`: 10 MW, 20 MWh;
    * ``bat4h``, ``bat_mw`` and ``bat_mwh`` with a kW/kWh ratio of 0.25 and a max invest of 10 MW and 40 MWh, of 10 MW
      only and of 40 MWh only; ``bat_free`` without a ratio or a cost per kWh, 10 MW and 40 MWh.  Scenarios BigMW
      (``bat_mw`` max invest 20 MW) and BigMWh (``bat_mwh`` 80 MWh);
    * ``bat_group``: 10 MW, invested storage 20 MWh, no max invest of its own, in unitGroup BatGroup (max invest MW 10,
      MWh 30).  Scenarios NoGroupMax (the group's max invest MW 0) and OwnMax (its own max invest (MW) 5);
    * ``hydro``: 50 MW, storage 10 MWh and an inflow, max invest (MW) 20, a kW/kWh ratio of 0.5, in unitGroup
      HydroGroup (max invest MWh 30).

    ``eff charge`` is 0.9, of ``bat_free`` 3.  ``peaker`` is no storage: 10 MW, no max invest of its own, in unitGroup
    PeakGroup (max invest MW 25)."""
    sheets = ft2_sheets()

    def storage(name: str, unit_type: dict, **unit) -> None:
        sheets["unit_type"].append(_unit_type(name, **{"efficiency": 0.9, "eff charge": 0.9, "availability": 1,
                                                       **unit_type}))
        sheets["units"].append(_unit(**{"unit type": name, "output grid": "elec", "output node": "nodeA", **unit}))

    for name, ((start, finish), *_rest) in STORAGE_CASES.items():
        storage(name, {}, **{"capacity (MW)": 10, "storage (MWh)": 20, "storage start": start,
                             "storage finish": finish})
    tied = {"inv.cost/kW": 300, "fixed kW/kWh ratio": 0.25}
    storage("bat4h", tied, **{"max invest (MW)": 10, "max invest (MWh)": 40})
    storage("bat_mw", tied, **{"max invest (MW)": 10})
    storage("bat_mwh", tied, **{"max invest (MWh)": 40})
    storage("bat_free", {"inv.cost/kW": 300, "eff charge": 3}, **{"max invest (MW)": 10, "max invest (MWh)": 40})
    storage("bat_group", {"inv.cost/kW": 300, "inv.cost/kWh": 100},
            **{"unitGroup": "BatGroup", "capacity (MW)": 10, "invested storage (MWh)": 20})
    sheets["unitGroup"].append(["BatGroup", 10, None, 30, None, None])
    sheets["unit_type"].append(_unit_type("hydro", **{"efficiency": 1, "availability": 1, "inv.cost/kWh": 1,
                                                      "fixed kW/kWh ratio": 0.5}))
    sheets["units"].append(_unit(**{"unitGroup": "HydroGroup", "unit type": "hydro", "inflow": "river",
                                    "output grid": "elec", "output node": "nodeA", "capacity (MW)": 50,
                                    "storage (MWh)": 10, "max invest (MW)": 20}))
    sheets["unitGroup"].append(["HydroGroup", None, None, 30, None, None])
    sheets["unit_type"].append(_unit_type("peaker", **{"efficiency": 1, "availability": 1, "inv.cost/kW": 1}))
    sheets["units"].append(_unit(**{"unitGroup": "PeakGroup", "unit type": "peaker", "fuel": "gas",
                                    "output grid": "elec", "output node": "nodeA", "capacity (MW)": 10}))
    sheets["unitGroup"].append(["PeakGroup", 25, None, None, None, None])
    sheets["ts_inflow"] = [[None, "inflow", "river"], ["time"]] + [[t, None, 5] for t in STEPS]
    folder = tmp_path_factory.mktemp("ft2_storage")
    xlsm = write_workbook(folder / "model.xlsx", sheets)
    master = write_workbook(folder / "flexTool.xlsx", {"Sensitivity definitions": [
        ["Scenario definitions units:", "Sheet", "unittype", "output node", "max invest (MW)", "max invest (MWh)"],
        ["BigMW", "units", "bat_mw", "nodeA", 20, None],
        ["BigMWh", "units", "bat_mwh", "nodeA", None, 80],
        ["OwnMax", "units", "bat_group", "nodeA", 5, None], [],
        ["Scenario definitions unitGroup:", "Sheet", "unitGroup", "max invest MW"],
        ["NoGroupMax", "unitGroup", "BatGroup", 0], []]})
    url = f"sqlite:///{folder / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, master=str(master), strict=True)
    assert not report.failed
    return url, report


@pytest.mark.parametrize("unit_type", list(STORAGE_CASES))
def test_storage_start_finish(storage_imported: tuple[str, ImportReport], unit_type: str) -> None:
    # Before C-7: a start of 0 was written and fixed the state at 0, a finish
    # was not read, and both set kept the wrap (bind_within_solve).  A start
    # alone was already right after migration (v77 kept fix_start for a node
    # with its own start value).
    url, _ = storage_imported
    _, method, binding, start, finish = STORAGE_CASES[unit_type]
    storage = (f"{unit_type}_nodeA_storage",)
    key = (storage, "base")
    assert _values(url, "storage", "storage_start_end_method")[key] == method
    assert _values(url, "storage", "storage_binding_method")[key] == binding
    assert _values(url, "storage", "storage_state_start").get(key) == start
    assert _values(url, "storage", "storage_state_end").get(key) == finish


def test_storage_kw_per_kwh_link_follows_ft2(storage_imported: tuple[str, ImportReport]) -> None:
    # FT2 investStorage_kW_per_kWh: v_invest (MW) = ratio x v_investStorage
    # (MWh).  Ratio 0.25 (a 4 h storage): discharger invest - 0.25 x storage
    # invest = 0 (before: 0.25 x MW - MWh = 0, a 1/16 h storage).
    url, _ = storage_imported
    link = "bat4h_nodeA_storage_link"
    coeff = _values(url, "unit", "constraint_invested_capacity_coeff")
    discharger = coeff[(("bat4h_nodeA_discharger",), "base")]
    assert dict(zip(discharger.indexes, discharger.values))[link] == 1.0
    storage = _values(url, "storage", "constraint_energy_invested_capacity_coeff")[(("bat4h_nodeA_storage",), "base")]
    assert dict(zip(storage.indexes, storage.values)) == {link: -0.25}


def test_charging_is_limited_by_its_efficiency_on_the_storage_side(
    storage_imported: tuple[str, ImportReport],
) -> None:
    """FT2 limits the grid side of the charging to the capacity (flexModel.mod 639-645, v_charge <= capacity); the
    storage gets eff charge times that.  A unit's capacity here is on its output, the storage side, so the limit there
    is 0.9 of the capacity, and 3 of it with ``eff charge`` 3."""
    url, _ = storage_imported
    limit = _values(url, "unit__outputNode", "capacity_max_coeff")
    assert {name: limit[((f"{name}_nodeA_charger", f"{name}_nodeA_storage"), "base")]
            for name in ("st_start", "bat4h", "bat_free")} == {"st_start": 0.9, "bat4h": 0.9, "bat_free": 3.0}


def test_a_unit_group_counts_a_storage_unit_once_and_its_storage_apart(
    storage_imported: tuple[str, ImportReport],
) -> None:
    """FT2 maximum_MW_unitGroup sums v_invest of the group's units, a storage unit once: of the charger and the
    discharger only one is a member.  maximum_MWh_unitGroup sums v_investStorage, also of an inflow unit with a storage
    (257-266, 316): a group of the storage nodes, with the MWh maximum.  A unit without a max invest of its own whose
    group has one may invest without a limit of its own (247-255)."""
    url, report = storage_imported
    with open_database_mapping(url) as db:
        units = {tuple(e["entity_byname"]) for e in db.get_items("entity", entity_class_name="group__unit")}
        nodes = {tuple(e["entity_byname"]) for e in db.get_items("entity", entity_class_name="group__node")}
    assert units == {("BatGroup", "bat_group_nodeA_discharger"), ("HydroGroup", "hydro_nodeA"),
                     ("PeakGroup", "peaker_nodeA")}
    assert {n for n in nodes if n[0].endswith("_storage")} == {
        ("BatGroup_storage", "bat_group_nodeA_storage"), ("HydroGroup_storage", "hydro_nodeA_storage")}
    maximum = {name[0]: v for (name, alt), v in _values(url, "group", "invest_max_total").items() if alt == "base"}
    assert (maximum["BatGroup"], maximum["BatGroup_storage"], maximum["HydroGroup_storage"], maximum["PeakGroup"]) == (
        10.0, 30.0, 30.0, 25.0)
    assert _values(url, "unit", "invest_method")[(("peaker_nodeA",), "base")] == "invest_total"
    assert _values(url, "unit", "invest_max_total")[(("peaker_nodeA",), "base")] == float("inf")
    assert _values(url, "storage", "invest_cost_energy")[(("hydro_nodeA_storage",), "base")] == 1.0
    assert not any(u.sheet == "unitGroup" for u in report.unmapped)


def test_must_run_and_generation_limits_become_profiles(imported: str) -> None:
    methods = _values(imported, "unit__node__profile", "profile_method")
    assert methods[(("gas_mustrun_nodeA", "nodeA", "gas_mustrun_nodeA_fix_generation"), "base")] == "fixed"
    assert methods[(("engine_nodeA", "nodeA", "engine_nodeA_min_generation"), "base")] == "lower_limit"
    assert methods[(("engine_nodeA", "nodeA", "engine_nodeA_max_generation"), "base")] == "upper_limit"
    profiles = _values(imported, "profile", "profile")
    fixed = profiles[(("gas_mustrun_nodeA_fix_generation",), "base")]
    assert isinstance(fixed, Map)
    assert list(fixed.indexes) == STEPS
    assert list(fixed.values) == FIX_SHARE
    assert set(profiles[(("engine_nodeA_min_generation",), "base")].values) == {0.2}
    assert set(profiles[(("engine_nodeA_max_generation",), "base")].values) == {0.8}


def test_sensitivity_survives_migration(imported: str) -> None:
    # Written as v56 has_capacity_margin = yes and capacity_margin, then migrated (v65 rename to
    # capacity_margin_method manual, v80 to absolute and capacity_margin_absolute).
    methods = _values(imported, "group", "capacity_margin_method")
    assert (("margin_group",), "Margin") in methods
    assert methods[(("margin_group",), "Margin")] == "absolute"
    assert (("margin_group",), "Margin") in _values(imported, "group", "capacity_margin_absolute")


def test_existing_current_version_target_refused(imported: str, tmp_path: Path) -> None:
    xlsm = write_workbook(tmp_path / "model.xlsx", ft2_sheets())
    with pytest.raises(ValueError, match=f"version {FLEXTOOL_DB_VERSION}"):
        import_old_flextool_xlsm(str(xlsm), imported, purge=False)


def test_non_flextool_database_target_refused_and_kept(tmp_path: Path) -> None:
    target = tmp_path / "other.sqlite"
    url = f"sqlite:///{target}"
    with open_database_mapping(url, create=True) as db:
        db.add_entity_class(name="thing")
        db.commit_session("a user's database")
    xlsm = write_workbook(tmp_path / "model.xlsx", ft2_sheets())
    with pytest.raises(ValueError, match="not a FlexTool database"):
        import_old_flextool_xlsm(str(xlsm), url)
    assert target.exists()


def test_master_workbook_rejected(tmp_path: Path) -> None:
    master = write_master_workbook(tmp_path / "flexTool.xlsx")
    with pytest.raises(ValueError, match="master workbook.*--master"):
        import_old_flextool_xlsm(str(master), f"sqlite:///{tmp_path / 'x.sqlite'}")
    assert not (tmp_path / "x.sqlite").exists()


def test_chp_output2_rows_follow_ft2(imported: str) -> None:
    # FT2 rows with C = capacity + invested capacity + v_invest (hand values
    # from flexModel.mod):  heat - 1.4 elec >= 0;  heat - 2.0 elec - 0.1 C <= 0;
    # heat - 1.6 C <= 0.  C is the capacity in service: pre-built (existing,
    # and what an earlier solve invested) + invested in the solve, so the
    # constants are 0.
    chp, elec, heat = "chp_nodeA", ("chp_nodeA", "nodeA"), ("chp_nodeA", "nodeH")
    sense = _values(imported, "constraint", "sense")
    constant = _values(imported, "constraint", "constant")
    rows = {"gt": ("greater_than", 0.0), "lt": ("less_than", 0.0),
            "output2_max": ("less_than", 0.0)}
    for suffix, (row_sense, row_constant) in rows.items():
        key = ((f"{chp}_{suffix}",), "base")
        assert sense[key] == row_sense
        assert constant[key] == pytest.approx(row_constant)
    flow = _values(imported, "unit__outputNode", "constraint_flow_coeff")
    assert dict(zip(flow[(heat, "base")].indexes, flow[(heat, "base")].values)) == {
        f"{chp}_gt": 1.0, f"{chp}_lt": 1.0, f"{chp}_output2_max": 1.0}
    assert dict(zip(flow[(elec, "base")].indexes, flow[(elec, "base")].values)) == {
        f"{chp}_gt": -1.4, f"{chp}_lt": -2.0}
    for param in ("constraint_cumulative_pre_built_capacity_coeff",
                  "constraint_invested_capacity_coeff"):
        coeffs = _values(imported, "unit", param)[((chp,), "base")]
        assert dict(zip(coeffs.indexes, coeffs.values)) == pytest.approx(
            {f"{chp}_lt": -0.1, f"{chp}_output2_max": -1.6})
    # output2 has no fuel and is outside the capacity limit in FT2.
    coeff = _values(imported, "unit__outputNode", "conversion_flow_coeff")
    assert coeff[(heat, "base")] == 0.0
    assert (elec, "base") not in coeff


def test_availability_is_not_a_dispatch_derating(
    imported_with_report: tuple[str, ImportReport],
) -> None:
    # FT2 uses availability only in the capacity margin (flexModel.mod
    # capacityMarginNode); FT4 unit.availability would derate every flow.
    imported, report = imported_with_report
    assert _values(imported, "unit", "availability") == {}
    found = {(u.sheet, u.column): u.entities for u in report.unmapped}
    assert found[("unit_type", "availability")] == ["coal_nodeA 0.9"]


def test_time_in_years_matching_the_steps_is_not_reported(
    imported_with_report: tuple[str, ImportReport],
) -> None:
    # The workbook has time_in_years = 24 / 8760: the 24 steps of 1 h.
    _, report = imported_with_report
    assert not [u for u in report.unmapped if u.column.startswith("time_in_years")]


def test_report_lists_untranslated_inputs(tmp_path: Path) -> None:
    sheets = ft2_sheets()
    master = {row[0]: row for row in sheets["master"]}
    master["time_in_years"][1] = 1  # 24 h counted as one year
    master["curtailment_penalty"][1] = 100
    sheets["unit_type"].append(_unit_type("heat_pump", **{"conversion eff": 3}))
    sheets["units"].append(_unit(**{
        "unit type": "heat_pump", "input grid": "elec", "input node": "nodeA",
        "output grid": "elec", "output node": "nodeA", "capacity (MW)": 5,
        "use min generation": 1}))
    col = UNITS_HEADER.index
    sheets["units"][1][col("use min online")] = 1  # coal
    sheets["units"][2][col("use max generation")] = 1  # wind: has a cf profile
    sheets["units"][1][col("use min generation")] = 1  # coal: no series
    sheets["units"][3][col("fix unit generation")] = 1  # battery: storage
    # ts_unit min_online of a unit whose flag is 0: FT2 ignores it.
    for i, row in enumerate(sheets["ts_unit"]):
        row.append(["elec", "nodeA", "engine", "min_online", None][i] if i < 5 else 0.3)
    # cf in use only in the first half (dispatch): FT2 mean scaling 0.3 / 0.2.
    cf = sheets["ts_cf"]
    for i, row in enumerate(cf[2:]):
        row[2] = 0.2 if i < 12 else 0.4
    for i, row in enumerate(sheets["ts_time"][1:]):
        row[1] = 1 if i < 12 else 0
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    report = import_old_flextool_xlsm(str(xlsm), f"sqlite:///{tmp_path / 'm.sqlite'}", migrate=False)
    found = {(u.sheet, u.column): u for u in report.unmapped}

    first = report.unmapped[0]
    assert first.column == "time_in_years = 1"
    # FT2 weighs operating costs by 1 h / 1 year per step, FT4 by
    # 1 h / (24 h / 8760 h) per step: 8760 / 24 = 365 times more.
    assert "365 times" in first.reason
    assert ("master", "curtailment penalty") in found
    assert found[("unit_type", "conversion eff")].entities == ["heat_pump"]
    assert found[("units", "use min online")].entities == ["coal_nodeA"]
    assert "min_online" not in {column for sheet, column in found if sheet == "ts_unit"}
    by_unit = {(u.column, tuple(u.entities)): u.reason for u in report.unmapped
               if u.sheet == "units"}
    assert "ignores the maximum generation" in by_unit[("use max generation", ("wind_nodeA",))]
    assert "no 'min_generation' series" in by_unit[("use min generation", ("coal_nodeA",))]
    assert "storage unit" in by_unit[("fix unit generation", ("battery_nodeA",))]
    assert "minimum on the input flow" in by_unit[("use min generation", ("heat_pump_nodeA",))]
    assert "1.5 in the dispatch run" in found[("ts_cf", "wind_A")].reason
    text = report.format()
    assert "These FlexTool 2 inputs were not carried over" in text
    assert "Time and costs:" in text and "Units:" in text
    assert "FT2" not in text and "FT4" not in text


def test_require_master_workbook_rejects_an_input_file(tmp_path: Path) -> None:
    xlsm = write_workbook(tmp_path / "model.xlsx", ft2_sheets())
    with pytest.raises(ValueError, match="not a FlexTool 2 master workbook"):
        _require_master_workbook(str(xlsm))


@pytest.mark.solver
def test_imported_model_solves_with_must_run(
    imported: str,
    test_solver_config_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import polars as pl

    from flextool.engine import run_chain_from_db

    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
    monkeypatch.chdir(tmp_path)
    steps = run_chain_from_db(imported, "base", work_folder=tmp_path,
                              solver_config_dir=test_solver_config_dir)
    assert steps and all(step.optimal for step in steps.values())
    raw = tmp_path / "output_raw"
    flow = pl.read_parquet(raw / "v_flow__dispatch_p2020.parquet")
    # v_flow is per unit of unitsize; without virtual_unitsize the unitsize is
    # the existing capacity (40 MW), so MW = v_flow * 40.
    must_run = flow["('gas_mustrun_nodeA', 'gas_market', 'nodeA')"] * 40
    assert must_run.to_list() == pytest.approx([40 * s for s in FIX_SHARE], abs=1e-6)
    engine = flow["('engine_nodeA', 'gas_market', 'nodeA')"] * 30
    assert engine.min() >= 0.2 * 30 - 1e-6 and engine.max() <= 0.8 * 30 + 1e-6
    # CHP (C = 20 MW, unitsize 20): heat meets the 30 MW demand,
    # 1.4 elec <= heat <= 2 elec + 2, and fuel = elec / 0.4 (no heat fuel).
    chp_elec = flow["('chp_nodeA', 'chp_nodeA', 'nodeA')"] * 20
    chp_heat = flow["('chp_nodeA', 'chp_nodeA', 'nodeH')"] * 20
    chp_fuel = flow["('chp_nodeA', 'coal_market', 'chp_nodeA')"] * 20
    assert chp_heat.to_list() == pytest.approx([30.0] * 24, abs=1e-6)
    assert ((chp_heat - 1.4 * chp_elec).min()) >= -1e-6
    assert ((2.0 * chp_elec + 2.0 - chp_heat).min()) >= -1e-6
    assert chp_fuel.to_list() == pytest.approx((chp_elec / 0.4).to_list(), abs=1e-6)
    for slack in ("vq_state_up", "vq_state_down"):
        slacks = pl.read_parquet(raw / f"{slack}__dispatch_p2020.parquet")
        for node in ("nodeA", "nodeH"):
            assert slacks[node].abs().max() == pytest.approx(0.0, abs=1e-9)


def test_invested_capacity_without_capacity_is_not_counted_twice(tmp_path: Path) -> None:
    """FT2 capacity C = capacity + invested capacity + v_invest (flexModel.mod).  With
    ``capacity (MW)`` empty and ``invested capacity (MW)`` = 25, C = 25 MW: existing
    25 and no investment (before: existing 25 and a forced 25 MW investment).  The
    CHP's output2 row ``heat <= 1.6 C`` has constant 0 and -1.6 on the capacity in
    service (hand values).  The annuity report line lists only the peaker: the CHP
    has no investment cost, so FT2 adds no annuity for it."""
    sheets = ft2_sheets()
    sheets["unit_type"].append(_unit_type("peaker", **{
        "efficiency": 0.4, "availability": 1, "inv.cost/kW": 500}))
    sheets["unit_type"].append(_unit_type("chp_new", efficiency=0.4, availability=1))
    sheets["units"].append(_unit(**{
        "unit type": "peaker", "fuel": "gas", "output grid": "elec",
        "output node": "nodeA", "invested capacity (MW)": 25}))
    sheets["units"].append(_unit(**{
        "unit type": "chp_new", "fuel": "coal", "output grid": "elec",
        "output node": "nodeA", "invested capacity (MW)": 25,
        "output2 grid": "heat", "output2 node": "nodeH",
        "output2_max_capacity_ratio": 1.6}))
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, strict=True, migrate=False)

    existing = _values(url, "unit", "existing")
    for unit in ("peaker_nodeA", "chp_new_nodeA"):
        assert existing[((unit,), "base")] == 25
        assert ((unit,), "base") not in _values(url, "unit", "invest_method")
    assert existing[(("coal_nodeA",), "base")] == 100
    chp = "chp_new_nodeA"
    assert _values(url, "constraint", "constant")[((f"{chp}_output2_max",), "base")] == pytest.approx(0.0)
    coeffs = _values(url, "unit", "constraint_cumulative_pre_built_capacity_coeff")[((chp,), "base")]
    assert dict(zip(coeffs.indexes, coeffs.values)) == pytest.approx({f"{chp}_output2_max": -1.6})
    found = {(u.sheet, u.column): u for u in report.unmapped}
    assert found[("units", "invested capacity (MW)")].entities == ["peaker_nodeA"]
    assert "annuity" in found[("units", "invested capacity (MW)")].reason


def test_output2_report_lines(tmp_path: Path) -> None:
    """An output2 without rows is free; constants of the older MW-form workbook are
    read as MW, and the report says so in 'How some inputs were read'."""
    sheets = ft2_sheets()
    sheets["units"][0] = UNITS_HEADER + ["output2 max capacity (MW)"]
    for row in sheets["units"][1:]:
        row.append(None)
    sheets["units"][-1][-1] = 800
    sheets["units"][-1][UNITS_HEADER.index("output2 gt constant")] = -100
    sheets["unit_type"].append(_unit_type("chp_free", efficiency=0.4, availability=1))
    sheets["units"].append(_unit(**{
        "unit type": "chp_free", "fuel": "coal", "output grid": "elec",
        "output node": "nodeA", "capacity (MW)": 10,
        "output2 grid": "heat", "output2 node": "nodeH"}) + [None])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'm.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, migrate=False)
    # heat >= 1.4 elec - 100 MW and heat <= 2.0 elec + 0.1 MW: the constants as they are, no term of the capacity.
    constant = _values(url, "constraint", "constant")
    assert (constant[(("chp_nodeA_gt",), "base")], constant[(("chp_nodeA_lt",), "base")]) == (-100.0, 0.1)
    for param in ("constraint_cumulative_pre_built_capacity_coeff", "constraint_invested_capacity_coeff"):
        rows = _values(url, "unit", param).get((("chp_nodeA",), "base"))
        assert rows is None or not {"chp_nodeA_gt", "chp_nodeA_lt"} & set(rows.indexes)
    found = {(u.sheet, u.column): u for u in report.unmapped}
    assert ("units", "output2 eq / gt / lt constant") not in found
    mw = [a for a in report.assumptions if "output2 eq / gt / lt constant" in a]
    assert len(mw) == 1 and "read as MW" in mw[0] and mw[0].endswith(": chp_nodeA.")
    free = found[("units", "output2 grid / node")]
    assert free.entities == ["chp_free_nodeA"]
    assert "free" in free.reason


# The units sheet of an older FT2 workbook: 'output2 max capacity (MW)' in place
# of 'output2 max capacity ratio', and the output2 constants are MW.
OLD_UNITS_HEADER = [
    "output2 max capacity (MW)" if h == "output2_max_capacity_ratio" else h
    for h in UNITS_HEADER] + ["output2 eq coeff", "output2 eq constant"]


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_old_header_output2_constants_are_mw(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older workbook (header 'output2 max capacity (MW)'): the CHP (20 MW) has
    heat = 1.0 elec + 5,  heat >= 1.0 elec - 4  and  heat <= 0 elec + 20, all
    constants in MW, and a plain cap heat <= 800 MW.  The LP rows have the MW
    values as their bounds and no capacity term.  Hand solve: CHP heat has no
    fuel and saves the gas boiler's 20 / 0.9 per MWh, CHP elec costs 10 / 0.4
    = 25 per MWh against 27 for the coal unit, so the CHP runs to the heat
    bound: heat 20 MW (binding), elec 15, fuel 15 / 0.4 = 37.5; the boiler
    makes the other 10 MW of the 30 MW heat demand.  Before: the constants
    were multiplied by the capacity (heat = elec + 100 > the demand)."""
    import polars as pl

    from flextool.engine import run_chain_from_db
    from tests.engine._lp_rows import row_bounds, row_terms
    from tests.engine._unit_db import build

    sheets = ft2_sheets()
    col = OLD_UNITS_HEADER.index
    width = len(OLD_UNITS_HEADER) - len(UNITS_HEADER)
    units = [OLD_UNITS_HEADER] + [row + [None] * width for row in sheets["units"][1:]]
    chp_row = units[-1]
    chp_row[col("output2 gt coeff")] = 1.0
    chp_row[col("output2 gt constant")] = -4
    chp_row[col("output2 lt coeff")] = None
    chp_row[col("output2 lt constant")] = 20
    chp_row[col("output2 eq coeff")] = 1.0
    chp_row[col("output2 eq constant")] = 5
    chp_row[col("output2 max capacity (MW)")] = 800
    boiler = [None] * len(OLD_UNITS_HEADER)
    for key, value in {"unit type": "boiler", "fuel": "gas", "output grid": "heat",
                       "output node": "nodeH", "capacity (MW)": 50}.items():
        boiler[col(key)] = value
    units.append(boiler)
    sheets["units"] = units
    sheets["unit_type"].append(_unit_type("boiler", efficiency=0.9, availability=1))
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True)

    chp = "chp_nodeA"
    assert ((chp,), "base") not in _values(url, "unit", "constraint_invested_capacity_coeff")
    assert ((chp,), "base") not in _values(
        url, "unit", "constraint_cumulative_pre_built_capacity_coeff")

    work = tmp_path / "run"
    work.mkdir()
    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
    monkeypatch.chdir(work)
    steps = run_chain_from_db(url, "base", work_folder=work,
                              solver_config_dir=test_solver_config_dir,
                              keep_solutions=True)
    assert steps and all(step.optimal for step in steps.values())
    for step in steps.values():
        pb = build(step.flex_data)
        n_steps = step.flex_data.dt.height
        for family, row, bound in (
            ("process_constraint_equal", "eq", (5.0, 5.0)),
            ("process_constraint_greater_than", "gt", (-4.0, None)),
            ("process_constraint_less_than", "lt", (None, 20.0)),
            ("process_constraint_less_than", "output2_max", (None, 800.0)),
        ):
            bounds = row_bounds(pb, family, f"{chp}_{row},")
            assert len(bounds) == n_steps, (family, row)
            lower, upper = bound
            for lb, ub in bounds.values():
                if lower is not None:
                    assert lb == pytest.approx(lower)
                if upper is not None:
                    assert ub == pytest.approx(upper)
            for terms in row_terms(pb, family, f"{chp}_{row},").values():
                assert all(c.startswith("v_flow") for c in terms), terms

    raw = work / "output_raw"
    flow = pl.read_parquet(sorted(raw.glob("v_flow__dispatch*.parquet"))[-1])
    heat = flow[f"('{chp}', '{chp}', 'nodeH')"] * 20
    elec = flow[f"('{chp}', '{chp}', 'nodeA')"] * 20
    fuel = flow[f"('{chp}', 'coal_market', '{chp}')"] * 20
    boiler_heat = flow["('boiler_nodeH', 'gas_market', 'nodeH')"] * 50
    assert heat.to_list() == pytest.approx([20.0] * 24, abs=1e-6)
    assert elec.to_list() == pytest.approx([15.0] * 24, abs=1e-6)
    assert fuel.to_list() == pytest.approx([37.5] * 24, abs=1e-6)
    assert boiler_heat.to_list() == pytest.approx([10.0] * 24, abs=1e-6)
    slack = pl.read_parquet(sorted(raw.glob("vq_state_up__dispatch*.parquet"))[-1])
    assert slack["nodeH"].abs().max() == pytest.approx(0.0, abs=1e-9)


def _solve(url: str, solver_dir: Path, work: Path, monkeypatch: pytest.MonkeyPatch):
    from flextool.engine import run_chain_from_db

    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
    monkeypatch.chdir(work)
    steps = run_chain_from_db(url, "base", work_folder=work, solver_config_dir=solver_dir)
    assert steps and all(step.optimal for step in steps.values())
    return work / "output_raw"


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_invested_chp_keeps_its_heat_in_the_dispatch_solve(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invest solve, then dispatch solve.  CHP: no existing capacity, max invest
    50 MW, heat demand 40 MW and no other heat source.  FT2 (hand values):
    heat <= 1.6 C needs C = 40 / 1.6 = 25 MW; with C = 25,
    1.4 elec - 0.2 C <= heat = 40 <= 2.0 elec + 0.2 C gives
    17.5 <= elec <= 32.14; fuel = elec / 0.4.  Before: the dispatch solve's
    rows counted only capacity invested in that solve, so heat <= 0."""
    import polars as pl

    sheets = ft2_sheets()
    col = UNITS_HEADER.index
    chp_row = sheets["units"][-1]
    chp_row[col("capacity (MW)")] = None
    chp_row[col("max invest (MW)")] = 50
    chp_row[col("output2 gt constant")] = -0.2
    chp_row[col("output2 lt constant")] = 0.2
    sheets["unit_type"][-1] = _unit_type("chp", **{
        "efficiency": 0.4, "availability": 1, "inv.cost/kW": 1000,
        "lifetime": 30, "interest": 0.05})
    sheets["ts_energy"] = sheets["ts_energy"][:3] + [[t, None, 60, 40] for t in STEPS]
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True)
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)

    invest = pl.read_parquet(raw / "v_invest__invest.parquet")
    # v_invest is per unit of unitsize (1000 MW for an investment-only unit).
    assert invest["chp_nodeA"][0] * 1000 == pytest.approx(25.0, abs=1e-6)
    flow = pl.read_parquet(raw / "v_flow__dispatch_p2020.parquet")
    heat = flow["('chp_nodeA', 'chp_nodeA', 'nodeH')"] * 1000
    elec = flow["('chp_nodeA', 'chp_nodeA', 'nodeA')"] * 1000
    fuel = flow["('chp_nodeA', 'coal_market', 'chp_nodeA')"] * 1000
    assert heat.to_list() == pytest.approx([40.0] * 24, abs=1e-6)
    assert elec.min() >= 17.5 - 1e-6 and elec.max() <= 45 / 1.4 + 1e-6
    assert fuel.to_list() == pytest.approx((elec / 0.4).to_list(), abs=1e-6)
    slack = pl.read_parquet(raw / "vq_state_up__dispatch_p2020.parquet")
    assert slack["nodeH"].abs().max() == pytest.approx(0.0, abs=1e-9)


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_dispatch_only_workbook_keeps_invested_capacity(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mode_invest 0: FT2 solves dispatch only, with C = capacity + invested
    capacity.  A gas unit with only 60 MW of invested capacity, demand 300 MW
    (more than all other units together, 193 MW at most), loss of load 10000
    per MWh against 20 / 0.4 = 50 for gas: the unit runs at 60 MW in every
    step (hand values).  Before: a forced investment that a dispatch-only
    solve never makes, so 0 MW."""
    import polars as pl

    sheets = ft2_sheets()
    for row in sheets["master"]:
        if row[0] == "mode_invest":
            row[1] = 0
    sheets["unit_type"].append(_unit_type("peaker", efficiency=0.4, availability=1))
    sheets["units"].append(_unit(**{
        "unit type": "peaker", "fuel": "gas", "output grid": "elec",
        "output node": "nodeA", "invested capacity (MW)": 60}))
    sheets["ts_energy"] = sheets["ts_energy"][:3] + [[t, None, 300, 30] for t in STEPS]
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True)
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)

    flow = pl.read_parquet(raw / "v_flow__dispatch.parquet")
    peaker = flow["('peaker_nodeA', 'gas_market', 'nodeA')"] * 60
    assert peaker.to_list() == pytest.approx([60.0] * 24, abs=1e-6)


def test_storage_max_invest_derived_through_the_kw_kwh_ratio(storage_imported: tuple[str, ImportReport]) -> None:
    """FT2 p_unit_max_invest_MW / _MWh (flexModel.mod): a limit not given is the
    other one through the ratio (MW = ratio x MWh).  Ratio 0.25: max invest 10 MW
    alone gives 40 MWh; 40 MWh alone gives 10 MW (before: the side not given had no
    invest_method, so the storage link forced both to 0).  A storage with a
    max invest (MWh), no cost per kWh and no ratio invests in FT4 at no cost, as in
    FT2 (#218): it gets its invest_method and limit, and the report has no item."""
    url, report = storage_imported
    node_max = _values(url, "storage", "invest_max_total")
    unit_max = _values(url, "unit", "invest_max_total")
    node_method = _values(url, "storage", "invest_method")
    assert node_max[(("bat_mw_nodeA_storage",), "base")] == pytest.approx(40.0)
    assert node_method[(("bat_mw_nodeA_storage",), "base")] == "invest_total"
    assert node_max[(("bat_mw_nodeA_storage",), "BigMW")] == pytest.approx(80.0)
    for part in ("charger", "discharger"):
        assert unit_max[((f"bat_mwh_nodeA_{part}",), "base")] == pytest.approx(10.0)
        assert unit_max[((f"bat_mwh_nodeA_{part}",), "BigMWh")] == pytest.approx(20.0)
        assert unit_max[((f"bat_mw_nodeA_{part}",), "BigMW")] == pytest.approx(20.0)
    assert node_max[(("bat_mwh_nodeA_storage",), "BigMWh")] == pytest.approx(80.0)
    assert node_method[(("bat_free_nodeA_storage",), "base")] == "invest_total"
    assert node_max[(("bat_free_nodeA_storage",), "base")] == pytest.approx(40.0)
    found = {(u.sheet, u.column): u for u in report.unmapped}
    assert ("units", "max invest (MWh)") not in found


def _write_sensitivity_master(path: Path) -> Path:
    """Overrides whose interplay the import must get right in one scenario."""
    return write_workbook(path, {
        "Sensitivity definitions": [
            ["Scenario definitions master:", "Sheet", "use_ramps"],
            ["NoRamps", "master", 0],
            ["Ramps", "master", 1],
            [],
            ["Scenario definitions unit_type:", "Sheet", "unit type", "inv.cost/kWh"],
            ["CheapBat", "unit_type", "battery", 50],
            [],
            ["Scenario definitions units:", "Sheet", "unittype", "output node",
             "invested storage (MWh)", "max invest (MWh)", "storage (MWh)",
             "invested capacity (MW)"],
            ["NoInvested", "units", "battery", "nodeA", 0, None, None, None],
            ["NoStorage", "units", "battery", "nodeA", 0, 0, None, None],
            ["StorageZero", "units", "battery", "nodeA", None, None, 0, None],
            ["MoreCap", "units", "battery", "nodeA", None, None, None, 5],
            ["MoreCap", "units", "coal", "nodeA", None, None, None, 5],
            [],
            ["Scenario definitions nodeNode:", "Sheet", "node1", "node2",
             "cap.rightward (MW)", "invested capacity (MW)"],
            ["Both", "nodeNode", "nodeA", "nodeB", 70, 20],
            ["NoInv", "nodeNode", "nodeA", "nodeB", None, 0],
            [],
            ["Scenario definitions gridNode:", "Sheet", "grid", "node", "capacity margin (MW)"],
            ["NodeMargin", "gridNode", "elec", "nodeA", 80],
            [],
        ]})


@pytest.fixture(scope="module")
def sensitivity_imported(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[str, ImportReport]:
    """The test workbook with ramps on coal and a connection nodeA -> nodeB
    (50 / 40 MW, invested capacity 10, inv.cost/kW 100), and the overrides of
    :func:`_write_sensitivity_master`.  The interest is 0 for coal, the battery and
    the connection and blank for wind.  nodeA is in nodeGroup margin_group (10 MW)
    and has a capacity margin (50 MW) and a non-synchronous share (0.7) of its own."""
    sheets = _sheets_with_margin()
    _set_master(sheets, use_capacity_margin=1, use_non_synchronous=1)
    grid_node = sheets["gridNode"][0].index
    sheets["gridNode"][1][grid_node("capacity margin (MW)")] = 50
    sheets["gridNode"][1][grid_node("non synchronous share")] = 0.7
    col = UNIT_TYPE_HEADER.index
    sheets["unit_type"][1][col("ramp up (p.u. per min)")] = 0.5
    for row in sheets["unit_type"][1:]:
        if row[0] in ("coal", "battery"):
            row[col("interest")] = 0
        if row[0] == "wind":
            row[col("interest")] = None
    sheets["gridNode"].append(["elec", "nodeB", None, None, None, None, None,
                               None, None, 0, 0, 1])
    sheets["nodeNode"].append(["elec", "nodeA", "nodeB", 50, 40, 10, None, 0.01,
                               100, 40, 0, None, 0])
    folder = tmp_path_factory.mktemp("ft2_sensitivities")
    xlsm = write_workbook(folder / "model.xlsx", sheets)
    master = _write_sensitivity_master(folder / "flexTool.xlsx")
    url = f"sqlite:///{folder / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, master=str(master), strict=True)
    assert not report.failed
    return url, report


def test_zero_invested_storage_keeps_an_investable_storage(
    sensitivity_imported: tuple[str, ImportReport],
) -> None:
    """Battery: invested storage 20, max invest (MWh) 100.  Invested storage 0
    leaves FT2 C = 0 + v_investStorage <= 100: still a storage (before: balance,
    the investment lost).  Also max invest 0: nothing to store, balance.  Storage
    (MWh) 0: C = 0 + 20, a storage.  The v85 migration reads each existing (no virtual_unitsize) as a capacity:
    NoInvested 0 MWh is no unit of the fallback size 1000, StorageZero 20 MWh one unit of 20."""
    url, _ = sensitivity_imported
    storage = ("battery_nodeA_storage",)
    active = _storage_active(url, storage[0])
    size = _values(url, "storage", "unit_size_energy")
    count = _values(url, "storage", "number_of_existing_storages")
    assert active["NoInvested"] is True
    assert (size[(storage, "NoInvested")], count[(storage, "NoInvested")]) == (1000, 0)
    assert active["NoStorage"] is False
    assert _values(url, "storage", "invest_max_total")[(storage, "NoStorage")] == 0
    assert active["StorageZero"] is True
    assert (size[(storage, "StorageZero")], count[(storage, "StorageZero")]) == (20, 1)
    assert _values(url, "storage", "invest_cost_energy")[(storage, "CheapBat")] == 50
    assert (("battery_nodeA_discharger",), "CheapBat") not in _values(url, "unit", "invest_cost")


def test_use_ramps_sensitivity_switches_the_ramp_method(
    sensitivity_imported: tuple[str, ImportReport],
) -> None:
    """use_ramps 0 writes the v56 method 'none' (before: 'no_ramp', not in v56,
    and the import crashed)."""
    url, _ = sensitivity_imported
    method = _values(url, "unit__outputNode", "ramp_method")
    edge = ("coal_nodeA", "nodeA")
    assert method[(edge, "NoRamps")] == "none"
    assert method[(edge, "Ramps")] == "ramp_limit"


def test_connection_capacity_and_invested_capacity_in_one_scenario(
    sensitivity_imported: tuple[str, ImportReport],
) -> None:
    """FT2 C = larger direction + invested capacity.  Base 50 + 10 = 60; scenario
    Both (rightward 70, invested 20) 90, written once; NoInv 50 + 0."""
    url, _ = sensitivity_imported
    existing = _values(url, "connection", "existing")
    conn = ("nodeA_nodeB",)
    assert existing[(conn, "base")] == 60
    assert existing[(conn, "Both")] == 90
    assert existing[(conn, "NoInv")] == 50


def test_annuity_report_covers_sensitivity_capacity(
    sensitivity_imported: tuple[str, ImportReport],
) -> None:
    """Invested capacity with an investment cost has an FT2 annuity: battery
    (storage 20, 100 per kWh), the connection (100 per kW) and, from MoreCap, the
    battery's 5 MW (300 per kW) and the connection's 20 MW in Both.  Not coal: no
    investment cost.  NoInv's 0 MW is no capacity."""
    _, report = sensitivity_imported
    found = {(u.sheet, u.column): u.entities for u in report.unmapped}
    assert found[("units", "invested storage (MWh)")] == ["battery_nodeA"]
    assert found[("nodeNode", "invested capacity (MW)")] == ["nodeA_nodeB"]
    assert found[("Sensitivity definitions / units", "invested capacity (MW)")] == [
        "battery_nodeA [MoreCap]"]
    assert found[("Sensitivity definitions / nodeNode", "invested capacity (MW)")] == [
        "nodeA_nodeB [Both]"]
    assert ("units", "invested capacity (MW)") not in found


def test_interest_zero_is_written_and_blank_interest_is_not(sensitivity_imported: tuple[str, ImportReport]) -> None:
    """FT2's annuity is -PMT(interest, lifetime, 1), which at an interest of 0 is 1 / lifetime: FlexTool's
    discount_rate 0.  So a typed 0 is written as discount_rate 0 (unit, storage and connection); a blank interest
    writes nothing (the schema default)."""
    url, _ = sensitivity_imported
    unit = {name[0]: value for (name, _alt), value in _values(url, "unit", "discount_rate").items()}
    assert unit["coal_nodeA"] == 0
    assert "wind_nodeA" not in unit
    storage_rates = [v for k, v in unit.items() if k.startswith("battery")]
    assert storage_rates and all(v == 0 for v in storage_rates)
    storage_rates = _values(url, "storage", "discount_rate")
    assert storage_rates and all(v == 0 for v in storage_rates.values())
    conn = _values(url, "connection", "discount_rate")
    assert list(conn.values()) == [0]


def test_imported_annuity_is_the_corrected_one(imported: str) -> None:
    """The imported model keeps the default discount_offset_investment 0 (no value written): its annuity is worth
    the investment cost at the discount_rate, not FT2's year-end -PMT(interest, lifetime, 1), which is worth
    invest_cost · (1 + interest)."""
    assert _values(imported, "model", "discount_offset_investment") == {}


def test_ft2_annuity_matches_pmt() -> None:
    """Excel's -PMT(r, n, 1): r / (1 - (1 + r)^-n), and 1 / n at r = 0 (hand values)."""
    from flextool.process_inputs.write_old_flextool_to_db import ft2_annuity

    assert ft2_annuity(0.0, 25) == pytest.approx(0.04)
    assert ft2_annuity(0.08, 30) == pytest.approx(0.0888274334, rel=1e-9)


def test_annuity_typed_over_the_formula_is_reported(tmp_path: Path) -> None:
    """An annuity that is not -PMT(interest, lifetime, 1) is reported (FlexTool 4 ignores the column); one that
    matches, at interest 0.05 or 0, is not."""
    sheets = ft2_sheets()
    col = UNIT_TYPE_HEADER.index
    for row in sheets["unit_type"][1:]:
        if row[0] == "coal":  # 0.05, 40 years: the formula gives 0.0582782; 0.1 was typed over it
            row[col("annuity")] = 0.1
        if row[0] == "wind":  # 0.05, 25 years: the formula's value
            row[col("annuity")] = 0.0709524572
        if row[0] == "battery":  # interest 0, 15 years: 1 / 15
            row[col("interest")] = 0
            row[col("annuity")] = 1 / 15
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    report = import_old_flextool_xlsm(str(xlsm), f"sqlite:///{tmp_path / 'm.sqlite'}", migrate=False)
    found = {(u.sheet, u.column): u for u in report.unmapped}
    assert found[("unit_type", "annuity")].entities == ["coal"]
    assert "typed over the formula" in found[("unit_type", "annuity")].reason


def test_workbook_without_time_in_use_refused(tmp_path: Path) -> None:
    """FT2 solves the ts_time steps with in_use (flexModel.mod time_in_use): with none
    there is nothing to solve.  The import says so and writes no database (before: a
    SpineDB error on an empty timeset map, after the database was created)."""
    sheets = ft2_sheets()
    sheets["ts_time"] = sheets["ts_time"][:1] + [[t, 0, 0, 0, 0] for t in STEPS]
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    target = tmp_path / "model.sqlite"
    with pytest.raises(ValueError, match="no time step in use: column 'in_use'"):
        import_old_flextool_xlsm(str(xlsm), f"sqlite:///{target}")
    assert not target.exists()


def _min_time_sheets() -> dict[str, list[list]]:
    """C rev 3 §10.3 T5: one 100 MW gas unit ``steam`` (efficiency 0.5, min downtime 2 h, no start-up cost, no min
    load) on nodeA, a 50 MW ``coal`` unit with a min load efficiency and a start-up cost of 50, demand 170 MW
    except 0 at t0001; the battery (10 MW) gets a start-up cost of 5 (its discharger); no other units, no heat
    demand, dispatch only."""
    sheets = ft2_sheets()
    for row in sheets["master"]:
        if row[0] == "mode_invest":
            row[1] = 0
    sheets["unit_type"] = [UNIT_TYPE_HEADER,
                           _unit_type("steam", **{"efficiency": 0.5, "availability": 1, "min downtime (h)": 2}),
                           _unit_type("coal", **{"efficiency": 0.4, "min load": 0.3, "eff at min load": 0.35,
                                                 "availability": 1, "startup cost": 50}),
                           _unit_type("battery", **{"efficiency": 0.9, "eff charge": 0.9, "availability": 1,
                                                    "startup cost": 5})]
    sheets["units"] = [UNITS_HEADER,
                       _unit(**{"unit type": "steam", "fuel": "gas", "output grid": "elec", "output node": "nodeA",
                                "capacity (MW)": 100}),
                       _unit(**{"unit type": "coal", "fuel": "coal", "output grid": "elec", "output node": "nodeA",
                                "capacity (MW)": 50}),
                       _unit(**{"unit type": "battery", "output grid": "elec", "output node": "nodeA",
                                "capacity (MW)": 10, "storage (MWh)": 20, "storage start": 0.5})]
    sheets["ts_unit"] = [[None, "grid"], [None, "node"], [None, "unit"], [None, "unit_ts_param"], ["Time"]]
    sheets["ts_energy"] = sheets["ts_energy"][:3] + [[t, None, 0 if i == 1 else 170, 0] for i, t in enumerate(STEPS)]
    return sheets


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_min_time_unit_gets_its_method_and_use_online_off_switches_it_off(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FT2 gives ``steam`` online variables (``use online`` 1 and a min downtime), so its min downtime applies: the
    import writes ``startup_method linear`` and ``minimum_time_method min_downtime`` in ``base``.  Demand 170 MW is
    more than steam, coal and battery together, so steam is wholly online (v_online 1: flow at most v_online × 100 MW,
    unmet demand 10 000 per MWh against 40 for gas).  Going off at t0001 (no demand) by a share x would keep x off
    at t0002 (100 · x MW more unmet), so it stays online there too: v_online 1 at every step.  Without the
    method it could go off at t0001.  The ``use_online`` 0 sensitivity writes ``no_startup`` and ``none`` (without the none the method
    would make it linear again): no online variables.  The battery discharger with a start-up cost gets
    ``no_startup`` there too, and so does the coal with its min load and eff at min load, with
    ``constant_efficiency``: without ``use_online`` FT2 has no min load and ignores ``eff at min load``
    (flexModel.mod 103, 187-189)."""
    import polars as pl

    from flextool.engine import run_chain_from_db

    xlsm = write_workbook(tmp_path / "model.xlsx", _min_time_sheets())
    master = write_workbook(tmp_path / "flexTool.xlsx", {"Sensitivity definitions": [
        ["Scenario definitions master:", "Sheet", "use_online"], ["NoOnline", "master", 0], []]})
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, master=str(master), strict=True)
    assert not report.failed
    startup = _values(url, "unit", "startup_method")
    method = _values(url, "unit", "minimum_time_method")
    assert startup[(("steam_nodeA",), "base")] == "linear"
    assert method == {(("steam_nodeA",), "base"): "min_downtime", (("steam_nodeA",), "NoOnline"): "none"}
    assert startup[(("steam_nodeA",), "NoOnline")] == "no_startup"
    assert startup[(("battery_nodeA_discharger",), "NoOnline")] == "no_startup"
    assert startup[(("coal_nodeA",), "NoOnline")] == "no_startup"
    assert _values(url, "unit", "conversion_method")[(("coal_nodeA",), "NoOnline")] == "constant_efficiency"

    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
    monkeypatch.chdir(tmp_path)
    for scenario, online in (("base", [1.0] * 24), ("NoOnline", None)):
        work = tmp_path / scenario
        work.mkdir()
        steps = run_chain_from_db(url, scenario, work_folder=work, solver_config_dir=test_solver_config_dir,
                                  keep_solutions=True)
        (step,) = steps.values()
        assert step.solution.optimal
        frame = step.solution.value("v_online_linear") if "v_online_linear" in step.solution._vars else None
        rows = (None if frame is None else
                frame.with_columns(pl.col("p").cast(pl.Utf8)).filter(pl.col("p") == "steam_nodeA").sort("t"))
        if online is None:
            assert rows is None or rows.height == 0
        else:
            assert [round(x, 9) + 0.0 for x in rows["value"]] == online


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_use_online_off_in_the_base_writes_an_explicit_none(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The T5 workbook with ``use online`` 0 in the master sheet and a min uptime of 2 h on ``coal``.  FT2 gives no
    unit online variables, so the min up / down times have no effect there.  The import still writes the times,
    and with them ``minimum_time_method none`` in ``base``: ``steam`` (min downtime) and ``coal`` (min uptime).
    Neither has online variables: FT2 also ignores coal's min load and eff at min load without ``use_online``
    (flexModel.mod 103, 187-189), so coal is ``constant_efficiency`` without start-ups or ``min_load``.  Without
    the explicit none every run of the imported model names both units in W-0231 (time and method unset)."""
    from flextool.engine import run_chain_from_db
    from tests._support.coded_warnings import capture_coded

    sheets = _min_time_sheets()
    for row in sheets["master"]:
        if row[0] == "use_online":
            row[1] = 0
    for row in sheets["unit_type"][1:]:
        if row[0] == "coal":
            row[UNIT_TYPE_HEADER.index("min uptime (h)")] = 2
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, strict=True)
    assert not report.failed
    assert _values(url, "unit", "minimum_time_method") == {
        (("steam_nodeA",), "base"): "none", (("coal_nodeA",), "base"): "none"}
    assert _values(url, "unit", "min_downtime")[(("steam_nodeA",), "base")] == 2
    assert _values(url, "unit", "min_uptime")[(("coal_nodeA",), "base")] == 2
    startup = _values(url, "unit", "startup_method")
    assert (("steam_nodeA",), "base") not in startup
    assert (("coal_nodeA",), "base") not in startup
    assert (("coal_nodeA",), "base") not in _values(url, "unit", "min_load")
    assert _values(url, "unit", "conversion_method")[(("coal_nodeA",), "base")] == "constant_efficiency"

    monkeypatch.setenv("FLEXTOOL_AUTOSCALE_STRICT", "1")
    monkeypatch.chdir(tmp_path)
    work = tmp_path / "base"
    work.mkdir()
    with capture_coded() as got:
        steps = run_chain_from_db(url, "base", work_folder=work, solver_config_dir=test_solver_config_dir,
                                  keep_solutions=True)
    (step,) = steps.values()
    assert step.solution.optimal
    assert got.names("W-0231") == []


def _dispatch_sheets(demand: list[float], cf: list[float], unit_types: list[list], units: list[list],
                     ts_unit: list[list] | None = None) -> dict[str, list[list]]:
    """A dispatch-only workbook of ``len(demand)`` hourly steps: elec/nodeA with ``demand``, profile ``pv`` with
    ``cf``, the given unit types and units; no heat, no other units."""
    steps = [f"t{i:04d}" for i in range(len(demand))]
    sheets = ft2_sheets()
    for row in sheets["master"]:
        if row[0] == "mode_invest":
            row[1] = 0
        if row[0] == "time_in_years":
            row[1] = len(steps) / 8760
    sheets["gridNode"] = sheets["gridNode"][:2]
    sheets["unit_type"] = [UNIT_TYPE_HEADER, *unit_types]
    sheets["units"] = [UNITS_HEADER, *units]
    sheets["ts_cf"] = [[None, "cf_profile", "pv"], ["Time"]] + [[t, None, v] for t, v in zip(steps, cf)]
    sheets["ts_energy"] = [[None, "grid", "elec"], [None, "node", "nodeA"], ["time"]] + [
        [t, None, d] for t, d in zip(steps, demand)]
    sheets["ts_unit"] = ts_unit or [[None, "grid"], [None, "node"], [None, "unit"], [None, "unit_ts_param"],
                                    ["Time"]]
    sheets["ts_time"] = sheets["ts_time"][:1] + [[t, 1, 1, 1, 1] for t in steps]
    return sheets


_PV_TYPE = _unit_type("pv", efficiency=1, availability=1)
_PV_UNIT = _unit(**{"unit type": "pv", "cf profile": "pv", "output grid": "elec", "output node": "nodeA",
                    "capacity (MW)": 100})


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_min_load_without_its_own_efficiency_is_kept(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FT2 (flexModel.mod 187-189, 461) gives a unit with ``min load`` a minimum load whenever ``use online`` is 1,
    whatever its ``eff at min load``.  Demand 100 / 20 / 100 MW; coal 100 MW at 10 / 0.4 = 25 per MWh, min load
    0.6, start-up cost 100 per MW, ``eff at min load`` empty; pv 100 MW with cf 0 / 1 / 0.  At t0001 online x
    needs coal >= 0.6 x, and more coal than the 20 MW demand is excess at 10 000 per MWh, so x <= 33.3; restarting
    100 - x MW at t0002 costs 100 per MW, so x = 33.3 and coal makes the whole 20 MW, pv 0.  Without the min
    load (before): coal stays online at no cost, makes 0 MW, and pv the 20 MW."""
    import polars as pl

    sheets = _dispatch_sheets(
        [100, 20, 100], [0, 1, 0],
        [_unit_type("coal", **{"efficiency": 0.4, "min load": 0.6, "availability": 1, "startup cost": 100}),
         _PV_TYPE],
        [_unit(**{"unit type": "coal", "fuel": "coal", "output grid": "elec", "output node": "nodeA",
                  "capacity (MW)": 100}), _PV_UNIT])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True)
    assert _values(url, "unit", "min_load")[(("coal_nodeA",), "base")] == 0.6
    assert _values(url, "unit", "startup_method")[(("coal_nodeA",), "base")] == "linear"
    assert _values(url, "unit", "conversion_method")[(("coal_nodeA",), "base")] == "constant_efficiency"
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)
    flow = pl.read_parquet(raw / "v_flow__dispatch.parquet")
    coal = flow["('coal_nodeA', 'coal_market', 'nodeA')"] * 100
    pv = flow["('pv_nodeA', 'pv_nodeA', 'nodeA')"] * 100
    assert coal.to_list() == pytest.approx([100.0, 20.0, 100.0], abs=1e-6)
    assert pv.to_list() == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_use_online_off_gives_no_min_load_or_min_load_efficiency(tmp_path: Path) -> None:
    """FT2 has no online variables with ``use online`` 0 (flexModel.mod 187-189) and then ignores ``eff at min
    load`` too (103): the coal with min load 0.3 and eff at min load 0.35 gets ``constant_efficiency``, no
    ``min_load``, no ``efficiency_at_min_load`` and no ``startup_method``.  Its min uptime of 2 h is written, with
    ``minimum_time_method`` none beside it: it has no effect in FT2 either."""
    sheets = ft2_sheets()
    coal = next(row for row in sheets["unit_type"] if row[0] == "coal")
    coal[UNIT_TYPE_HEADER.index("min uptime (h)")] = 2
    for row in sheets["master"]:
        if row[0] == "use_online":
            row[1] = 0
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True, migrate=False)
    assert _values(url, "unit", "conversion_method")[(("coal_nodeA",), "base")] == "constant_efficiency"
    for param in ("min_load", "efficiency_at_min_load", "startup_method", "startup_cost"):
        assert (("coal_nodeA",), "base") not in _values(url, "unit", param), param
    assert _values(url, "unit", "min_uptime")[(("coal_nodeA",), "base")] == 2
    assert _values(url, "unit", "minimum_time_method") == {(("coal_nodeA",), "base"): "none"}


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_storage_without_inflow_cannot_dump_energy(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FT2 spills only from a storage with an inflow (flexModel.mod 212 ``gnu_spill``).  Demand 20 MW for 3 h, a
    must-run unit fixed at 50 MW, a battery of 100 MW / 100 MWh with efficiency 1 both ways and no inflow; the
    storage wraps, so over the 3 h it absorbs no net energy.  The 30 MW surplus, 90 MWh, therefore ends as excess
    (downward slack at 10 000 per MWh) at nodeA or the storage node.  Before: the storage node had penalty_down 0,
    so the battery charged the surplus and the storage dumped it free (no excess)."""
    import polars as pl

    sheets = _dispatch_sheets(
        [20, 20, 20], [0, 0, 0],
        [_unit_type("nuke", efficiency=0.5, availability=1),
         _unit_type("battery", **{"efficiency": 1, "eff charge": 1, "availability": 1})],
        [_unit(**{"unit type": "nuke", "fuel": "gas", "output grid": "elec", "output node": "nodeA",
                  "capacity (MW)": 50, "fix unit generation": 1}),
         _unit(**{"unit type": "battery", "output grid": "elec", "output node": "nodeA",
                  "capacity (MW)": 100, "storage (MWh)": 100})],
        ts_unit=[[None, "grid", "elec"], [None, "node", "nodeA"], [None, "unit", "nuke"],
                 [None, "unit_ts_param", "fix_generation"], ["Time"]] + [[f"t{i:04d}", None, 1] for i in range(3)])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True)
    assert _values(url, "node", "penalty_down")[(("battery_nodeA_storage",), "base")] == 10000
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)
    excess = pl.read_parquet(raw / "vq_state_down__dispatch.parquet")
    penalty = pl.read_parquet(raw / "node_penalty_down__dispatch.parquet")
    nodes = ("nodeA", "battery_nodeA_storage")
    assert sum(excess[n].sum() for n in nodes) == pytest.approx(90.0, abs=1e-6)
    assert sum((excess[n] * penalty[n]).sum() for n in nodes) == pytest.approx(90.0 * 10000, rel=1e-9)


def test_storage_with_inflow_keeps_its_free_spill(tmp_path: Path) -> None:
    """FT2 spills from a storage with an inflow (flexModel.mod 212, 572): a pumped hydro unit with an inflow series
    keeps penalty_down 0 on its storage node; the battery (no inflow) gets the loss of load penalty."""
    sheets = ft2_sheets()
    sheets["unit_type"].append(_unit_type("pumped", **{"efficiency": 0.9, "eff charge": 0.8, "availability": 1}))
    sheets["units"].append(_unit(**{"unit type": "pumped", "inflow": "river", "output grid": "elec",
                                    "output node": "nodeA", "capacity (MW)": 20, "storage (MWh)": 500}))
    sheets["ts_inflow"] = [[None, "inflow", "river"], ["time"]] + [[t, None, 5] for t in STEPS]
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True, migrate=False)
    penalty = _values(url, "node", "penalty_down")
    assert penalty[(("pumped_nodeA_storage",), "base")] == 0.0
    assert penalty[(("battery_nodeA_storage",), "base")] == 10000


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_charging_is_limited_on_the_grid_side(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FT2 limits the grid-side charge to the unit capacity (flexModel.mod 639-645, v_charge <= capacity).  Demand
    10 MW for 2 h; pv 100 MW with cf 1 / 0; gas 50 MW at 20 per MWh; battery 10 MW / 100 MWh, eff charge 0.5,
    efficiency 1.  At t0000 the battery charges 10 MW from the grid, 5 MWh into the storage; at t0001 it gives 5 MW
    and gas the other 5 MW.  Before: the capacity was on the storage side, so it drew 20 MW, stored 10 MWh and gas
    made nothing."""
    import polars as pl

    sheets = _dispatch_sheets(
        [10, 10], [1, 0],
        [_PV_TYPE, _unit_type("gas", efficiency=1, availability=1),
         _unit_type("battery", **{"efficiency": 1, "eff charge": 0.5, "availability": 1})],
        [_PV_UNIT, _unit(**{"unit type": "gas", "fuel": "gas", "output grid": "elec", "output node": "nodeA",
                            "capacity (MW)": 50}),
         _unit(**{"unit type": "battery", "output grid": "elec", "output node": "nodeA",
                  "capacity (MW)": 10, "storage (MWh)": 100})])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True)
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)
    flow = pl.read_parquet(raw / "v_flow__dispatch.parquet")
    # v_flow per unitsize (the existing capacity); the charger's flow is its storage-side output.
    stored = flow["('battery_nodeA_charger', 'nodeA', 'battery_nodeA_storage')"] * 10
    discharged = flow["('battery_nodeA_discharger', 'battery_nodeA_storage', 'nodeA')"] * 10
    pv = flow["('pv_nodeA', 'pv_nodeA', 'nodeA')"] * 100
    gas = flow["('gas_nodeA', 'gas_market', 'nodeA')"] * 50
    assert stored.to_list() == pytest.approx([5.0, 0.0], abs=1e-6)
    assert pv.to_list() == pytest.approx([20.0, 0.0], abs=1e-6)
    assert discharged.to_list() == pytest.approx([0.0, 5.0], abs=1e-6)
    assert gas.to_list() == pytest.approx([0.0, 5.0], abs=1e-6)


def test_storage_fixed_cost_goes_to_the_discharger(tmp_path: Path) -> None:
    """FT2 charges ``fixed cost/kW/year`` per kW of the unit's capacity and investment (flexModel.mod 393-394);
    the FT4 discharger carries that capacity and investment, so it gets the cost (12), the charger and the
    storage none."""
    sheets = ft2_sheets()
    for i, row in enumerate(sheets["unit_type"]):
        if row[0] == "battery":
            row[UNIT_TYPE_HEADER.index("fixed cost/kW/year")] = 12
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True, migrate=False)
    assert {k: v for k, v in _values(url, "unit", "fixed_cost").items() if "battery" in k[0][0]} == {
        (("battery_nodeA_discharger",), "base"): 12}
    assert _values(url, "node", "fixed_cost") == {}


def test_node_level_capacity_margin_and_non_synchronous_share(
    sensitivity_imported: tuple[str, ImportReport],
) -> None:
    """FT2's node-level capacityMarginNode / non_synchronousLimit (flexModel.mod 780, 944) are its nodeGroup
    equations (802, 966) over one node: nodeA's margin 50 MW and share 0.7 become group ``nodeA_group`` with the
    one node.  A gridNode sensitivity of the margin (80) lands on that group, not on nodeA's nodeGroup (10)."""
    url, _ = sensitivity_imported
    with open_database_mapping(url) as db:
        members = {tuple(e["entity_byname"]) for e in db.get_items("entity", entity_class_name="group__node")}
    assert ("nodeA_group", "nodeA") in members
    assert _values(url, "group", "capacity_margin_method")[(("nodeA_group",), "base")] == "absolute"
    absolute = _values(url, "group", "capacity_margin_absolute")
    assert absolute[(("nodeA_group",), "base")] == 50
    assert absolute[(("nodeA_group",), "NodeMargin")] == 80
    assert (("margin_group",), "NodeMargin") not in absolute
    assert _values(url, "group", "has_non_synchronous")[(("nodeA_group",), "base")] == "yes"
    assert _values(url, "group", "non_synchronous_limit")[(("nodeA_group",), "base")] == 0.7


def test_min_load_sensitivity_gives_the_unit_its_online_parameters(tmp_path: Path) -> None:
    """FT2 (flexModel.mod 187-189) gives a unit_type with a ``min load`` online variables under ``use online`` 1,
    so a sensitivity min load 0.5 on ``engine`` (no min load in the base) gives it, in that alternative, min_load
    0.5, linear start-ups and constant_efficiency (no eff at min load); so does the min load 0.6 of ``peaker`` in the
    base.  ``steam`` has a min downtime alone: linear start-ups and ``minimum_time_method`` min_downtime.  A sensitivity
    ``use online`` 0 takes them from the coal (min load 0.3, eff at min load 0.35), the steam unit and the discharger of
    the battery with its start-up cost: no_startup, constant_efficiency, and none for the minimum time, which would
    give the steam unit online variables again."""
    sheets = ft2_sheets()
    battery = next(row for row in sheets["unit_type"] if row[0] == "battery")
    battery[UNIT_TYPE_HEADER.index("startup cost")] = 5
    for name, params in (("peaker", {"min load": 0.6}), ("steam", {"min downtime (h)": 2})):
        sheets["unit_type"].append(_unit_type(name, **{"efficiency": 0.5, "availability": 1, **params}))
        sheets["units"].append(_unit(**{"unit type": name, "fuel": "gas", "output grid": "elec",
                                        "output node": "nodeA", "capacity (MW)": 100}))
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    master = write_workbook(tmp_path / "flexTool.xlsx", {"Sensitivity definitions": [
        ["Scenario definitions unit_type:", "Sheet", "unit type", "min load"],
        ["EngineMinLoad", "unit_type", "engine", 0.5], [],
        ["Scenario definitions master:", "Sheet", "use_online"], ["NoOnline", "master", 0], []]})
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, master=str(master), strict=True, migrate=False)
    assert not report.failed
    key = (("engine_nodeA",), "EngineMinLoad")
    assert _values(url, "unit", "min_load")[key] == 0.5
    assert _values(url, "unit", "startup_method")[key] == "linear"
    assert _values(url, "unit", "conversion_method")[key] == "constant_efficiency"
    startup, conversion = _values(url, "unit", "startup_method"), _values(url, "unit", "conversion_method")
    peaker, steam = (("peaker_nodeA",), "base"), (("steam_nodeA",), "base")
    assert (_values(url, "unit", "min_load")[peaker], startup[peaker], conversion[peaker]) == (
        0.6, "linear", "constant_efficiency")
    assert startup[steam] == "linear"
    assert _values(url, "unit", "minimum_time_method") == {steam: "min_downtime", (steam[0], "NoOnline"): "none"}
    for unit in ("coal_nodeA", "steam_nodeA", "battery_nodeA_discharger"):
        assert startup[((unit,), "NoOnline")] == "no_startup", unit
    assert conversion[(("coal_nodeA",), "NoOnline")] == "constant_efficiency"


#: FT2's template formula of the annuity (row 2: lifetime in U, interest in V).
_ANNUITY_FORMULA = '=IF(AND(ISNUMBER(U{r}),ISNUMBER(V{r})),-PMT(V{r},U{r},1),"")'


def test_formulas_without_a_stored_value(tmp_path: Path) -> None:
    """openpyxl writes formulas without a stored value, as a script-made workbook has.  coal's annuity is FT2's
    template formula of its own interest and lifetime: it is that annuity, so no mismatch line.  nodeA's
    ``demand (MWh)`` is a user formula: not evaluated, read as empty (no annual_flow), and the report names the
    cell and the formula."""
    sheets = ft2_sheets()
    col = UNIT_TYPE_HEADER.index
    assert (col("lifetime"), col("interest")) == (20, 21)  # columns U and V
    for r, row in enumerate(sheets["unit_type"][1:], start=2):
        if row[0] == "coal":
            row[col("annuity")] = _ANNUITY_FORMULA.format(r=r)
    header = sheets["gridNode"][0]
    assert header.index("demand (MWh)") == 5  # column F
    sheets["gridNode"][1][5] = "=1000*8.76"
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, strict=True, migrate=False)
    found = {(u.sheet, u.column): u for u in report.unmapped}
    assert ("unit_type", "annuity") not in found
    item = found[("gridNode", "demand (MWh)")]
    assert item.entities == ["F2 (=1000*8.76)"]
    assert "without a stored value" in item.reason
    assert _values(url, "node", "annual_flow") == {}


def test_report_says_online_stays_in_the_investment_solve(tmp_path: Path) -> None:
    """FT2 leaves online variables out of its investment run (flexModel.mod 187-189 ``not mode_invest``);
    FT4 keeps them in the investment solve, and the report says so (mode invest 1, coal with a min load)."""
    xlsm = write_workbook(tmp_path / "model.xlsx", ft2_sheets())
    report = import_old_flextool_xlsm(str(xlsm), f"sqlite:///{tmp_path / 'm.sqlite'}", strict=True, migrate=False)
    assert any("investment solve" in note and "coal_nodeA" in note for note in report.assumptions)


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_charging_with_eff_charge_above_one(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``eff charge`` 3 on a 10 MW battery: FT2 charges 10 MW from the grid (flexModel.mod 639-645) and stores
    30 MWh.  Demand 10 MW for 4 h; pv 100 MW with cf 1 / 0 / 0 / 0; gas 50 MW at 20 per MWh; storage 100 MWh,
    efficiency 1, wrapping.  At t0000 the battery takes 10 MW and stores 30 MWh, then gives 10 MW in each of the
    next 3 h, so gas makes nothing.  Without the coefficient the storage side was capped at 10 MW, the grid side
    at 3.3 MW: 10 MWh stored, gas 20 MWh."""
    import polars as pl

    sheets = _dispatch_sheets(
        [10, 10, 10, 10], [1, 0, 0, 0],
        [_PV_TYPE, _unit_type("gas", efficiency=1, availability=1),
         _unit_type("battery", **{"efficiency": 1, "eff charge": 3, "availability": 1})],
        [_PV_UNIT, _unit(**{"unit type": "gas", "fuel": "gas", "output grid": "elec", "output node": "nodeA",
                            "capacity (MW)": 50}),
         _unit(**{"unit type": "battery", "output grid": "elec", "output node": "nodeA",
                  "capacity (MW)": 10, "storage (MWh)": 100})])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    import_old_flextool_xlsm(str(xlsm), url, strict=True)
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)
    flow = pl.read_parquet(raw / "v_flow__dispatch.parquet")
    stored = flow["('battery_nodeA_charger', 'nodeA', 'battery_nodeA_storage')"] * 10
    discharged = flow["('battery_nodeA_discharger', 'battery_nodeA_storage', 'nodeA')"] * 10
    gas = flow["('gas_nodeA', 'gas_market', 'nodeA')"] * 50
    assert stored.to_list() == pytest.approx([30.0, 0.0, 0.0, 0.0], abs=1e-6)
    assert discharged.to_list() == pytest.approx([0.0, 10.0, 10.0, 10.0], abs=1e-6)
    assert gas.to_list() == pytest.approx([0.0] * 4, abs=1e-6)


def test_units_sheet_min_load_sensitivity_is_applied(tmp_path: Path) -> None:
    """FT2 reads min load only from unit_type (flexModel.mod 187-189 use ``p_unittype``), so it ignores a units-sheet
    ``min load`` sensitivity; FlexTool 4 applies it (owner decision) under the same ``use online`` rule as a
    unit_type min load: engine gets min_load 0.5, linear start-ups and constant_efficiency, and the report says FT2
    ignored it."""
    xlsm = write_workbook(tmp_path / "model.xlsx", ft2_sheets())
    master = write_workbook(tmp_path / "flexTool.xlsx", {"Sensitivity definitions": [
        ["Scenario definitions units:", "Sheet", "unittype", "output node", "min load"],
        ["UnitMinLoad", "units", "engine", "nodeA", 0.5], []]})
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, master=str(master), strict=True, migrate=False)
    assert not report.failed
    key = (("engine_nodeA",), "UnitMinLoad")
    assert _values(url, "unit", "min_load")[key] == 0.5
    assert _values(url, "unit", "startup_method")[key] == "linear"
    assert _values(url, "unit", "conversion_method")[key] == "constant_efficiency"
    assert any("ignored them" in note and "engine_nodeA" in note for note in report.assumptions)


def test_formula_scan_skips_a_workbook_excel_calculated(tmp_path: Path) -> None:
    """Excel writes ``xl/calcChain.xml`` whenever it saves formulas with their values; openpyxl never does.  The
    same uncached formula is reported without it and not with it."""
    import zipfile

    from flextool.process_inputs.read_old_flextool import uncached_formulas

    plain = write_workbook(tmp_path / "plain.xlsx", {"gridNode": [["grid", "demand (MWh)"], ["elec", "=2*3"]]})
    assert [c.cell for c in uncached_formulas(str(plain), ["gridNode"])] == ["B2"]
    calculated = tmp_path / "calculated.xlsx"
    with zipfile.ZipFile(plain) as source, zipfile.ZipFile(calculated, "w") as target:
        for item in source.infolist():
            target.writestr(item, source.read(item.filename))
        target.writestr("xl/calcChain.xml", '<calcChain xmlns="http://schemas.openxmlformats.org/'
                        'spreadsheetml/2006/main"><c r="B2" i="1"/></calcChain>')
    assert uncached_formulas(str(calculated), ["gridNode"]) == []


def _battery_in_unit_group(sheets: dict[str, list[list]], **limits: float) -> None:
    """The battery (10 MW existing, invested storage 20 MWh) in unitGroup ``BatGroup`` with *limits*
    (``unitGroup`` sheet columns), its own max invest 50 MW / 100 MWh."""
    col = UNITS_HEADER.index
    battery = next(row for row in sheets["units"] if row[col("unit type")] == "battery")
    battery[col("unitGroup")] = "BatGroup"
    battery[col("max invest (MW)")] = 50
    header = sheets["unitGroup"][0]
    row = ["BatGroup"] + [None] * (len(header) - 1)
    for key, value in limits.items():
        row[header.index(key)] = value
    sheets["unitGroup"].append(row)


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_unit_group_counts_a_storage_unit_once(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FT2 maximum_MW_unitGroup / minimum_MW_unitGroup sum v_invest of the group's units, a storage unit once;
    maximum_MWh_unitGroup / minimum_MWh_unitGroup sum its v_investStorage.  BatGroup: max = min = 10 MW, max =
    min = 30 MWh, so the battery invests exactly 10 MW (charger and discharger alike, FT2's one v_invest) and
    30 MWh (hand values).  Before: charger and discharger were both members, 5 MW each; the MWh limits were
    dropped, unreported."""
    import polars as pl

    sheets = ft2_sheets()
    _battery_in_unit_group(sheets, **{"max invest MW": 10, "min invest MW": 10,
                                      "max invest MWh": 30, "min invest MWh": 30})
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, strict=True)
    assert not report.failed
    with open_database_mapping(url) as db:
        members = {tuple(e["entity_byname"]) for e in db.get_items("entity", entity_class_name="group__unit")}
        nodes = {tuple(e["entity_byname"]) for e in db.get_items("entity", entity_class_name="group__node")}
    assert members == {("BatGroup", "battery_nodeA_discharger")}
    # group__node of the storage's node counts the storage in the group's investment (docs: groups.md)
    assert ("BatGroup_storage", "battery_nodeA_storage") in nodes
    assert _values(url, "group", "invest_max_total") == {
        (("BatGroup",), "base"): 10.0, (("BatGroup_storage",), "base"): 30.0}
    assert _values(url, "group", "invest_min_total") == {
        (("BatGroup",), "base"): 10.0, (("BatGroup_storage",), "base"): 30.0}

    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)
    invest = pl.read_parquet(raw / "v_invest__invest.parquet")
    # v_invest is per unitsize: the existing 10 MW of each unit, 20 MWh of the storage.
    assert invest["battery_nodeA_discharger"][0] * 10 == pytest.approx(10.0, abs=1e-6)
    assert invest["battery_nodeA_charger"][0] * 10 == pytest.approx(10.0, abs=1e-6)
    assert invest["battery_nodeA_storage"][0] * 20 == pytest.approx(30.0, abs=1e-6)


def test_unit_group_min_only_and_without_storage(tmp_path: Path) -> None:
    """A unitGroup with only a minimum: FT2 has no maximum, FlexTool 4's invest_total needs one, so inf.  A
    sensitivity replaces the MWh pair (max 0 = no limit in FT2: inf; min 15).  The MWh limits of a group without
    a storage unit are reported."""
    sheets = ft2_sheets()
    _battery_in_unit_group(sheets, **{"min invest MW": 10, "max invest MWh": 30})
    col = UNITS_HEADER.index
    coal = next(row for row in sheets["units"] if row[col("unit type")] == "coal")
    coal[col("unitGroup")] = "CoalGroup"
    sheets["unitGroup"].append(["CoalGroup", None, None, 40, None, None])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    master = write_workbook(tmp_path / "flexTool.xlsx", {"Sensitivity definitions": [
        ["Scenario definitions unitGroup:", "Sheet", "unitGroup", "max invest MWh", "min invest MWh"],
        ["MoreStorage", "unitGroup", "BatGroup", 0, 15], []]})
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, master=str(master), strict=True, migrate=False)
    assert not report.failed
    maximum = _values(url, "group", "invest_max_total")
    minimum = _values(url, "group", "invest_min_total")
    assert maximum[(("BatGroup",), "base")] == float("inf")
    assert minimum[(("BatGroup",), "base")] == 10.0
    assert maximum[(("BatGroup_storage",), "base")] == 30.0
    assert (("BatGroup_storage",), "base") not in minimum
    assert maximum[(("BatGroup_storage",), "MoreStorage")] == float("inf")
    assert minimum[(("BatGroup_storage",), "MoreStorage")] == 15.0
    assert (("BatGroup",), "MoreStorage") not in maximum
    assert any(u.sheet == "unitGroup" and u.entities == ["CoalGroup"] for u in report.unmapped)


def test_storage_unit_with_only_a_ramp_down_limit(tmp_path: Path) -> None:
    """FT2 unit_rampDown is its own set: a storage unit type with only 'ramp down' 0.5 is ramp limited.  Both arcs
    get ramp_method ramp_limit and the down speed, no up speed (before: no method, the limit did nothing)."""
    sheets = ft2_sheets()
    for row in sheets["master"]:
        if row[0] == "use_ramps":
            row[1] = 1
    battery = next(row for row in sheets["unit_type"] if row[0] == "battery")
    battery[UNIT_TYPE_HEADER.index("ramp down (p.u. per min)")] = 0.5
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    assert not import_old_flextool_xlsm(str(xlsm), url, strict=True, migrate=False).failed
    arcs = [("battery_nodeA_charger", "battery_nodeA_storage"), ("battery_nodeA_discharger", "nodeA")]
    method = _values(url, "unit__outputNode", "ramp_method")
    down = _values(url, "unit__outputNode", "ramp_speed_down")
    up = _values(url, "unit__outputNode", "ramp_speed_up")
    for arc in arcs:
        assert method[(arc, "base")] == "ramp_limit"
        assert down[(arc, "base")] == 0.5
        assert (arc, "base") not in up


def test_refused_alternative_is_in_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An alternative the database refuses is a failed write in the report (the import then exits 1), not a
    silent pass; an alternative and scenario already there (a second import with --no-purge) are used."""
    from spinedb_api import DatabaseMapping, SpineDBAPIError

    xlsm = write_workbook(tmp_path / "model.xlsx", ft2_sheets())
    master = write_master_workbook(tmp_path / "flexTool.xlsx")
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    assert not import_old_flextool_xlsm(str(xlsm), url, master=str(master), migrate=False).failed
    again = import_old_flextool_xlsm(str(xlsm), url, master=str(master), purge=False, migrate=False)
    assert not any(line.startswith(("alternative", "scenario")) for line in again.failed)

    original = DatabaseMapping.add_alternative

    def refuse_margin(self, **kwargs):
        if kwargs.get("name") == "Margin":
            raise SpineDBAPIError("refused for the test")
        return original(self, **kwargs)

    monkeypatch.setattr(DatabaseMapping, "add_alternative", refuse_margin, raising=False)
    fresh = f"sqlite:///{tmp_path / 'fresh.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), fresh, master=str(master), migrate=False)
    assert "alternative Margin: refused for the test" in report.failed


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_unit_group_limit_lets_a_unit_without_its_own_max_invest_invest(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FT2 p_unit_max_invest_MW (flexModel.mod 247-255): a unit without its own max invest whose unitGroup has a
    'max invest MW' may invest without a limit of its own (10e100); maximum_MW_unitGroup bounds the group.  Demand
    50 MW for 2 h, gas 10 MW existing at 20 per MWh in GasGroup (max invest MW 25), loss of load 10 000 per MWh:
    gas invests the group's 25 MW, 15 MW stays unserved.  Before: no investment (40 MW unserved)."""
    import polars as pl

    sheets = _dispatch_sheets(
        [50, 50], [0, 0],
        [_unit_type("gas", **{"efficiency": 1, "availability": 1, "inv.cost/kW": 1, "lifetime": 20,
                              "interest": 0.05})],
        [_unit(**{"unitGroup": "GasGroup", "unit type": "gas", "fuel": "gas", "output grid": "elec",
                  "output node": "nodeA", "capacity (MW)": 10})])
    _set_master(sheets, mode_invest=1)
    sheets["unitGroup"].append(["GasGroup", 25, None, None, None, None])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    assert not import_old_flextool_xlsm(str(xlsm), url, strict=True).failed
    assert _values(url, "unit", "invest_method")[(("gas_nodeA",), "base")] == "invest_total"
    assert _values(url, "unit", "invest_max_total")[(("gas_nodeA",), "base")] == float("inf")
    assert _values(url, "group", "invest_max_total")[(("GasGroup",), "base")] == 25.0
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)
    invest = pl.read_parquet(raw / "v_invest__invest.parquet")
    # v_invest is per unitsize, the existing 10 MW.
    assert invest["gas_nodeA"][0] * 10 == pytest.approx(25.0, abs=1e-6)


def test_unit_group_limits_on_a_storage_unit_without_its_own_max_invest(
    storage_imported: tuple[str, ImportReport],
) -> None:
    """``bat_group`` (10 MW, invested storage 20 MWh, so a storage) without its own max invest in BatGroup (max invest
    MW 10, MWh 30): FT2 gives it no limit of its own in either (247-266), so charger, discharger and storage get
    invest_total with inf and the groups bound them.  Scenarios: NoGroupMax (unitGroup max invest MW 0, FT2: no
    group maximum, so no MW investment) gives the units 0, the storage stays inf; OwnMax (units max invest (MW) 5)
    gives the units 5, the storage stays inf (MWh: no own limit, no ratio, the group's)."""
    url, _ = storage_imported
    unit_max = _values(url, "unit", "invest_max_total")
    unit_method = _values(url, "unit", "invest_method")
    storage_max = _values(url, "storage", "invest_max_total")
    storage = ("bat_group_nodeA_storage",)
    for part in ("bat_group_nodeA_charger", "bat_group_nodeA_discharger"):
        assert unit_method[((part,), "base")] == "invest_total"
        assert unit_max[((part,), "base")] == float("inf")
        assert unit_max[((part,), "NoGroupMax")] == 0.0
        assert unit_max[((part,), "OwnMax")] == 5.0
    assert storage_max[(storage, "base")] == float("inf")
    assert storage_max[(storage, "NoGroupMax")] == float("inf")
    assert storage_max[(storage, "OwnMax")] == float("inf")


def test_unit_type_ramp_sensitivity_sets_the_ramp_method(tmp_path: Path) -> None:
    """FT2 limits ramps only with use_ramps 1 (flexModel.mod 240-241), and a ramp speed of 0 is no limit (109-110).
    Coal has no ramps in the workbook.  Base use_ramps 0: CoalRamp (coal ramp up 0.5) has no limit, ramp_method
    none; RampsOn (use_ramps 1 and coal ramp up 0.5) ramp_limit with up 0.5 (before: the speed without a method, so
    no limit).  Base use_ramps 1 with coal ramp up 0.5, down 0.4: FreeUp (ramp up 0) keeps ramp_limit with an up
    speed that never binds, 1 per minute (before: 0, an input error); Free (both 0) ramp_method none."""
    master = write_workbook(tmp_path / "flexTool.xlsx", {"Sensitivity definitions": [
        ["Scenario definitions master:", "Sheet", "use_ramps"],
        ["RampsOn", "master", 1], [],
        ["Scenario definitions unit_type:", "Sheet", "unit type", "ramp up (p.u. per min)",
         "ramp down (p.u. per min)"],
        ["CoalRamp", "unit_type", "coal", 0.5, None],
        ["RampsOn", "unit_type", "coal", 0.5, None],
        ["FreeUp", "unit_type", "coal", 0, None],
        ["Free", "unit_type", "coal", 0, 0], []]})
    edge = ("coal_nodeA", "nodeA")

    off = tmp_path / "off.sqlite"
    xlsm = write_workbook(tmp_path / "off.xlsx", ft2_sheets())
    assert not import_old_flextool_xlsm(str(xlsm), f"sqlite:///{off}", master=str(master), strict=True,
                                        migrate=False).failed
    method = _values(f"sqlite:///{off}", "unit__outputNode", "ramp_method")
    up = _values(f"sqlite:///{off}", "unit__outputNode", "ramp_speed_up")
    assert (edge, "base") not in method
    assert method[(edge, "CoalRamp")] == "none"
    assert (edge, "CoalRamp") not in up
    assert method[(edge, "RampsOn")] == "ramp_limit"
    assert up[(edge, "RampsOn")] == 0.5

    sheets = ft2_sheets()
    _set_master(sheets, use_ramps=1)
    coal = next(row for row in sheets["unit_type"] if row[0] == "coal")
    coal[UNIT_TYPE_HEADER.index("ramp up (p.u. per min)")] = 0.5
    coal[UNIT_TYPE_HEADER.index("ramp down (p.u. per min)")] = 0.4
    on = tmp_path / "on.sqlite"
    xlsm = write_workbook(tmp_path / "on.xlsx", sheets)
    assert not import_old_flextool_xlsm(str(xlsm), f"sqlite:///{on}", master=str(master), strict=True,
                                        migrate=False).failed
    method = _values(f"sqlite:///{on}", "unit__outputNode", "ramp_method")
    up = _values(f"sqlite:///{on}", "unit__outputNode", "ramp_speed_up")
    down = _values(f"sqlite:///{on}", "unit__outputNode", "ramp_speed_down")
    assert (method[(edge, "base")], up[(edge, "base")], down[(edge, "base")]) == ("ramp_limit", 0.5, 0.4)
    assert method[(edge, "FreeUp")] == "ramp_limit"
    assert up[(edge, "FreeUp")] == 1.0
    assert down[(edge, "FreeUp")] == 0.4
    assert method[(edge, "Free")] == "none"


def _reservoir_sheets(**unit_cols: float) -> dict[str, list[list]]:
    """Demand 10 / 50 MW; reservoir hydro (efficiency 1, 50 MW, storage 10 MWh, inflow 60 / 0 MWh, inv.cost/kWh 1)
    with *unit_cols*; investments on."""
    sheets = _dispatch_sheets(
        [10, 50], [0, 0],
        [_unit_type("hydro", **{"efficiency": 1, "availability": 1, "inv.cost/kWh": 1, "lifetime": 40,
                                "interest": 0.05})],
        [_unit(**{"unit type": "hydro", "inflow": "river", "output grid": "elec", "output node": "nodeA",
                  "capacity (MW)": 50, "storage (MWh)": 10, **unit_cols})])
    _set_master(sheets, mode_invest=1)
    sheets["ts_inflow"] = [[None, "inflow", "river"], ["time"], ["t0000", None, 60], ["t0001", None, 0]]
    return sheets


@pytest.mark.nightly_heavy
@pytest.mark.solver
def test_reservoir_storage_investment_is_in_its_unit_group(
    test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FT2 v_investStorage of an inflow unit with a storage (flexModel.mod 257-266, 316, 397, 576): reservoir hydro
    (max invest (MWh) 100) in HydroGroup (max invest MWh 30).  Of the 60 MWh inflow at t0000, 10 serve the demand
    and 50 would be stored for t0001's 50 MW; a storage of 10 + 30 MWh keeps 40 (10 spilled), so the investment is
    the group's 30 MWh and 10 MW stays unserved.  Before: no storage investment (40 MW unserved) and the group's
    MWh limit reported as having no storage."""
    import polars as pl

    sheets = _reservoir_sheets(**{"unitGroup": "HydroGroup", "max invest (MWh)": 100})
    sheets["unitGroup"].append(["HydroGroup", None, None, 30, None, None])
    xlsm = write_workbook(tmp_path / "model.xlsx", sheets)
    url = f"sqlite:///{tmp_path / 'model.sqlite'}"
    report = import_old_flextool_xlsm(str(xlsm), url, strict=True)
    assert not report.failed
    assert not any(u.sheet == "unitGroup" for u in report.unmapped)
    storage = ("hydro_nodeA_storage",)
    assert _values(url, "storage", "invest_max_total")[(storage, "base")] == 100.0
    assert _values(url, "storage", "invest_cost_energy")[(storage, "base")] == 1.0
    assert (("hydro_nodeA",), "base") not in _values(url, "unit", "invest_method")
    with open_database_mapping(url) as db:
        nodes = {tuple(e["entity_byname"]) for e in db.get_items("entity", entity_class_name="group__node")}
    assert ("HydroGroup_storage", "hydro_nodeA_storage") in nodes
    assert _values(url, "group", "invest_max_total")[(("HydroGroup_storage",), "base")] == 30.0
    work = tmp_path / "run"
    work.mkdir()
    raw = _solve(url, test_solver_config_dir, work, monkeypatch)
    invest = pl.read_parquet(raw / "v_invest__invest.parquet")
    # v_invest is per unitsize, the existing 10 MWh.
    assert invest["hydro_nodeA_storage"][0] * 10 == pytest.approx(30.0, abs=1e-6)


def test_reservoir_storage_investment_follows_the_kw_kwh_ratio(storage_imported: tuple[str, ImportReport]) -> None:
    """FT2 investStorage_kW_per_kWh (flexModel.mod 673-677) holds for an inflow unit with a storage too: hydro with
    max invest (MW) 20 and ratio 0.5 invests MW = 0.5 x MWh, its MWh limit derived as 20 / 0.5 = 40."""
    url, _ = storage_imported
    link = "hydro_nodeA_storage_link"
    unit = _values(url, "unit", "constraint_invested_capacity_coeff")[(("hydro_nodeA",), "base")]
    assert dict(zip(unit.indexes, unit.values)) == {link: 1.0}
    storage = ("hydro_nodeA_storage",)
    coeff = _values(url, "storage", "constraint_energy_invested_capacity_coeff")[(storage, "base")]
    assert dict(zip(coeff.indexes, coeff.values)) == {link: -0.5}
    assert _values(url, "unit", "invest_max_total")[(("hydro_nodeA",), "base")] == 20.0
    assert _values(url, "storage", "invest_max_total")[(storage, "base")] == 40.0
