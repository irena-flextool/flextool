"""Workbook round-trip of the compliance fees ``constraint.fee_above`` / ``fee_below`` in every shape they take: a
constant, a period map, a time map, a period + time map, a tier ladder and a period + tier ladder; and of the four
flow-group fees (``flowGroup.fee_above_max_cumulative_flow`` ...) in theirs (no time shapes on a cumulative fee), and
of the profile fees ``fee_above`` / ``fee_below`` of ``unit__node__profile``, ``connection__profile`` and
``storage__profile`` as constants, period maps and ladders; and of the CO2-cap fees ``group.fee_above_co2_max_period``
(constant, period map, ladder, period + tier ladder) and ``fee_above_co2_max_total`` (constant, ladder).

A fee parameter takes both numbers and ladders (``_param_shapes.LADDER_PARAMS``), so its values are split over two
kinds of sheet: the numbers go to the class's own constant / periodic / time / multi-index sheets (as
``commodity.price`` does), the ladders to a ladder sheet named ``<class>_<parameter>`` that names its parameter in a
``ladder`` row (as the commodity price ladders do).  Builds the database from the live master template (never a
checked-in .sqlite), exports it to xlsx, imports the workbook into a fresh template and compares every value and
its index names (the index name ``tier`` is what tells a ladder from a period + time map).
"""
from __future__ import annotations

import openpyxl
import pytest
from spinedb_api import Map, from_database, to_database

from flextool._resources import package_data_path
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database

MASTER_TEMPLATE = package_data_path("schemas/spinedb_schema.json")


def _facets(price: float, quantity: float) -> Map:
    return Map(["price", "quantity"], [price, quantity])


def _ladder(base: float) -> Map:
    return Map(["1", "2"], [_facets(base, 100.0), _facets(base + 50.0, float("inf"))], index_name="tier")


def _period_time(base: float) -> Map:
    return Map(["p2030", "p2040"], [Map(["t01", "t02"], [base, base + 1.0], index_name="time"),
                                    Map(["t01", "t02"], [base + 2.0, base + 3.0], index_name="time")],
               index_name="period")


# (constraint, fee_above, fee_below): every shape on both parameters, a number and a ladder on one constraint.
VALUES: list[tuple[str, object, object]] = [
    ("c_const", 25.0, 5.0),
    ("c_period", Map(["p2030", "p2040"], [10.0, 14.0], index_name="period"),
     Map(["p2030", "p2040"], [1.0, 2.0], index_name="period")),
    ("c_time", Map(["t01", "t02"], [20.0, 22.0], index_name="time"),
     Map(["t01", "t02"], [3.0, 4.0], index_name="time")),
    ("c_period_time", _period_time(30.0), _period_time(6.0)),
    ("c_ladder", _ladder(10.0), _ladder(7.0)),
    ("c_period_ladder", Map(["p2030", "p2040"], [_ladder(10.0), _ladder(40.0)], index_name="period"),
     Map(["p2030"], [_ladder(8.0)], index_name="period")),
    ("c_mixed", 25.0, _ladder(9.0)),
]
CASES = [(name, param, value) for name, above, below in VALUES
         for param, value in (("fee_above", above), ("fee_below", below))]

# (flow group, parameter, value): every shape each flow-group fee takes.
_FG_CUMULATIVE = ("fee_above_max_cumulative_flow", "fee_below_min_cumulative_flow")
_FG_INSTANT = ("fee_above_max_instant_flow", "fee_below_min_instant_flow")
_FG_ALL = (*_FG_CUMULATIVE, *_FG_INSTANT)
FG_CASES: list[tuple[str, str, object]] = [
    *((f"fg_const_{i}", param, 30.0 + i) for i, param in enumerate(_FG_ALL)),
    *((f"fg_period_{i}", param, Map(["p2030", "p2040"], [11.0 + i, 15.0 + i], index_name="period"))
      for i, param in enumerate(_FG_ALL)),
    *((f"fg_ladder_{i}", param, _ladder(12.0 + i)) for i, param in enumerate(_FG_ALL)),
    *((f"fg_period_ladder_{i}", param,
       Map(["p2030", "p2040"], [_ladder(13.0 + i), _ladder(43.0 + i)], index_name="period"))
      for i, param in enumerate(_FG_ALL)),
    *((f"fg_time_{i}", param, Map(["t01", "t02"], [21.0 + i, 23.0 + i], index_name="time"))
      for i, param in enumerate(_FG_INSTANT)),
    *((f"fg_period_time_{i}", param, _period_time(31.0 + i)) for i, param in enumerate(_FG_INSTANT)),
]
# (class, entity byname, parameter, value): the profile fees, the constant, period and ladder shapes on
# unit__node__profile, a number and a ladder on the other two classes.
_PROFILE_SHAPES: list[tuple[str, object]] = [
    ("const", 9.0),
    ("period", Map(["p2030", "p2040"], [3.0, 4.0], index_name="period")),
    ("ladder", _ladder(16.0)),
    ("period_ladder", Map(["p2030", "p2040"], [_ladder(17.0), _ladder(47.0)], index_name="period")),
]
PROFILE_CASES: list[tuple[str, tuple[str, ...], str, object]] = [
    *(("unit__node__profile", (f"u_{shape}", f"n_{shape}", f"f_{shape}"), f"fee_{side}", value)
      for shape, value in _PROFILE_SHAPES for side in ("above", "below")),
    ("connection__profile", ("conn_a", "f_conn"), "fee_above", 12.0),
    ("connection__profile", ("conn_a", "f_conn"), "fee_below", _ladder(18.0)),
    ("storage__profile", ("st_a", "f_st"), "fee_above", _ladder(19.0)),
    ("storage__profile", ("st_a", "f_st"), "fee_below", 13.0),
]
# (group, parameter, value): every shape each CO2-cap fee takes.
CO2_CASES: list[tuple[str, str, object]] = [
    ("g_const", "fee_above_co2_max_period", 100.0),
    ("g_period", "fee_above_co2_max_period", Map(["p2030", "p2040"], [80.0, 120.0], index_name="period")),
    ("g_ladder", "fee_above_co2_max_period", _ladder(60.0)),
    ("g_period_ladder", "fee_above_co2_max_period",
     Map(["p2030", "p2040"], [_ladder(61.0), _ladder(91.0)], index_name="period")),
    ("g_const", "fee_above_co2_max_total", 70.0),
    ("g_ladder", "fee_above_co2_max_total", _ladder(65.0)),
]
_FEE_PARAMS = {("constraint", "fee_above"), ("constraint", "fee_below"), *(("flowGroup", p) for p in _FG_ALL),
               *((cls, f"fee_{side}") for cls in ("unit__node__profile", "connection__profile", "storage__profile")
                 for side in ("above", "below")),
               ("group", "fee_above_co2_max_period"), ("group", "fee_above_co2_max_total")}


def _flatten(value: object) -> object:
    """The value with its index names: a ladder and a period + time map differ only there."""
    if isinstance(value, Map):
        return (value.index_name,
                tuple((str(i), _flatten(v)) for i, v in zip(value.indexes, value.values)))
    return value


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple:
    out = tmp_path_factory.mktemp("xlsx_fee_rt")
    src = out / "src.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(src))
    src_url = f"sqlite:///{src}"
    with open_database_mapping(src_url) as db:
        for name, above, below in VALUES:
            db.add_entity(entity_class_name="constraint", entity_byname=(name,))
            for param, value in (("fee_above", above), ("fee_below", below)):
                v, t = to_database(value)
                db.add_parameter_value(entity_class_name="constraint", entity_byname=(name,),
                                       parameter_definition_name=param, alternative_name="base", value=v, type=t)
        for name, param, value in FG_CASES:
            db.add_entity(entity_class_name="flowGroup", entity_byname=(name,))
            v, t = to_database(value)
            db.add_parameter_value(entity_class_name="flowGroup", entity_byname=(name,),
                                   parameter_definition_name=param, alternative_name="base", value=v, type=t)
        for name, param, value in CO2_CASES:
            if not db.get_item("entity", entity_class_name="group", name=name):
                db.add_entity(entity_class_name="group", entity_byname=(name,))
            v, t = to_database(value)
            db.add_parameter_value(entity_class_name="group", entity_byname=(name,),
                                   parameter_definition_name=param, alternative_name="base", value=v, type=t)
        for cls, byname, param, value in PROFILE_CASES:
            dims = {"unit__node__profile": ("unit", "node", "profile"),
                    "connection__profile": ("connection", "profile"), "storage__profile": ("storage", "profile")}[cls]
            for dim, name in zip(dims, byname):
                if not db.get_item("entity", entity_class_name=dim, name=name):
                    db.add_entity(entity_class_name=dim, entity_byname=(name,))
            if not db.get_item("entity", entity_class_name=cls, entity_byname=byname):
                db.add_entity(entity_class_name=cls, entity_byname=byname)
            v, t = to_database(value)
            db.add_parameter_value(entity_class_name=cls, entity_byname=byname, parameter_definition_name=param,
                                   alternative_name="base", value=v, type=t)
        db.commit_session("compliance fees")
    xlsx = out / "rt.xlsx"
    export_to_excel(src_url, str(xlsx), include_advanced=True)
    return out, xlsx


def _import(out, xlsx) -> dict:
    rt = out / f"rt_{xlsx.stem}.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(rt))
    rt_url = f"sqlite:///{rt}"
    sheets = read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    write_sheet_data_to_db(sheets, rt_url, purge_first=True, keep_entities=True)
    with open_database_mapping(rt_url) as db:
        return {(_name(p["entity_byname"]), p["parameter_definition_name"]): from_database(p["value"], p["type"])
                for p in db.get_parameter_value_items()
                if (p["entity_class_name"], p["parameter_definition_name"]) in _FEE_PARAMS}


def _name(byname: tuple[str, ...]) -> "str | tuple[str, ...]":
    """A one-dimensional entity by its name, a multi-dimensional one by its byname."""
    return byname[0] if len(byname) == 1 else tuple(byname)


@pytest.fixture(scope="module")
def round_tripped(exported) -> dict:
    return _import(*exported)


@pytest.mark.parametrize("name,param,value", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_fee_survives_workbook_round_trip(round_tripped, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {name} was lost on the workbook round-trip"
    assert _flatten(round_tripped[(name, param)]) == _flatten(value)


@pytest.mark.parametrize("name,param,value", FG_CASES, ids=[f"{c[0]}-{c[1]}" for c in FG_CASES])
def test_flowgroup_fee_survives_workbook_round_trip(round_tripped, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {name} was lost on the workbook round-trip"
    assert _flatten(round_tripped[(name, param)]) == _flatten(value)


@pytest.mark.parametrize("cls,byname,param,value", PROFILE_CASES,
                         ids=[f"{c[0]}-{'_'.join(c[1])}-{c[2]}" for c in PROFILE_CASES])
def test_profile_fee_survives_workbook_round_trip(round_tripped, cls, byname, param, value) -> None:
    assert (byname, param) in round_tripped, f"{param} of {cls} {byname} was lost on the workbook round-trip"
    assert _flatten(round_tripped[(byname, param)]) == _flatten(value)


@pytest.mark.parametrize("name,param,value", CO2_CASES, ids=[f"{c[0]}-{c[1]}" for c in CO2_CASES])
def test_co2_fee_survives_workbook_round_trip(round_tripped, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {name} was lost on the workbook round-trip"
    assert _flatten(round_tripped[(name, param)]) == _flatten(value)


def test_no_extra_fee_values(round_tripped) -> None:
    assert set(round_tripped) == ({(name, param) for name, param, _ in (*CASES, *FG_CASES, *CO2_CASES)}
                                  | {(byname, param) for _cls, byname, param, _ in PROFILE_CASES})


def test_ladder_sheets_are_named_after_their_class(exported) -> None:
    """One ladder sheet per class and parameter (later fee families use the same parameter names on other
    classes); the number shapes stay on the constraint's own sheets."""
    _out, xlsx = exported
    wb = openpyxl.load_workbook(str(xlsx), read_only=True)
    try:
        names = set(wb.sheetnames)
    finally:
        wb.close()
    assert {"constraint_fee_above", "constraint_fee_below"} <= names
    assert {"fee_above", "fee_below"}.isdisjoint(names)
    assert {"price_ladder_annual", "price_ladder_cumulative"} <= names  # renamed: names of FlexTool 4.8 kept
    assert {"constraint_sense_c", "constraint_sense_p", "constraint_sense_t",
            "constraint_sense_s_fee_above", "constraint_sense_s_fee_below"} <= names
    # The flow-group ladder sheets: <class>_<parameter> is over Excel's 31 characters, so they are renamed.
    assert {"fg_fee_above_max_cumul", "fg_fee_below_min_cumul", "fg_fee_above_max_inst",
            "fg_fee_below_min_inst", "flowGroup_t"} <= names
    # The profile ladder sheets keep their <class>_<parameter> names (within Excel's 31 characters).
    assert {f"{base}_fee_{side}" for base in ("unit_node_profile", "connection_profile", "storage_profile")
            for side in ("above", "below")} <= names
    # The CO2-cap ladder sheets keep their <class>_<parameter> names (30 and 29 characters).
    assert {"group_fee_above_co2_max_period", "group_fee_above_co2_max_total"} <= names


def test_ladder_sheet_is_read_by_its_ladder_row(exported, tmp_path) -> None:
    """The importer takes a ladder sheet's parameter from its ``ladder`` row, not from the sheet name: a sheet
    name cut to Excel's 31 characters, or renamed by the user, still imports."""
    out, xlsx = exported
    wb = openpyxl.load_workbook(str(xlsx))
    try:
        wb["constraint_fee_below"].title = "my fees"
        wb["constraint_fee_above"].title = "constraint_fee_below_renamed"
        renamed = tmp_path / "renamed.xlsx"
        wb.save(str(renamed))
    finally:
        wb.close()
    values = _import(tmp_path, renamed)
    for name, param, value in (*CASES, *FG_CASES):
        assert _flatten(values[(name, param)]) == _flatten(value), (name, param)
    for _cls, byname, param, value in PROFILE_CASES:
        assert _flatten(values[(byname, param)]) == _flatten(value), (byname, param)


def test_ladder_without_its_parameter_name_is_refused(tmp_path) -> None:
    """A fee ladder on a sheet without a ``ladder`` row, whose name is no parameter's, could belong to fee_above or
    fee_below (both take ``tier`` ladders): the import says so instead of picking one."""
    from flextool.process_inputs.read_self_describing_excel import EntityClassDef, SheetData, SheetMetadata

    db_path = tmp_path / "ambiguous.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(db_path))
    meta = SheetMetadata(sheet_name="fees")
    meta.entity_classes = [EntityClassDef("constraint", ["constraint"])]
    sheet = SheetData(sheet_name="fees", metadata=meta)
    for facet, val in (("price", 10.0), ("quantity", 100.0)):
        sheet.records.append({"alternative": "base", "entity_class": "constraint", "entity_byname": ("c1",),
                              "param_name": facet, "value": val, "index_value": "1", "index_name": "tier",
                              "data_type": "float"})
    with pytest.raises(ValueError, match="fee_above or fee_below"):
        write_sheet_data_to_db([sheet], f"sqlite:///{db_path}", purge_first=False, keep_entities=True)


def test_ladder_row_naming_another_parameter_is_refused(tmp_path) -> None:
    """A ``ladder`` row is taken at its word: a period + tier ladder can only be price_ladder_annual, so a ladder
    row naming price_ladder_cumulative is an error, not a silent relabel."""
    from flextool.process_inputs.read_self_describing_excel import EntityClassDef, SheetData, SheetMetadata

    db_path = tmp_path / "misnamed.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(db_path))
    meta = SheetMetadata(sheet_name="price_ladder_annual", ladder_parameter="price_ladder_cumulative")
    meta.entity_classes = [EntityClassDef("commodity", ["commodity"])]
    sheet = SheetData(sheet_name=meta.sheet_name, metadata=meta)
    for facet, val in (("price", 10.0), ("quantity", 100.0)):
        sheet.records.append({"alternative": "base", "entity_class": "commodity", "entity_byname": ("coal",),
                              "param_name": facet, "value": val, "index_value": "1", "index_name": "tier",
                              "extra_index_values": [("period", "p2030")], "data_type": "float"})
    with pytest.raises(ValueError, match="names 'price_ladder_cumulative'"):
        write_sheet_data_to_db([sheet], f"sqlite:///{db_path}", purge_first=False, keep_entities=True)


def test_blank_template_has_the_time_fee_sheet(tmp_path) -> None:
    """A fee takes a time map, so a template exported from an empty database has constraint_sense_t (as it has
    commodity_t); the multi-index sheet of a period + time fee appears when the database holds one."""
    src = tmp_path / "blank.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(src))
    xlsx = tmp_path / "blank.xlsx"
    export_to_excel(f"sqlite:///{src}", str(xlsx), include_advanced=True)
    wb = openpyxl.load_workbook(str(xlsx), read_only=True)
    try:
        names = set(wb.sheetnames)
    finally:
        wb.close()
    assert {"constraint_sense_t", "constraint_fee_above", "constraint_fee_below"} <= names
    assert {"flowGroup_t", "fg_fee_above_max_cumul", "fg_fee_below_min_cumul", "fg_fee_above_max_inst",
            "fg_fee_below_min_inst"} <= names


def test_period_time_fee_sheet_says_two_levels(exported) -> None:
    """The multi-index sheet of a period + time fee holds 2-level maps: no data type label of it says 3d-map (the
    schema's rank 3 is the period + tier ladder's)."""
    _out, xlsx = exported
    wb = openpyxl.load_workbook(str(xlsx), read_only=True)
    try:
        cells = [str(c) for row in wb["constraint_sense_s_fee_above"].iter_rows(values_only=True) for c in row
                 if c is not None]
    finally:
        wb.close()
    assert not [c for c in cells if "3d-map" in c]
