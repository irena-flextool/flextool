"""Workbook round-trip of the compliance fees ``constraint.fee_above`` / ``fee_below`` in every shape they take: a
constant, a period map, a time map, a period + time map, a tier ladder and a period + tier ladder; and of the four
flow-group fees (``flowGroup.fee_above_max_cumulative_flow`` ...) in theirs (no time shapes on a cumulative fee), and
of the profile fees ``fee_above`` / ``fee_below`` of ``unit__node__profile``, ``connection__profile`` and
``storage__profile`` as constants, period maps and ladders; and of the CO2-cap fees ``group.fee_above_co2_max_annual``
(constant, period map, ladder, period + tier ladder) and ``fee_above_co2_max_cumulative`` (constant, ladder).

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
from spinedb_api import Map

from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import db_of_workbook, new_db, plain, stored_values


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
# (class, entity byname, parameter, value): the profile fees, every shape on each of the three (multi-dimensional)
# classes: the time and period + time values are on the transposed _t and multi-index _s sheets, whose entity rows
# carry one cell per dimension.
_PROFILE_SHAPES: list[tuple[str, object]] = [
    ("const", 9.0),
    ("period", Map(["p2030", "p2040"], [3.0, 4.0], index_name="period")),
    ("time", Map(["t01", "t02"], [5.0, 6.0], index_name="time")),
    ("period_time", _period_time(7.0)),
    ("ladder", _ladder(16.0)),
    ("period_ladder", Map(["p2030", "p2040"], [_ladder(17.0), _ladder(47.0)], index_name="period")),
]
_PROFILE_BYNAME = {
    "unit__node__profile": lambda shape: (f"u_{shape}", f"n_{shape}", f"f_{shape}"),
    "connection__profile": lambda shape: (f"conn_{shape}", f"fc_{shape}"),
    "storage__profile": lambda shape: (f"st_{shape}", f"fs_{shape}"),
}
PROFILE_CASES: list[tuple[str, tuple[str, ...], str, object]] = [
    (cls, byname(shape), f"fee_{side}", value)
    for cls, byname in _PROFILE_BYNAME.items() for shape, value in _PROFILE_SHAPES for side in ("above", "below")
]
# Not fees, the same transposed-sheet paths: a reservation time series of reserve__upDown__group (three
# dimensions) and other_operational_cost of the merged unit__inputNode / unit__outputNode sheets (two dimensions and
# a filter row telling the class): a time series on unit_node_t and a stochastic-time map on unit_node_s.
RESERVATION_BYNAME = ("primary", "up", "grid")
RESERVATION = Map(["t01", "t02"], [40.0, 45.0], index_name="time")
_STOCHASTIC_COST = Map(["fc1", "real"], [
    Map(["t01"], [Map(["t01", "t02"], [v, v + 1.0], index_name="time")], index_name="analysis_time")
    for v in (2.0, 4.0)], index_name="branch")
# A parameter that takes both a stochastic map (3 levels, the _s sheet) and a period + time map (2 levels, the _pt
# sheet), both kinds on one class: unit.efficiency (one dimension), reserve__upDown__group.reservation (three) and
# the merged unit__inputNode other_operational_cost (two, and the filter row).
MULTIDIM_CASES: list[tuple[str, tuple[str, ...], str, object]] = [
    ("reserve__upDown__group", RESERVATION_BYNAME, "reservation", RESERVATION),
    ("reserve__upDown__group", ("primary", "down", "grid"), "reservation", Map(["fc1", "real"], [
        Map(["t01"], [Map(["t01", "t02"], [v, v + 5.0], index_name="time")], index_name="analysis_time")
        for v in (30.0, 35.0)], index_name="branch")),
    ("reserve__upDown__group", ("secondary", "up", "grid"), "reservation", _period_time(50.0)),
    ("unit__outputNode", ("u_out", "n_out"), "other_operational_cost",
     Map(["t01", "t02"], [1.5, 2.5], index_name="time")),
    ("unit__inputNode", ("u_in", "n_in"), "other_operational_cost", _STOCHASTIC_COST),
    ("unit__inputNode", ("u_in2", "n_in2"), "other_operational_cost", _period_time(60.0)),
    ("unit", ("u_eff_s",), "efficiency", Map(["fc1", "real"], [
        Map(["t01"], [Map(["t01", "t02"], [v, v + 0.05], index_name="time")], index_name="analysis_time")
        for v in (0.4, 0.5)], index_name="branch")),
    ("unit", ("u_eff_pt",), "efficiency", _period_time(0.3)),
]
# (group, parameter, value): every shape each CO2-cap fee takes.
CO2_CASES: list[tuple[str, str, object]] = [
    ("g_const", "fee_above_co2_max_annual", 100.0),
    ("g_period", "fee_above_co2_max_annual", Map(["p2030", "p2040"], [80.0, 120.0], index_name="period")),
    ("g_ladder", "fee_above_co2_max_annual", _ladder(60.0)),
    ("g_period_ladder", "fee_above_co2_max_annual",
     Map(["p2030", "p2040"], [_ladder(61.0), _ladder(91.0)], index_name="period")),
    ("g_const", "fee_above_co2_max_cumulative", 70.0),
    ("g_ladder", "fee_above_co2_max_cumulative", _ladder(65.0)),
]
_FEE_PARAMS = {("constraint", "fee_above"), ("constraint", "fee_below"), *(("flowGroup", p) for p in _FG_ALL),
               *((cls, f"fee_{side}") for cls in ("unit__node__profile", "connection__profile", "storage__profile")
                 for side in ("above", "below")), *((cls, param) for cls, _b, param, _v in MULTIDIM_CASES),
               ("group", "fee_above_co2_max_annual"), ("group", "fee_above_co2_max_cumulative")}


#: The elements of a multi-dimensional entity, made with it.
_ELEMENTS = {"unit__node__profile": ("unit", "node", "profile"), "connection__profile": ("connection", "profile"),
             "storage__profile": ("storage", "profile"), "reserve__upDown__group": ("reserve", "upDown", "group"),
             "unit__inputNode": ("unit", "node"), "unit__outputNode": ("unit", "node"), "unit": ()}


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple:
    out = tmp_path_factory.mktemp("xlsx_fee_rt")
    rows = [("constraint", (name,), param, value) for name, above, below in VALUES
            for param, value in (("fee_above", above), ("fee_below", below))]
    rows += [("flowGroup", (name,), param, value) for name, param, value in FG_CASES]
    rows += [("group", (name,), param, value) for name, param, value in CO2_CASES]
    rows += [*PROFILE_CASES, *MULTIDIM_CASES]
    entities = [entity for cls, byname, _param, _value in rows
                for entity in (*((dim, (name,)) for dim, name in zip(_ELEMENTS.get(cls, ()), byname)), (cls, byname))]
    url = new_db(out / "src.sqlite", entities=list(dict.fromkeys(entities)),
                 parameter_values=[(*row, "base") for row in rows])
    export_to_excel(url, str(out / "rt.xlsx"), include_advanced=True)
    return out, out / "rt.xlsx"


def _import(out, xlsx) -> dict:
    values = stored_values(db_of_workbook(xlsx, out / f"rt_{xlsx.stem}.sqlite"))
    return {(_name(byname), param): value for (cls, byname, param, _alt), value in values.items()
            if (cls, param) in _FEE_PARAMS}


def _name(byname: tuple[str, ...]) -> "str | tuple[str, ...]":
    """A one-dimensional entity by its name, a multi-dimensional one by its byname."""
    return byname[0] if len(byname) == 1 else tuple(byname)


@pytest.fixture(scope="module")
def round_tripped(exported) -> dict:
    return _import(*exported)


@pytest.mark.parametrize("name,param,value", CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES])
def test_fee_survives_workbook_round_trip(round_tripped, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {name} was lost on the workbook round-trip"
    assert plain(round_tripped[(name, param)]) == plain(value)


@pytest.mark.parametrize("name,param,value", FG_CASES, ids=[f"{c[0]}-{c[1]}" for c in FG_CASES])
def test_flowgroup_fee_survives_workbook_round_trip(round_tripped, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {name} was lost on the workbook round-trip"
    assert plain(round_tripped[(name, param)]) == plain(value)


@pytest.mark.parametrize("cls,byname,param,value", PROFILE_CASES,
                         ids=[f"{c[0]}-{'_'.join(c[1])}-{c[2]}" for c in PROFILE_CASES])
def test_profile_fee_survives_workbook_round_trip(round_tripped, cls, byname, param, value) -> None:
    assert (byname, param) in round_tripped, f"{param} of {cls} {byname} was lost on the workbook round-trip"
    assert plain(round_tripped[(byname, param)]) == plain(value)


@pytest.mark.parametrize("name,param,value", CO2_CASES, ids=[f"{c[0]}-{c[1]}" for c in CO2_CASES])
def test_co2_fee_survives_workbook_round_trip(round_tripped, name, param, value) -> None:
    assert (name, param) in round_tripped, f"{param} of {name} was lost on the workbook round-trip"
    assert plain(round_tripped[(name, param)]) == plain(value)


def test_reservation_time_series_survives_workbook_round_trip(round_tripped) -> None:
    """primary / up / grid: t01 40, t02 45 (a 1-level time map on the reserve__upDown__group _t sheet)."""
    assert plain(round_tripped[(RESERVATION_BYNAME, "reservation")]) == ("time", (("t01", 40.0), ("t02", 45.0)))


@pytest.mark.parametrize("cls,byname,param,value", MULTIDIM_CASES,
                         ids=[f"{c[0]}-{'_'.join(c[1])}-{c[2]}" for c in MULTIDIM_CASES])
def test_multi_index_value_survives_workbook_round_trip(round_tripped, cls, byname, param, value) -> None:
    """Every stochastic and period + time value, also when one class (and parameter) holds both kinds."""
    assert plain(round_tripped[(_name(byname), param)]) == plain(value)


def test_period_time_and_stochastic_maps_have_sheets_of_their_own(exported) -> None:
    """unit: efficiency is one of several stochastic parameters (unit_s_efficiency) and the only one with a period +
    time value (unit_pt); reserve__upDown__group and the merged unit__inputNode / unit__outputNode get _s and _pt."""
    _out, xlsx = exported
    wb = openpyxl.load_workbook(str(xlsx), read_only=True)
    try:
        order = list(wb.sheetnames)
    finally:
        wb.close()
    assert {"unit_s_efficiency", "unit_pt", "reserve_group_s", "reserve_group_pt", "unit_node_s",
            "unit_node_pt"} <= set(order)
    # A class's sheets stay together: ..._t, its _s sheets, then the unlisted _pt sheet.
    for base, s_sheet in (("unit", "unit_s_min_load"), ("reserve_group", "reserve_group_s"),
                          ("unit_node", "unit_node_s")):
        assert order.index(f"{base}_t") < order.index(s_sheet) < order.index(f"{base}_pt") == \
            order.index(s_sheet) + 1, (base, order)


def test_merged_class_values_survive_workbook_round_trip(exported, round_tripped) -> None:
    """u_out / n_out (unit__outputNode): t01 1.5, t02 2.5 on unit_node_t; u_in / n_in (unit__inputNode): branch fc1
    2, 3 and real 4, 5 over t01, t02 (analysis time t01) on unit_node_s; each under its own class."""
    assert plain(round_tripped[(("u_out", "n_out"), "other_operational_cost")]) == (
        "time", (("t01", 1.5), ("t02", 2.5)))
    assert plain(round_tripped[(("u_in", "n_in"), "other_operational_cost")]) == ("branch", tuple(
        (b, ("analysis_time", (("t01", ("time", (("t01", v), ("t02", v + 1.0)))),))) for b, v in (("fc1", 2.0),
                                                                                                    ("real", 4.0))))
    out, xlsx = exported
    with open_database_mapping(f"sqlite:///{out / f'rt_{xlsx.stem}.sqlite'}") as db:
        classes = {tuple(p["entity_byname"]): p["entity_class_name"] for p in db.get_parameter_value_items()
                   if p["parameter_definition_name"] == "other_operational_cost"}
    assert classes == {("u_out", "n_out"): "unit__outputNode", ("u_in", "n_in"): "unit__inputNode",
                       ("u_in2", "n_in2"): "unit__inputNode"}


def test_no_extra_fee_values(round_tripped) -> None:
    assert set(round_tripped) == ({(name, param) for name, param, _ in (*CASES, *FG_CASES, *CO2_CASES)}
                                  | {(byname, param) for _cls, byname, param, _ in PROFILE_CASES}
                                  | {(_name(byname), param) for _cls, byname, param, _ in MULTIDIM_CASES})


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
    assert {"group_fee_above_co2_max_annual", "group_fee_above_co2_max_cumul"} <= names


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
        assert plain(values[(name, param)]) == plain(value), (name, param)
    for _cls, byname, param, value in PROFILE_CASES:
        assert plain(values[(byname, param)]) == plain(value), (byname, param)


def _with_the_names_of_data_version_89(xlsx, target) -> None:
    """A copy of the workbook as FlexTool 4.8.1 wrote it: the version cell 89, and every cell that is a parameter or a
    ``co2_method`` choice which data version 90 renamed (column heads, ``ladder`` rows, values) with the old name."""
    from flextool.process_inputs.read_self_describing_excel import NAVIGATE_VERSION_LABEL
    from flextool.update_flextool.db_migration.v90_names import V90_CO2_CHOICES, V90_RENAMES

    old = {new: name for _cls, name, new in V90_RENAMES} | {new: name for name, new in V90_CO2_CHOICES.items()}
    wb = openpyxl.load_workbook(str(xlsx))
    try:
        for sheet in wb:
            for cell in (cell for row in sheet.iter_rows() for cell in row):
                if cell.value == NAVIGATE_VERSION_LABEL:
                    sheet.cell(cell.row, cell.column + 1).value = 89
                elif isinstance(cell.value, str) and cell.value.removeprefix("parameter: ") in old:
                    cell.value = cell.value.replace(name := cell.value.removeprefix("parameter: "), old[name])
        wb.save(str(target))
    finally:
        wb.close()


def test_a_workbook_with_the_names_of_an_older_data_version_is_imported(tmp_path) -> None:
    """A workbook of data version 89 names the CO2 limits, their fee ladders and the shares of a unit's output as that
    version did: the import takes them under those names, and the upgrade renames them."""
    from flextool.process_inputs import detect_excel_format
    from flextool.process_inputs.workbook_import import import_workbook

    rows = [("group", ("g",), "co2_method", "price_annual_cumulative"), ("group", ("g",), "co2_price", 3.0),
            ("group", ("g",), "co2_max_annual", Map(["p2030", "p2040"], [2e6, 1e6], index_name="period")),
            ("group", ("g",), "co2_max_cumulative", 5e6), ("group", ("g",), "fee_above_co2_max_annual", _ladder(60.0)),
            ("group", ("g",), "fee_above_co2_max_cumulative", _ladder(65.0)),
            ("unit__outputNode", ("chp", "heat"), "max_share_of_capacity", 0.8),
            ("unit__outputNode", ("chp", "heat"), "min_share_of_min_load", 0.5)]
    entities = [("group", ("g",)), ("unit", ("chp",)), ("node", ("heat",)), ("unit__outputNode", ("chp", "heat"))]
    url = new_db(tmp_path / "src.sqlite", entities=entities, parameter_values=[(*row, "base") for row in rows])
    export_to_excel(url, str(tmp_path / "now.xlsx"), include_advanced=True, verbose=False)
    _with_the_names_of_data_version_89(tmp_path / "now.xlsx", tmp_path / "v89.xlsx")
    assert detect_excel_format(tmp_path / "v89.xlsx").version == 89
    import_workbook(tmp_path / "v89.xlsx", tmp_path / "back.sqlite")
    values = stored_values(f"sqlite:///{(tmp_path / 'back.sqlite').as_posix()}")
    assert {key[:3]: plain(value) for key, value in values.items() if key[0] in ("group", "unit__outputNode")} == {
        (cls, byname, name): plain(value) for cls, byname, name, value in rows}


def test_ladder_without_its_parameter_name_is_refused(tmp_path) -> None:
    """A fee ladder on a sheet without a ``ladder`` row, whose name is no parameter's, could belong to fee_above or
    fee_below (both take ``tier`` ladders): the import says so instead of picking one."""
    from flextool.process_inputs.read_self_describing_excel import EntityClassDef, SheetData, SheetMetadata

    db_path = tmp_path / "ambiguous.sqlite"
    new_db(db_path)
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
    """A ``ladder`` row is taken at its word: a ladder of a commodity can only be price_ladder_annual or
    price_ladder_cumulative, so a ladder row naming ``price`` is an error, not a silent relabel."""
    from flextool.process_inputs.read_self_describing_excel import EntityClassDef, SheetData, SheetMetadata

    db_path = tmp_path / "misnamed.sqlite"
    new_db(db_path)
    meta = SheetMetadata(sheet_name="price_ladder_annual", ladder_parameter="price")
    meta.entity_classes = [EntityClassDef("commodity", ["commodity"])]
    sheet = SheetData(sheet_name=meta.sheet_name, metadata=meta)
    for facet, val in (("price", 10.0), ("quantity", 100.0)):
        sheet.records.append({"alternative": "base", "entity_class": "commodity", "entity_byname": ("coal",),
                              "param_name": facet, "value": val, "index_value": "1", "index_name": "tier",
                              "extra_index_values": [("period", "p2030")], "data_type": "float"})
    with pytest.raises(ValueError, match="names 'price', .* can only be price_ladder_annual or price_ladder_cumulative"):
        write_sheet_data_to_db([sheet], f"sqlite:///{db_path}", purge_first=False, keep_entities=True)


def test_blank_template_has_the_time_fee_sheet(tmp_path) -> None:
    """A fee takes a time map, so a template exported from an empty database has constraint_sense_t (as it has
    commodity_t); the multi-index sheet of a period + time fee appears when the database holds one."""
    src = tmp_path / "blank.sqlite"
    new_db(src)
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


def test_earlier_multi_index_sheet_of_a_multi_dimensional_class_is_skipped(tmp_path) -> None:
    """An _s sheet of FlexTool 4.8 or earlier carried one entity row (the first element of the name) above the
    alternative row: its columns are skipped, never read as an entity named after the alternative and a value."""
    wb = openpyxl.Workbook()
    try:
        ws = wb.active
        ws.title = "reserve_group_s"
        ws.cell(row=1, column=4, value="parameter: reservation | data type: float (3d-map)")
        ws.cell(row=2, column=4, value="entity: reserve, upDown, group")
        ws.cell(row=2, column=5, value="primary")
        for col, label in enumerate(("index: branch", "index: analysis_time", "index: time", "alternative"), start=1):
            ws.cell(row=3, column=col, value=label)
        ws.cell(row=3, column=5, value="base")
        for row, (t, v) in enumerate((("t01", 2.0), ("t02", 3.0)), start=4):
            for col, cell in enumerate(("real", "t01", t), start=1):
                ws.cell(row=row, column=col, value=cell)
            ws.cell(row=row, column=5, value=v)
        old = tmp_path / "old_s.xlsx"
        wb.save(str(old))
    finally:
        wb.close()
    sheets = read_self_describing_excel(str(old))
    assert [r for sheet in sheets for r in sheet.records] == []


def test_merged_sheets_read_without_filter_warnings(exported, caplog) -> None:
    """The blank and reference-block columns of unit_node_t / unit_node_s are not entity columns: no warning."""
    _out, xlsx = exported
    with caplog.at_level("WARNING"):
        read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    assert not [r.message for r in caplog.records if "didn't match any entity class" in r.message]
