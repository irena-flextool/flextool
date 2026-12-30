"""Every parameter and value list of data version 91 goes through an Excel workbook, and a workbook of version 90 (FlexTool 4.8.2 to 4.8.4) imports with
the values of version 91.

The expected values are those written into the source database; for the workbook of version 90 they follow from the upgrade's rules: a
choice with the DC power flow in ``reduce_system_detail_method`` is split in two parameters, a value without it switches the new one off
only where another alternative of the solve has it, and a null stays a null in both.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest
from spinedb_api import Map

from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs import detect_excel_format
from flextool.process_inputs.workbook_import import import_workbook
from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import db_of_workbook, new_db, plain, stored_values
from tests.update_flextool._rerun import at_version, copy_db, url_of
from tests.update_flextool.test_v91_network_detail import _add


def _map(name: str, values: dict) -> Map:
    return Map(list(values), list(values.values()), index_name=name)


#: ``{(class, parameter): the members of its value list}``: the choices that version 91 adds or changes.
CHOICES = {
    ("connection", "capacity_integrality_method"): ["linear", "integer"],
    ("connection", "large_failure_method"): ["whole_flow", "equal_circuit_share"],
    ("group", "n_1_monitored_lines"): ["yes", "no"],
    ("group", "n_1_outage_method"): ["lines_and_plants", "lines"],
    ("group", "transfer_method"): ["use_connection_transfer_methods", "no_losses_no_variable_cost", "regular", "exclusive_mip", "variable_cost_only",
                                   "dc_power_flow_n_0", "unidirectional", "dc_power_flow_n_1"],
    ("solve", "n_1_solve_method"): ["automatic", "all_constraints", "violated_constraints"],
    ("solve", "reduce_network_detail_method"): ["none", "whole_units", "n_1", "whole_units_n_1", "dc_power_flow", "whole_units_dc_power_flow"],
    ("solve", "reduce_system_detail_method"): ["none", "reserves", "inertia", "non_synchronous", "inertia_non_synchronous",
                                               "reserves_inertia_non_synchronous"],
    ("storage", "large_failure_method"): ["whole_flow", "full_subunit_always", "equal_subunit_share"],
    ("unit", "large_failure_method"): ["whole_flow", "full_subunit_always", "full_subunit_when_online", "equal_subunit_share", "exact_subunit"],
}
_TIME = _map("time", {"t1": 1.2, "t2": 1.0, "t10": 1.35})
#: The numbers, one alternative each: a constant, a map over periods (with an empty entry), over time and over both.
NUMBERS = {
    ("group", "penalty_n_1_overload"): [700.0, _map("period", {"p2030": 900.0, "p2025": None}), None],
    ("connection", "post_outage_rating_ratio"): [
        1.2, _map("period", {"p2030": 1.1, "p2025": 1.3}), _TIME, _map("period", {"p2025": _TIME, "p2030": _map("time", {"t1": 1.5, "t2": None})}), None],
}
#: Where each parameter of version 91 stands: the sheets of a workbook with the values above.
SHEETS = {
    **{key: {f"{key[0]}_c"} for key in CHOICES if key[0] != "solve"}, **{key: {"solve"} for key in CHOICES if key[0] == "solve"},
    ("group", "penalty_n_1_overload"): {"group_c", "group_p"},
    ("connection", "post_outage_rating_ratio"): {"connection_c", "connection_p", "connection_t", "connection_s"},
}
REMOVED = {"candidate_precapacity_to_avoid_big_m"}


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> tuple[str, dict]:
    """A database with an entity ``x`` per class and the value ``i`` of each parameter in alternative ``a<i>``, and those values."""
    expected = {(cls, ("x",), name, f"a{i}"): value for (cls, name), values in {**{k: [*v, None] for k, v in CHOICES.items()}, **NUMBERS}.items()
                for i, value in enumerate(values)}
    alternatives = sorted({alternative for *_rest, alternative in expected})
    path = tmp_path_factory.mktemp("v91w") / "source.sqlite"
    url = new_db(path, alternatives=alternatives, entities=[[cls, "x", None] for cls in sorted({cls for cls, _name in SHEETS})])
    with open_database_mapping(url) as db:
        for (cls, (entity,), name, alternative), value in expected.items():
            _add(db, cls, entity, name, alternative, value)
        db.commit_session("the values of version 91")
    return url, {key: plain(value) for key, value in expected.items()}


def _of_x(url: str) -> dict:
    return {key: plain(value) for key, value in stored_values(url).items() if key[1] == ("x",)}


def _parameters(book) -> dict[tuple[str, str], set[str]]:
    """``{(class, parameter): sheets}`` of the columns of the workbook: a sheet of a class is ``<class>`` or ``<class>_<kind>``.  The names stand in the
    row with the label ``parameter``, or in a label ``parameter: <name> | data type: ...`` of a sheet of one parameter with time steps."""
    found: dict[tuple[str, str], set[str]] = {}
    for ws in book.worksheets:
        cls = ws.title[:-2] if ws.title[-2:] in ("_c", "_p", "_t", "_s") else ws.title
        for row in ws.iter_rows(max_row=8, values_only=True):
            cells = [str(cell) for cell in row if cell is not None]
            names = cells if "parameter" in cells else [c.removeprefix("parameter: ").split(" | ")[0] for c in cells if c.startswith("parameter: ")]
            for name in names:
                found.setdefault((cls, name), set()).add(ws.title)
    return found


@pytest.mark.parametrize("compact", [False, True], ids=["full", "compact"])
def test_the_parameters_of_version_91_go_through_a_workbook(source, tmp_path: Path, compact: bool) -> None:
    url, expected = source
    xlsx = tmp_path / "book.xlsx"
    export_to_excel(url, str(xlsx), omit_empty_columns=compact, omit_empty_sheets=compact, units_row=True, verbose=False)
    assert _of_x(db_of_workbook(xlsx, tmp_path / "back.sqlite")) == expected

    book = openpyxl.load_workbook(xlsx)
    columns = _parameters(book)
    assert {key: columns.get(key, set()) for key in SHEETS} == SHEETS
    assert not REMOVED & {name for _cls, name in columns}
    listed = {cell for row in book["navigate"].iter_rows(values_only=True) for cell in row}
    assert set().union(*SHEETS.values()) <= listed


def test_the_shipped_schema_has_these_choices(source) -> None:
    """The choices above are all choices of the schema, in the order of the drop-down of a cell."""
    with open_database_mapping(source[0]) as db:
        for (cls, name), members in CHOICES.items():
            definition = db.get_item("parameter_definition", entity_class_name=cls, name=name)
            items = db.get_items("list_value", parameter_value_list_name=definition["parameter_value_list_name"])
            assert [item["parsed_value"] for item in sorted(items, key=lambda item: item["index"])] == members, (cls, name)


#: The values at version 90, one letter per alternative.
FULL = "reserves_inertia_non_synchronous"
BEFORE = {
    ("group", "x", "transfer_method"): {"A": "dc_power_flow_with_angles", "B": "regular", "C": None},
    ("group", "x", "candidate_precapacity_to_avoid_big_m"): {"A": 0.1},
    ("group", "x", "base_MVA"): {"A": 100.0},
    ("solve", "x", "reduce_system_detail_method"): {"A": FULL + "_dc_power_flow", "B": "inertia", "C": None},
    ("solve", "y", "reduce_system_detail_method"): {"A": "dc_power_flow"},
    ("solve", "z", "reduce_system_detail_method"): {"A": "reserves", "B": "none"},
}
AFTER = {
    ("group", "x", "transfer_method"): {"A": "dc_power_flow_n_0", "B": "regular", "C": None},
    ("group", "x", "base_MVA"): {"A": 100.0},
    ("solve", "x", "reduce_system_detail_method"): {"A": FULL, "B": "inertia", "C": None},
    ("solve", "x", "reduce_network_detail_method"): {"A": "dc_power_flow", "B": "none", "C": None},
    ("solve", "y", "reduce_system_detail_method"): {"A": "none"},
    ("solve", "y", "reduce_network_detail_method"): {"A": "dc_power_flow"},
    ("solve", "z", "reduce_system_detail_method"): {"A": "reserves", "B": "none"},
}


def _flat(values: dict) -> dict:
    return {(cls, (entity,), name, alternative): value for (cls, entity, name), by_alternative in values.items() for alternative, value in by_alternative.items()}


def test_a_workbook_of_version_90_gets_the_values_of_version_91(tmp_path_factory, tmp_path: Path) -> None:
    """With the sheets and columns that the model needs, as the window writes it; its import is the way of "Update to current version"."""
    path = copy_db(at_version(tmp_path_factory, 90), tmp_path / "v90.sqlite")
    with open_database_mapping(url_of(path)) as db:
        for alternative in "ABC":
            db.add_alternative(name=alternative)
        for cls, entity in sorted({(cls, entity) for cls, entity, _name in BEFORE}):
            db.add_entity(entity_class_name=cls, name=entity)
        for (cls, (entity,), name, alternative), value in _flat(BEFORE).items():
            _add(db, cls, entity, name, alternative, value)
        db.commit_session("a model of version 90")
    xlsx, target = tmp_path / "v90.xlsx", tmp_path / "current.sqlite"
    export_to_excel(url_of(path), str(xlsx), omit_empty_columns=True, omit_empty_sheets=True, verbose=False)
    assert detect_excel_format(xlsx).version == 90
    import_workbook(xlsx, target)
    values = {key: value for key, value in stored_values(url_of(target)).items() if key[1] in {("x",), ("y",), ("z",)}}
    assert values == _flat(AFTER)
