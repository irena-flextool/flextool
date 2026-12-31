"""Workbook round-trip of the value shapes database version 77 allows.

Builds a database from the live master template (never a checked-in
.sqlite), writes one value of every newly allowed shape, exports it to xlsx,
imports the workbook into a fresh template and compares the values.  Also
checks that the behaviour-change markers (database metadata) survive the
round-trip, as the xlsx "update version" flow relies on it.
"""
from __future__ import annotations

import pytest
from spinedb_api import Array, Map

from flextool.process_inputs.read_self_describing_excel import (
    read_behaviour_markers,
)
from flextool.process_inputs.write_self_describing_to_db import (
    write_sheet_data_to_db,
)
from flextool.update_flextool.db_handle import open_database_mapping

from tests.db_utils import new_db, plain, round_trip, stored_values

MARKER = ("flextool_behaviour_change:user_constraint_prebuilt_nets_retirements", "77")


def _period_time(values: dict[str, dict[str, float]]) -> Map:
    return Map(
        indexes=list(values),
        values=[Map(indexes=list(v), values=list(v.values()), index_name="time") for v in values.values()],
        index_name="period",
    )


def _period(values: dict[str, float]) -> Map:
    return Map(indexes=list(values), values=list(values.values()), index_name="period")


def _time(values: dict[str, float]) -> Map:
    return Map(indexes=list(values), values=list(values.values()), index_name="time")


# (entity_class, entity_byname, parameter, value)
VALUES = [
    ("profile", ("p_const",), "profile", 0.4),
    ("profile", ("p_time",), "profile", _time({"t01": 0.1, "t02": 0.2})),
    ("profile", ("p_2d",), "profile", _period_time({"p2030": {"t01": 0.3, "t02": 0.4},
                                                     "p2040": {"t01": 0.5, "t02": 0.6}})),
    ("unit", ("u1",), "efficiency", _period_time({"p2030": {"t01": 0.4, "t02": 0.45},
                                                  "p2040": {"t01": 0.5, "t02": 0.55}})),
    ("unit", ("u1",), "efficiency_at_min_load", _period_time({"p2030": {"t01": 0.3, "t02": 0.35}})),
    ("connection", ("c_line",), "efficiency", _period_time({"p2030": {"t01": 0.9, "t02": 0.95}})),
    ("storage", ("bat",), "self_discharge_loss", _period_time({"p2030": {"t01": 0.01, "t02": 0.02}})),
    ("unit", ("u1",), "invest_max_period", 250.0),
    ("unit", ("u1",), "startup_cost", _period({"p2030": 10.0, "p2040": 12.0})),
    ("node", ("n1",), "penalty_method", "off"),
    ("node", ("n1",), "energy_margin_adder", _period_time({"p2030": {"t01": 1.0, "t02": 2.0}})),
    # A solve's period Array: empty and with one period (realized_periods takes over from the v84-removed
    # shared_operation_periods, the same shape).
    ("solve", ("s_empty",), "realized_periods", Array([], value_type=str)),
    ("solve", ("s_one",), "realized_periods", Array(["p2030"])),
    # v84: the investment-solve branching choice.
    ("solve", ("s_one",), "invest_solve_branching_method", "investments_after_reveal_period"),
    ("group", ("g_retire",), "retire_max_period", 75.0),
    ("group", ("g_retire",), "invest_method", "retire_period"),
    ("group", ("g_off",), "invest_method", "not_active"),
    ("constraint", ("c1",), "constant", _period({"p2030": 5.0, "p2040": 6.0})),
    # v79: the group inertia and non-synchronous limits take time and period + time maps.
    ("group", ("g_inertia",), "inertia_limit", _time({"t01": 200.0, "t02": 800.0})),
    ("group", ("g_inertia",), "non_synchronous_limit", _period_time({"p2030": {"t01": 0.2, "t02": 0.6}})),
    # v85: a storage of its own class, on node n1.
    ("storage", ("bat",), "storage_method", "node_is_the_storage"),
    ("storage", ("bat",), "unit_size_energy", 100.0),
    ("storage", ("bat",), "number_of_existing_storages", _period({"p2030": 1.0, "p2040": 0.6})),
    ("storage", ("bat",), "storage_state_start", 0.5),
    ("storage", ("bat",), "availability", _time({"t01": 0.9, "t02": 0.8})),
    ("storage", ("bat",), "constraint_state_coeff", Map(["c1"], [2.0], index_name="constraint")),
    ("storage__profile", ("bat", "p_const"), "profile_method", "upper_limit"),
]
#: v85 links without parameters: (class, byname).
LINKS = [("storage__node", ("bat", "n1")), ("group__storage", ("g_retire", "bat"))]


@pytest.fixture(scope="module")
def round_tripped(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, list, str]:
    folder = tmp_path_factory.mktemp("v77_rt")
    url = round_trip(new_db(folder / "src.sqlite", entities=[*dict.fromkeys(row[:2] for row in VALUES), *LINKS],
                            entity_alternatives=[("storage", ("bat",), "base", True)],
                            parameter_values=[(*row, "base") for row in VALUES], metadata=[MARKER]), folder)
    xlsx = str(folder / "book.xlsx")
    write_sheet_data_to_db([], url, purge_first=False, markers=read_behaviour_markers(xlsx))

    result: dict = stored_values(url)
    with open_database_mapping(url) as db:
        markers = [(m["name"], m["value"]) for m in db.get_items("metadata")]
        result["entities"] = {(e["entity_class_name"], tuple(e["entity_byname"])) for e in db.get_items("entity")}
        result["active"] = {(a["entity_class_name"], tuple(a["entity_byname"]), a["alternative_name"]): a["active"]
                            for a in db.get_items("entity_alternative")}
    return result, markers, xlsx


@pytest.mark.parametrize("cls,byname,name,value", VALUES, ids=[f"{v[0]}.{v[2]}.{v[1][0]}" for v in VALUES])
def test_value_survives_workbook_round_trip(round_tripped, cls, byname, name, value) -> None:
    result, _, _ = round_tripped
    key = (cls, byname, name, "base")
    assert key in result, f"{cls}.{name} of {byname[0]} was lost on the workbook round-trip"
    assert plain(result[key]) == plain(value)


def test_behaviour_markers_survive_workbook_round_trip(round_tripped) -> None:
    _, markers, _ = round_tripped
    assert MARKER in markers


def test_group_limits_by_time_are_on_the_time_sheets(round_tripped) -> None:
    """inertia_limit's time map is written to the group time-series sheet (group_t), non_synchronous_limit's
    period + time map to the group (period, time) sheet (group_s…), as unit.efficiency's; neither is left on the
    period-only sheets.  The round-trip itself is test_value_survives_workbook_round_trip."""
    import openpyxl

    _, _, xlsx = round_tripped
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    found: dict[str, set[str]] = {}
    for ws in wb.worksheets:
        if ws.title.startswith("group_"):
            for row in ws.iter_rows(values_only=True):
                for cell in row:
                    if cell in ("inertia_limit", "non_synchronous_limit"):
                        found.setdefault(cell, set()).add(ws.title)
    wb.close()
    assert "group_t" in found.get("inertia_limit", set()), found
    assert any(t.startswith("group_s") for t in found.get("non_synchronous_limit", set())), found


def test_restored_markers_keep_one_item_per_name(tmp_path) -> None:
    """The import's own upgrade may already have written a marker the workbook also carries, with another value.
    Restoring matches by name: one item per name, the JSON rewrite lists merged (database items first), a plain
    value taken from the workbook."""
    import json

    rt = tmp_path / "target.sqlite"
    new_db(rt)
    url = f"sqlite:///{rt}"
    rewritten = "flextool_behaviour_change:storage_fix_method_rewritten"
    stored = {"since": 77, "rewrites": [["ev", "A", "fix_start", "fix_nothing"]], "undecided": []}
    restored = {"since": 77,
                "rewrites": [["ev", "A", "fix_start", "fix_nothing"], ["bat", "B", "fix_end", "fix_nothing"]],
                "undecided": [["n", "C", "fix_start", ["S1", "S2"]]]}
    with open_database_mapping(url) as db:
        db.add_item("metadata", name=rewritten, value=json.dumps(stored))
        db.add_item("metadata", name=MARKER[0], value="76")
        db.commit_session("markers of the import's own upgrade")
    write_sheet_data_to_db([], url, purge_first=False, markers=[(rewritten, json.dumps(restored)), MARKER])
    with open_database_mapping(url) as db:
        items = [(m["name"], m["value"]) for m in db.get_items("metadata")
                 if m["name"] in (rewritten, MARKER[0])]
    assert sorted(name for name, _ in items) == sorted([rewritten, MARKER[0]])
    values = dict(items)
    assert values[MARKER[0]] == MARKER[1]
    merged = json.loads(values[rewritten])
    assert merged["rewrites"] == [["ev", "A", "fix_start", "fix_nothing"], ["bat", "B", "fix_end", "fix_nothing"]]
    assert merged["undecided"] == [["n", "C", "fix_start", ["S1", "S2"]]]


def test_storage_links_and_activity_survive_workbook_round_trip(round_tripped) -> None:
    result, _, _ = round_tripped
    for link in LINKS:
        assert link in result["entities"], link
    assert result["active"][("storage", ("bat",), "base")] is True


def _sheet_rows(ws) -> list[tuple]:
    return [row for row in ws.iter_rows(values_only=True) if any(cell is not None for cell in row)]


def test_storage_sheets_of_the_workbook(round_tripped) -> None:
    """The storage has its own sheets: constants, periods, time series, its (period, time) availability, the
    constraint coefficients by constraint, its profiles, its node and its groups; the node sheets of the storage
    parameters before v85 (node_profile_c, node_constraint_c, node_s_availability) are gone, and storage_method
    comes right after the entity existence and entity description columns (as node_type on node_c)."""
    import openpyxl

    _, _, xlsx = round_tripped
    wb = openpyxl.load_workbook(xlsx, read_only=True)
    try:
        names = set(wb.sheetnames)
        for sheet in ("storage_c", "storage_p", "storage_t", "storage_constraint_c", "storage_profile_c",
                      "storage_node", "group_storage"):
            assert sheet in names, sheet
        assert not names & {"node_profile_c", "node_constraint_c", "node_s_availability", "storage_s",
                            "storage_profile", "storage_constraint"}
        constant = _sheet_rows(wb["storage_c"])
        header = next(row for row in constant if "storage_method" in row)
        node_header = next(row for row in _sheet_rows(wb["node_c"]) if "node_type" in row)
        assert header.index("storage_method") == node_header.index("node_type") == \
            header.index("entity existence") + 2 == header.index("entity description") + 1
        coeff = _sheet_rows(wb["storage_constraint_c"])
        assert any(row[1:3] == ("bat", "c1") and 2 in row[3:] for row in coeff), coeff
        periodic = _sheet_rows(wb["storage_p"])
        assert any("number_of_existing_storages" in row for row in periodic)
        assert not any("constraint_state_coeff" in row for row in periodic)
    finally:
        wb.close()
