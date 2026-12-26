"""An Excel round trip (export, then import into the master template) gives back every value of the database.

Compared: entities with their descriptions, entity alternatives, alternatives and scenarios with their
descriptions, scenario alternatives with their ranks, and every parameter value with its type and its indexes and
leaves in order.  Index names are not compared: the export names a map's index by its shape (``index_names.py``,
e.g. ``x`` becomes ``period``).  Two differences are by design: the import starts from the master template, whose
``upDown`` entities (with their descriptions) are there whether or not the source has them, and the ``model``
``version`` value of an old database is not exported (the data version travels on the navigate sheet).
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import pytest
from spinedb_api import Array, Map, from_database, to_database

from db_utils import json_to_db
from flextool._resources import package_data_path
from flextool.export_to_tabular.export_to_excel import export_to_excel
from flextool.process_inputs.read_self_describing_excel import read_self_describing_excel
from flextool.process_inputs.write_self_describing_to_db import write_sheet_data_to_db
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.initialize_database import initialize_database

MASTER_TEMPLATE = package_data_path("schemas/spinedb_schema.json")
FIXTURES = Path(__file__).parent / "fixtures"
CANONICAL = package_data_path("schemas/canonical_databases")
SOURCES = sorted(FIXTURES.glob("*.json")) + sorted(Path(CANONICAL).glob("*.json"))


def _canon(value: Any) -> Any:
    """*value* as comparable nested tuples: type, indexes and leaves in order, index names left out."""
    if isinstance(value, Map):
        return ("Map", tuple((str(i), _canon(v)) for i, v in zip(value.indexes, value.values)))
    if isinstance(value, Array):
        return ("Array", tuple(_canon(v) for v in value.values))
    if isinstance(value, float) and math.isnan(value):
        return ("float", "nan")
    return (type(value).__name__, value)


def _dump(path: Path) -> dict[str, dict]:
    contents: dict[str, dict] = {}
    with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
        contents["entity"] = {(e["entity_class_name"], tuple(e["entity_byname"])): e["description"] or None
                              for e in db.get_entity_items()}
        contents["entity_alternative"] = {
            (e["entity_class_name"], tuple(e["entity_byname"]), e["alternative_name"]): e["active"]
            for e in db.get_entity_alternative_items()}
        contents["alternative"] = {a["name"]: a["description"] or None for a in db.get_alternative_items()}
        contents["scenario"] = {s["name"]: s["description"] or None for s in db.get_scenario_items()}
        contents["scenario_alternative"] = {(s["scenario_name"], s["alternative_name"]): s["rank"]
                                            for s in db.get_scenario_alternative_items()}
        contents["parameter_value"] = {
            (p["entity_class_name"], tuple(p["entity_byname"]), p["parameter_name"], p["alternative_name"]):
                _canon(from_database(p["value"], p["type"]))
            for p in db.get_parameter_value_items()}
    return contents


@pytest.fixture(scope="module")
def template_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A database initialised from the master template, copied as the target of each import."""
    db = tmp_path_factory.mktemp("template") / "template.sqlite"
    initialize_database(str(MASTER_TEMPLATE), str(db))
    return db


@pytest.fixture(scope="module")
def template_entities(template_db: Path) -> dict:
    """The entities (with descriptions) the master template gives every imported database."""
    return _dump(template_db)["entity"]


def _round_trip(source: Path, tmp_path: Path, template_db: Path) -> tuple[dict, dict]:
    src = tmp_path / "src.sqlite"
    if source.parent == FIXTURES:
        json_to_db(source, src)
    else:
        initialize_database(str(source), str(src))
    xlsx = tmp_path / "round_trip.xlsx"
    export_to_excel(f"sqlite:///{src.as_posix()}", str(xlsx), include_advanced=True, verbose=False)
    dst = tmp_path / "dst.sqlite"
    shutil.copyfile(template_db, dst)
    sheets = read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    write_sheet_data_to_db(sheets, f"sqlite:///{dst.as_posix()}", purge_first=True, keep_entities=True)
    return _dump(src), _dump(dst)


@pytest.mark.nightly_heavy  # PR CI skips it (about 2.5 min on one worker); runs nightly (pyproject markers)
@pytest.mark.parametrize("source", SOURCES, ids=lambda p: f"{Path(p).parent.name}/{Path(p).stem}")
def test_round_trip_gives_back_every_value(source: Path, tmp_path: Path, template_db: Path,
                                           template_entities: dict) -> None:
    before, after = _round_trip(Path(source), tmp_path, template_db)
    for (cls, byname), description in list(after["entity"].items()):
        if (cls, byname) in template_entities and before["entity"].get((cls, byname)) != description:
            assert description == template_entities[(cls, byname)]  # the template's own entity, as it has it
            after["entity"].pop((cls, byname))
            before["entity"].pop((cls, byname), None)
    for key in [k for k in before["parameter_value"] if k[0] == "model" and k[2] == "version"]:
        before["parameter_value"].pop(key)
    for table in before:
        assert after[table] == before[table], table


def test_round_trip_keeps_orders_nulls_empties_and_descriptions(tmp_path: Path, template_db: Path) -> None:
    """``excel_round_trip_order.json``: what each value is in the fixture, written out by hand.

    Text order is not the stored order anywhere below: t1 < t10 < t11 < t12 < t2, p10 < p5, stage_da < stage_rt,
    s_a < s_b.  The solve s1 has solver_arguments next to its arrays in both alternatives, and in alt2 two period
    maps in opposite orders (p10, p5 / p5, p10)."""
    _before, after = _round_trip(FIXTURES / "excel_round_trip_order.json", tmp_path, template_db)
    values = after["parameter_value"]
    steps = tuple((f"t{i}", ("float", 1.0)) for i in range(1, 13))
    assert values[("timeline", ("tl",), "timestep_duration", "Base")] == ("Map", steps)
    assert values[("solve", ("s1",), "market_stages", "alt2")] == ("Array", (("str", "stage_rt"), ("str", "stage_da")))
    assert values[("solve", ("s1",), "contains_solves", "Base")] == ("Array", (("str", "s_b"), ("str", "s_a")))
    assert values[("solve", ("s1",), "solver_arguments", "alt2")] == ("Map", (("presolve", ("str", "on")),))
    assert values[("solve", ("s1",), "realized_periods", "Base")] == ("Array", (("str", "p5"), ("str", "p10")))
    assert values[("solve", ("s1",), "period_timeset", "alt2")] == ("Map", (("p10", ("str", "ts")),
                                                                             ("p5", ("str", "ts"))))
    assert values[("solve", ("s1",), "years_represented", "alt2")] == ("Map", (("p5", ("float", 2.0)),
                                                                                ("p10", ("float", 2.0))))
    # The ladder keeps its periods' order (p10 before p5); its tiers are 1, 2, ... (numeric order).
    def tiers(prices: list[float]) -> tuple:
        return ("Map", tuple((str(n), ("Map", (("price", ("float", p)), ("quantity", ("float", 10.0)))))
                             for n, p in enumerate(prices, start=1)))
    assert values[("commodity", ("fuel",), "price_ladder_annual", "Base")] == (
        "Map", (("p10", tiers([3.0, 4.0])), ("p5", tiers([1.0, 2.0, 5.0]))))
    # Null: an entry of a map, a whole map-valued parameter, a whole scalar parameter; empty: a Map and an Array.
    assert values[("node", ("n1",), "inflow", "Base")] == ("Map", (("p5", ("float", 1.0)), ("p10", ("NoneType", None))))
    assert values[("node", ("n1",), "inflow", "clear")] == ("NoneType", None)
    assert values[("node", ("n1",), "penalty_up", "clear")] == ("NoneType", None)
    assert values[("solve", ("stage_da",), "fixes", "clear")] == ("Map", ())
    assert values[("solve", ("s_a",), "contains_solves", "clear")] == ("Array", ())
    # The timeline's activity, the timeline without values, and the descriptions.
    assert after["entity_alternative"][("timeline", ("tl",), "alt2")] is False
    assert after["entity_alternative"][("timeline", ("tl_empty",), "Base")] is True
    assert after["entity"][("timeline", ("tl",))] == "Twelve unpadded steps"
    assert after["entity"][("node", ("n1",))] == "A node with a description"
    assert after["entity"][("group__node", ("g1", "n1"))] == "Membership with a description"
    assert after["scenario"] == {"sc": "All three alternatives", "sc_empty": None}
    assert after["scenario_alternative"] == {("sc", "Base"): 1, ("sc", "alt2"): 2, ("sc", "clear"): 3}


def test_a_cumulative_ladder_per_period_comes_back(tmp_path: Path, template_db: Path) -> None:
    """period → tier → {price, quantity}; the last tier has no quantity in p2."""
    ladder = Map(["p1", "p2"], [
        Map(["a", "b"], [Map(["price", "quantity"], [10.0, 5.0]), Map(["price", "quantity"], [20.0, float("inf")])],
            index_name="tier"),
        Map(["a", "b"], [Map(["price", "quantity"], [11.0, 8.0]), Map(["price"], [21.0])], index_name="tier"),
    ], index_name="period")
    src, dst, xlsx = tmp_path / "src.sqlite", tmp_path / "dst.sqlite", tmp_path / "ladder.xlsx"
    for path in (src, dst):
        shutil.copyfile(template_db, path)
    with open_database_mapping(f"sqlite:///{src.as_posix()}") as db:
        value, kind = to_database(ladder)
        db.add_alternative(name="ladder")
        db.add_entity(entity_class_name="commodity", name="coal")
        db.add_parameter_value(entity_class_name="commodity", entity_byname=("coal",), alternative_name="ladder",
                               parameter_definition_name="price_ladder_cumulative", value=value, type=kind)
        db.commit_session("a ladder per period")
    export_to_excel(f"sqlite:///{src.as_posix()}", str(xlsx), include_advanced=True, verbose=False)
    sheets = read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    write_sheet_data_to_db(sheets, f"sqlite:///{dst.as_posix()}", purge_first=True, keep_entities=True)
    key = ("commodity", ("coal",), "price_ladder_cumulative", "ladder")
    tiers = [[(10.0, 5.0), (20.0, float("inf"))], [(11.0, 8.0), (21.0, None)]]
    assert _dump(dst)["parameter_value"][key] == ("Map", tuple(
        (period, ("Map", tuple((tier, ("Map", (("price", ("float", price)), ("quantity", (
            "float" if quantity is not None else "NoneType", quantity)))))
            for tier, (price, quantity) in zip("ab", rows)))) for period, rows in zip(("p1", "p2"), tiers)))


def test_an_import_without_purging_sets_the_description_of_a_scenario_it_has(tmp_path: Path,
                                                                            template_db: Path) -> None:
    # The target already has the fixture's scenario sc, without a description; the workbook's description is set.
    src = tmp_path / "src.sqlite"
    json_to_db(FIXTURES / "excel_round_trip_order.json", src)
    xlsx = tmp_path / "round_trip.xlsx"
    export_to_excel(f"sqlite:///{src.as_posix()}", str(xlsx), include_advanced=True, verbose=False)
    dst = tmp_path / "dst.sqlite"
    shutil.copyfile(template_db, dst)
    with open_database_mapping(f"sqlite:///{dst.as_posix()}") as db:
        db.add_scenario(name="sc")
        db.commit_session("scenario without description")
    sheets = read_self_describing_excel(str(xlsx), skip_sheets={"navigate", "version"})
    write_sheet_data_to_db(sheets, f"sqlite:///{dst.as_posix()}", purge_first=False)
    assert _dump(dst)["scenario"]["sc"] == "All three alternatives"


def test_merge_orders_keeps_each_sequence_order() -> None:
    from flextool.export_to_tabular.excel_writer._common import merge_orders
    # b goes before c (the next placed key of its sequence); x before a.
    assert merge_orders([["a", "c"], ["a", "b", "c"], ["x", "a"]]) == (["x", "a", "b", "c"], [])
    # The reversed sequence and the one with a repeat cannot share the rows.
    assert merge_orders([["p1", "p2"], ["p2", "p1"], ["s", "s"]]) == (["p1", "p2"], [1, 2])
    assert merge_orders([[], ["t1", "t2"], ["t1", "t2"]]) == (["t1", "t2"], [])


def test_a_dropdown_list_over_excels_limit_is_refused() -> None:
    from flextool.export_to_tabular.excel_writer._v2_metadata import MAX_LIST_CHARS, list_validation
    # ",a...a" with 254 letters is 255 characters: the limit; one letter more is refused.
    assert list_validation(["a" * 254], "s", "p").formula1 == '",' + "a" * 254 + '"'
    with pytest.raises(ValueError, match="Sheet 's'.*256 characters, more than the 255"):
        list_validation(["a" * 255], "s", "p")
    with pytest.raises(ValueError, match="comma or a double quote"):
        list_validation(["a,b"], "s", "p")
    assert MAX_LIST_CHARS == 255


def test_every_schema_value_list_fits_a_dropdown(schema_db_url: str) -> None:
    from flextool.export_to_tabular.excel_writer._v2_metadata import list_validation
    with open_database_mapping(schema_db_url) as db:
        lists: dict[str, list[str]] = {}
        for item in db.get_list_value_items():
            lists.setdefault(item["parameter_value_list_name"], []).append(
                str(from_database(item["value"], item["type"])))
    assert lists
    for name, choices in lists.items():
        list_validation(choices, "schema", name)  # raises when it does not fit


def test_a_sheet_over_excels_size_is_refused() -> None:
    from flextool.export_to_tabular.excel_writer._common import check_sheet_size
    check_sheet_size("node_t", 1_048_576, 16_384)
    with pytest.raises(ValueError, match="Sheet 'node_t' would have 1048577 rows"):
        check_sheet_size("node_t", 1_048_577, 3)
    with pytest.raises(ValueError, match="16385 columns"):
        check_sheet_size("node_t", 10, 16_385)
