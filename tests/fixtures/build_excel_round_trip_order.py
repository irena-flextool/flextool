"""Build ``tests/fixtures/excel_round_trip_order.json`` — the values an Excel round trip used to lose or reorder
(``tests/test_excel_round_trip_values.py``).

Schema sections come from ``flextool/schemas/spinedb_schema.json`` (``schema_sections``); the data is added to a
database initialised from the schema and exported.  Not a model to solve: every value is there for its form.

- Orders that differ from text order: timeline ``tl`` steps ``t1`` … ``t12``; solve ``s1`` periods ``p5``,
  ``p10``; ``market_stages`` ``[stage_rt, stage_da]`` and ``contains_solves`` ``[s_b, s_a]``, each next to
  ``solver_arguments`` in the same alternative; in ``alt2`` two period maps of ``s1`` in opposite orders.
- A price ladder by period with periods ``p10``, ``p5`` (tiers 1, 2, … in each).
- Nulls: an entry of ``node.inflow`` (``Base``), the whole ``inflow`` and ``penalty_up`` of ``n1`` (``clear``).
- Empty: ``solve.fixes`` of ``stage_da`` and ``contains_solves`` of ``s_a`` (``clear``).
- Timeline ``tl`` inactive in ``alt2``; ``tl_empty`` without values, active in ``Base``.
- Descriptions of entities (``tl``, ``n1``, the link ``g1, n1``) and of the scenario ``sc``; a scenario
  ``sc_empty`` without alternatives or description.

Run:  ~/venv-spi/bin/python tests/fixtures/build_excel_round_trip_order.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from spinedb_api import Array, Map, to_database
from spinedb_api.export_functions import export_data

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.fixture_schema import SCHEMA_SECTIONS, pack_value, schema_sections
from flextool.update_flextool.initialize_database import initialize_database
from flextool.update_flextool.test_fixtures import write_built_fixture

FIXTURES = Path(__file__).resolve().parent


def _add_data(db) -> None:
    for alt, description in (("Base", "Base alternative"), ("alt2", "Market design and other orders"),
                             ("clear", "Nulls and empty values")):
        db.add_alternative(name=alt, description=description)

    def entity(cls: str, byname: tuple[str, ...], description: str | None = None) -> None:
        db.add_entity(entity_class_name=cls, entity_byname=byname, description=description)

    def put(cls: str, name: str, parameter: str, alt: str, value) -> None:
        raw, value_type = to_database(value)
        db.add_parameter_value(entity_class_name=cls, entity_byname=(name,), parameter_definition_name=parameter,
                               alternative_name=alt, value=raw, type=value_type)

    entity("timeline", ("tl",), "Twelve unpadded steps")
    entity("timeline", ("tl_empty",))
    put("timeline", "tl", "timestep_duration", "Base",
        Map([f"t{i}" for i in range(1, 13)], [1.0] * 12, index_name="timestep"))
    db.add_entity_alternative(entity_class_name="timeline", entity_byname=("tl",), alternative_name="alt2",
                              active=False)
    db.add_entity_alternative(entity_class_name="timeline", entity_byname=("tl_empty",), alternative_name="Base",
                              active=True)
    entity("timeset", ("ts",))
    put("timeset", "ts", "timeline", "Base", "tl")
    for solve in ("s1", "s_a", "s_b", "stage_rt", "stage_da"):
        entity("solve", (solve,))
    put("solve", "s1", "solver_arguments", "Base", Map(["presolve"], ["off"], index_name="argument"))
    put("solve", "s1", "contains_solves", "Base", Array(["s_b", "s_a"]))
    put("solve", "s1", "solver_arguments", "alt2", Map(["presolve"], ["on"], index_name="argument"))
    put("solve", "s1", "solve_mode", "alt2", "market_design")
    put("solve", "s1", "market_stages", "alt2", Array(["stage_rt", "stage_da"]))
    put("solve", "s1", "period_timeset", "Base", Map(["p5", "p10"], ["ts", "ts"], index_name="period"))
    put("solve", "s1", "realized_periods", "Base", Array(["p5", "p10"]))
    put("solve", "s1", "years_represented", "Base", Map(["p5", "p10"], [5.0, 5.0], index_name="period"))
    put("solve", "s1", "period_timeset", "alt2", Map(["p10", "p5"], ["ts", "ts"], index_name="period"))
    put("solve", "s1", "years_represented", "alt2", Map(["p5", "p10"], [2.0, 2.0], index_name="period"))
    put("solve", "stage_da", "fixes", "clear", Map([], [], index_type=str, index_name="decision_type"))
    put("solve", "s_a", "contains_solves", "clear", Array([]))
    entity("node", ("n1",), "A node with a description")
    put("node", "n1", "inflow", "Base", Map(["p5", "p10"], [1.0, None], index_name="period"))
    put("node", "n1", "inflow", "clear", None)
    put("node", "n1", "penalty_up", "clear", None)
    entity("commodity", ("fuel",))
    put("commodity", "fuel", "price_method", "Base", "price_ladder_annual")

    def tiers(prices: list[float]) -> Map:
        return Map([str(n) for n in range(1, len(prices) + 1)],
                   [Map(["price", "quantity"], [price, 10.0]) for price in prices], index_name="tier")

    put("commodity", "fuel", "price_ladder_annual", "Base",
        Map(["p10", "p5"], [tiers([3.0, 4.0]), tiers([1.0, 2.0, 5.0])], index_name="period"))
    entity("group", ("g1",))
    entity("group__node", ("g1", "n1"), "Membership with a description")
    db.add_scenario(name="sc", description="All three alternatives")
    db.add_scenario(name="sc_empty")
    for rank, alt in enumerate(("Base", "alt2", "clear"), start=1):
        db.add_scenario_alternative(scenario_name="sc", alternative_name=alt, rank=rank)


def build() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.sqlite"
        initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path))
        with open_database_mapping(f"sqlite:///{path.as_posix()}") as db:
            _add_data(db)
            db.commit_session("excel round trip fixture")
            data = export_data(db, parse_value=pack_value)
    spec = schema_sections("packed")
    spec.update({key: value for key, value in data.items() if key not in SCHEMA_SECTIONS})
    return spec


def main() -> None:
    spec = build()
    out = FIXTURES / "excel_round_trip_order.json"
    write_built_fixture(spec, out)
    print(f"Wrote {out} ({len(spec['parameter_values'])} parameter values)")


if __name__ == "__main__":
    main()
