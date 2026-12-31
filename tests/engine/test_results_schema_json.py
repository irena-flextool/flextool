"""Round-trip test for the committed FlexTool results schema JSON.

The committed ``spinedb_results_schema.json`` is the single source of truth for
the results-DB scaffold (CLAUDE.md invariant 3: never read a checked-in
``.sqlite`` for data). This test loads the JSON, imports it into a fresh tmp
sqlite, reopens, and asserts the trimmed class set and parameter counts.
"""
from __future__ import annotations

import json

from spinedb_api import import_data

from flextool._resources import package_data_path
from flextool.update_flextool.db_handle import open_database_mapping

RESULTS_SCHEMA = package_data_path("schemas") / "spinedb_results_schema.json"

# Post-trim ground truth (measured from the legacy results template after the
# .1/.2/.3 reserve-class trim).
EXPECTED_ENTITY_CLASSES = 14  # 12 + storage (data version 85) + storage__reserve__upDown
EXPECTED_PARAMETER_DEFINITIONS = 92  # 52 base + 6 per-entity cost break-down + 3 connection online
#   (unit/connection/node × cost_annualized/cost_discounted)
#   + 2 capacity margin (capacity_margin, capacity_margin_contribution)
#   + 2 reserve requirement (group__reserve__upDown requirement_t, requirement)
#   + 2 start-up input (unit__node startup_energy_t, startup_energy_annualized)
#   + 3 ramp envelope: node ramp_t -> node ramp_envelope_t (renamed), + group ramp_envelope_t,
#     + model timestep_hours_t, + model transition_hours_t
#   + 3 retirements by cause (unit/connection/storage retirement)
#   + 6 with the storage class of data version 85 (the storage results that were the node's, plus the built-in
#     storage's flow_t, flow_capacity, slack_up_t, slack_down_t)
#   + 2 storage reserve (storage__reserve__upDown reservation_t, reservation_average)
#   + 1 node price_period (the price of a balance_within_period node per solve and period)
#   + 1 group__reserve__upDown price_t (the reserve price)
#   + 1 model CO2_annualized (the whole model's CO2 per period)
#   + 2 group cost_annualized / cost_discounted (the group-level penalties)
#   + 6 N-1 security (connection n_1_loading, n_1_worst_outage, model n_1_lost, each also with _t)

TRIMMED_CLASSES = {
    "unit__reserve__upDown__node.1",
    "unit__reserve__upDown__node.2",
    "unit__reserve__upDown__node.3",
}
CANONICAL_RESERVE_CLASSES = {
    "unit__reserve__upDown__node",
    "connection__reserve__upDown__node",
    "storage__reserve__upDown",
}


def test_results_schema_roundtrip(tmp_path):
    with open(RESULTS_SCHEMA, encoding="utf-8") as f:
        schema = json.load(f)

    # JSON shape mirrors the input schema export.
    assert "entity_classes" in schema
    assert "parameter_definitions" in schema
    assert "alternatives" in schema

    db_url = f"sqlite:///{tmp_path / 'results.sqlite'}"
    with open_database_mapping(db_url, create=True) as db:
        count, errors = import_data(db, **schema)
        assert errors == [], f"import_data reported errors: {errors}"
        assert count > 0
        db.commit_session("Imported results schema")

    with open_database_mapping(db_url) as db:
        class_names = {ec["name"] for ec in db.find_entity_classes()}
        param_defs = list(db.find_parameter_definitions())
    defined = {(d["entity_class_name"], d["name"]) for d in param_defs}
    assert {("node", "ramp_envelope_t"), ("group", "ramp_envelope_t"), ("model", "timestep_hours_t"),
            ("model", "transition_hours_t")} <= defined
    assert ("node", "ramp_t") not in defined
    assert {("unit", "retirement"), ("connection", "retirement"), ("storage", "retirement")} <= defined

    assert len(class_names) == EXPECTED_ENTITY_CLASSES
    assert len(param_defs) == EXPECTED_PARAMETER_DEFINITIONS

    # Duplicate reserve classes trimmed; canonical ones present.
    assert not (class_names & TRIMMED_CLASSES)
    assert CANONICAL_RESERVE_CLASSES <= class_names
