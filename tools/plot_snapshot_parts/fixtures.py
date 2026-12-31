"""The fixtures of ``tools/plot_snapshot.py``: single scenarios, relabelled scenarios and scenario comparisons.

A name of ``lp_snapshot``'s set is that fixture; ``howto_*`` names are scenarios of the canonical how-to databases and
any other name is a scenario of ``tests/fixtures/tests.json``.  The relabelled fixtures are tests.json scenarios whose
time steps, periods and some entities get names whose text order is not their order (:func:`relabel`).
"""
from __future__ import annotations

import base64
import json
import re

from lp_snapshot_fixtures import PATCHES, Fixture, _fixture_by_name
from lp_snapshot_fixtures._common import CANONICAL_PREFIX, REPO, _chain, _overlay, _pmap

_TESTS = "tests/fixtures/tests.json"
_HOWTO = CANONICAL_PREFIX + "howto_"

# ---------------------------------------------------------------------------
# Relabelling
# ---------------------------------------------------------------------------

#: Timeline order p2, p10, p20, p100; text order p10, p100, p2, p20.
PERIODS = {"p2020": "p2", "p2025": "p10", "p2030": "p20", "p2035": "p100"}
#: (class, old name) -> new name.  By the ordering rule u2, u10, U3 come out as u2, U3, u10 (numbers as numbers, no
#: difference between u and U); by text as U3, u10, u2.
ENTITIES = {("unit", "wind_plant"): "u2", ("unit", "coal_chp"): "U3", ("unit", "coal_plant"): "u10",
            ("node", "north"): "n2", ("node", "east"): "n10"}
_STEP = re.compile(r"t0*(\d+)")


def _relabel_text(text: str) -> str:
    step = _STEP.fullmatch(text)
    return f"t{step.group(1)}" if step else PERIODS.get(text, text)


def _relabel_value(value):
    if isinstance(value, str):
        return _relabel_text(value)
    if isinstance(value, list):
        return [_relabel_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _relabel_value(v) for k, v in value.items()}
    return value


def relabel(data: dict) -> dict:
    """The tests/fixtures JSON *data* with steps ``t0001`` as ``t1``, the periods as :data:`PERIODS` and the entities
    of :data:`ENTITIES` renamed, in every scenario.  Row orders are untouched, so the model is the same."""
    names = {row[0]: row[1] for row in data["entity_classes"]}      # class -> its dimensions ([] for 0-dimensional)

    def entity(cls: str, name):
        dims = names[cls]
        if not dims:
            old = name[0] if isinstance(name, list) else name
            new = ENTITIES.get((cls, old), old)
            return [new] if isinstance(name, list) else new
        return [ENTITIES.get((dim, part), part) for dim, part in zip(_flat_dims(names, cls), name, strict=True)]

    out = dict(data)
    out["entities"] = [[r[0], entity(r[0], r[1]), *r[2:]] for r in data["entities"]]
    out["entity_alternatives"] = [[r[0], entity(r[0], r[1]), *r[2:]] for r in data["entity_alternatives"]]
    values = []
    for cls, name, param, packed, *rest in data["parameter_values"]:
        payload, kind = packed
        if payload is not None:
            value = _relabel_value(json.loads(base64.b64decode(payload)))
            payload = base64.b64encode(json.dumps(value).encode()).decode()
        values.append([cls, entity(cls, name), param, [payload, kind], *rest])
    out["parameter_values"] = values
    return out


def _flat_dims(classes: dict, cls: str) -> list[str]:
    """The 0-dimensional classes of *cls*, dimension by dimension (a dimension may itself have dimensions)."""
    return [part for dim in classes[cls] for part in (_flat_dims(classes, dim) if classes[dim] else [dim])]


#: The patch name under which ``lp_snapshot._build_fixture_db`` finds :func:`relabel`; not an LP corpus fixture.
RELABEL_PATCH = "plot_relabel"
PATCHES[RELABEL_PATCH] = relabel


def look_ahead_periods(data: dict) -> dict:
    """The scenario ``look_ahead_periods``: ``test_a_lot`` with only the first two of its four periods realized, in one solve.  Such a
    run reads its parameters for all steps of the solve, and its variables for the realized ones."""
    first_two = {"type": "array", "value_type": "str", "index_name": "period", "data": ["p2020", "p2025"]}
    return _overlay(data, name="look_ahead_periods", base="test_a_lot", values=[["solve", "y2020_2035_5week", "realized_periods", first_two]])


LOOK_AHEAD_PATCH = "plot_look_ahead_periods"
PATCHES[LOOK_AHEAD_PATCH] = look_ahead_periods


def free_in_later_solves(data: dict) -> dict:
    """The scenario ``free_in_later_solves``: the four solves of ``multi_year``, one per period, with a coal plant whose operation and start-ups cost
    nothing in the last two.  A solve has no row in the table of prices that are all 0 there."""
    early = _pmap({"p2020": 5.0, "p2025": 5.0, "p2030": 0.0, "p2035": 0.0})
    return _overlay(data, name="free_in_later_solves", base=[*_chain(data, "multi_year"), "coal_min_load"], values=[
        ["unit__outputNode", ["coal_plant", "west"], "other_operational_cost", early], ["unit", "coal_plant", "startup_cost", early]])


FREE_PATCH = "plot_free_in_later_solves"
PATCHES[FREE_PATCH] = free_in_later_solves

# ---------------------------------------------------------------------------
# The fixture set
# ---------------------------------------------------------------------------

_OWN = {f.name: f for f in (
    Fixture("howto_aggregate_output", _HOWTO + "aggregate_output.json", "simple_scenario"),
    Fixture("howto_connections", _HOWTO + "connections.json", "network"),
    Fixture("howto_demand", _HOWTO + "demand.json", "scale_to_peak_and_annual"),
    Fixture("howto_demand_response", _HOWTO + "demand_response.json", "dr_shift"),
    Fixture("howto_hydro_reservoir", _HOWTO + "hydro_reservoir.json", "river_system"),
    Fixture("howto_n_1_security", _HOWTO + "n_1_security.json", "chain_whole"),
    Fixture("howto_stochastics", _HOWTO + "stochastics.json", "1_week_rolling_wind"),
    Fixture("relabelled", _TESTS, "test_a_lot", RELABEL_PATCH),
    Fixture("relabelled_two_days", _TESTS, "network_coal_wind", RELABEL_PATCH),
    Fixture("relabelled_multi_year", _TESTS, "multi_year", RELABEL_PATCH),
    Fixture("look_ahead_periods", _TESTS, "look_ahead_periods", LOOK_AHEAD_PATCH),
    Fixture("free_in_later_solves", _TESTS, "free_in_later_solves", FREE_PATCH),
)}

#: The default set, single scenarios.
SCENARIOS: tuple[str, ...] = (
    "test_a_lot", "coal", "network_coal_wind", "network_all_tech", "multi_year", "y2020_2029_2x5y",
    "5weeks_invest_fullYear_dispatch_coal_wind",
    # stochastic (the last three write few result tables with rows)
    "stochastic_1_week_rolling_wind", "stoch_realized_dispatch", "stoch_t0_commit", "stoch_invest_storage",
    "stochastic_2_day_dispatch", "stoch_two_period", "stoch_recourse",
    # nested and separate solves
    "nested_multi_invest", "nested_fix_quantity", "nested_rolling_storage_uc", "rolling_separate_dispatch",
    # units of measure other than MWh, DC power flow (angles)
    "lh2_three_region", "dc_opf_test",
    # every how-to database
    "howto_aggregate_output", "howto_connections", "howto_demand", "howto_demand_response", "howto_hydro_reservoir",
    "howto_hydro_with_pump", "howto_n_1_security", "howto_non_sync_curtailment", "howto_ramp_and_start_up", "howto_stochastics",
    # text order is not the order
    "relabelled", "relabelled_two_days", "relabelled_multi_year",
)

#: Scenario comparisons: name -> the single-scenario fixtures compared, in this order.
COMPARISONS: dict[str, tuple[str, ...]] = {
    "comparison": ("test_a_lot", "network_coal_wind", "coal"),
    "comparison_relabelled": ("relabelled_two_days", "relabelled", "relabelled_multi_year"),
    # The second realizes no period, and names a level of its capacity table ``entity`` where the first has ``unit``.
    "comparison_stochastic": ("coal", "stoch_two_period"),
}

#: Results plotted again from their parquet files, as a replot in the window does: name -> the fixture.  (The other
#: fixtures plot the tables of the run itself.)
REPLOTS: dict[str, str] = {"relabelled_replot": "relabelled"}


#: The results of a fixture plotted in a project whose ``plot_settings.yaml`` is :data:`SETTINGS`: name -> the fixture.
WITH_SETTINGS: dict[str, str] = {"relabelled_settings": "relabelled"}

#: What ``plot_settings.yaml`` lists beside the shipped categories, in an order that is neither the rule's, nor by text,
#: nor the order of the result tables or of the scenarios in the comparison.  Some entities and one compared scenario are left out: they come after the listed ones.  (A
#: comparison adds every name it finds to the end of the file before it plots, as it does in a project.)
SETTINGS: dict[str, dict[str, dict]] = {
    "relabelled_settings": {
        "unit": {"water_pump": "#1565c0", "u10": "#212121", "U3": "#e64a19"},
        "node": {"west": "#4fc3f7", "heat": "#e53935", "n10": "#43a047"}, "nodeGroup": {"west_north": "#7b1fa2"}},
    "comparison_relabelled": {
        "unit": {"water_pump": "#1565c0", "u10": "#212121", "U3": "#e64a19"},
        "node": {"west": "#4fc3f7", "heat": "#e53935", "n10": "#43a047"}, "nodeGroup": {"west_north": "#7b1fa2"},
        "scenarios": {"relabelled_multi_year": "#2ca02c", "relabelled_two_days": "#1f77b4"}},
}


def write_plot_settings(name: str, project) -> None:
    """The ``plot_settings.yaml`` of fixture *name* in the folder *project*; nothing for a fixture without one."""
    if name not in SETTINGS:
        return
    import yaml

    from flextool._yaml_file import load_yaml_file

    settings = load_yaml_file(REPO / "flextool" / "schemas" / "default_plot_settings.yaml")
    for section, labels in SETTINGS[name].items():
        if section == "scenarios":
            settings["scenarios"] = dict(labels)
        else:
            settings["entities"][section] = dict(labels)
    (project / "plot_settings.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def source(name: str) -> str:
    """The single-scenario fixture whose results the fixture *name* plots."""
    return REPLOTS.get(name) or WITH_SETTINGS.get(name, name)


def fixture(name: str) -> Fixture:
    """The single-scenario fixture *name* (see the module text)."""
    if name in _OWN:
        return _OWN[name]
    return _fixture_by_name().get(name) or Fixture(name, _TESTS, name)


def folder(name: str) -> str:
    """The result folder name of fixture *name* in a project: the fixture's own name, so two fixtures of one model
    scenario stay apart (as the result folders ``<scenario>_<source>`` do)."""
    return name


def needed_solves(names: list[str]) -> list[str]:
    """The single-scenario fixtures to solve for *names* (a comparison needs its members), each once."""
    return list(dict.fromkeys(m for n in names for m in COMPARISONS.get(n, (source(n),))))
