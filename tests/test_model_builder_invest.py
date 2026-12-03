"""model_builder offers investment only when the spec asks for it.

An ``invest_method`` alone offers investment even without ``invest_cost`` (free
investment), so the builder must not write one for a spec without a cost.
"""

from flextool.model_builder.build_model import ModelBuilder
from flextool.update_flextool.db_handle import open_database_mapping

_BASE = {
    "profile_lengths": 4,
    "node_locations": {"island": {"number": 2, "distribution": {
        "name": "pert", "min": 50, "mode": 100, "max": 150}}},
    "grids": {"elec": {"node_group": "island"}},
    "fuels": {"natgas": {"price": 10}},
}


def _params(spec: dict) -> dict[tuple[str, str, str], object]:
    result = ModelBuilder(spec, seed=1).build()
    return {(pv[0], pv[1] if isinstance(pv[1], str) else "__".join(pv[1]), pv[2]): pv[3]
            for pv in result["parameter_values"]}


def _spec(storage: dict, connection: dict, tech: dict) -> dict:
    return {**_BASE,
            "storages": {"elec": {"battery": {"storage": storage, "connection": connection}}},
            "technologies": {"natgas": {"elec": {"ocgt": {
                "conversion_method": "constant_efficiency", "efficiency": 0.4, **tech}}}}}


def _methods(params: dict, cls: str, prefix: str) -> dict[str, object]:
    return {name: v for (c, name, p), v in params.items()
            if c == cls and p == "invest_method" and name.startswith(prefix)}


def test_no_invest_cost_writes_no_invest_method():
    params = _params(_spec({}, {"efficiency": 0.9}, {}))
    assert _methods(params, "storage", "battery_") == {}
    assert _methods(params, "connection", "battery_conn_") == {}
    assert _methods(params, "unit", "ocgt_") == {}


def test_invest_cost_writes_invest_no_limit():
    params = _params(_spec({"invest_cost": 300}, {"invest_cost": 50}, {"invest_cost": 700}))
    for cls, prefix in (("storage", "battery_"), ("connection", "battery_conn_"), ("unit", "ocgt_")):
        methods = _methods(params, cls, prefix)
        assert len(methods) == 2, (cls, methods)
        assert set(methods.values()) == {"invest_no_limit"}


def test_explicit_invest_method_is_kept_without_cost():
    params = _params(_spec({"invest_method": "invest_total"}, {}, {"invest_method": "invest_period"}))
    assert set(_methods(params, "storage", "battery_").values()) == {"invest_total"}
    assert _methods(params, "connection", "battery_conn_") == {}
    assert set(_methods(params, "unit", "ocgt_").values()) == {"invest_period"}


def test_a_storage_is_written_in_the_storage_class(tmp_path):
    """A battery with invest_cost 300 and a storage-to-connection ratio 4 at the two island locations: per location
    a balance node and a node_is_the_storage storage of the same name, its parameters on the storage
    (invest_cost as invest_cost_energy, no size in the spec: the engine's unit size 1000) and the tie
    coefficient +1 on the storage.  Imported into a database at the current version, the storage reads as a
    storage node with those values (as the node the builder wrote before data version 85)."""
    from spinedb_api import import_data

    from flextool._resources import package_data_path
    from flextool.engine.input._spinedb_reader import SpineDbReader
    from flextool.update_flextool.initialize_database import initialize_database

    spec = _spec({"invest_cost": 300}, {"invest_cost": 50, "efficiency": 0.9}, {})
    spec["storages"]["elec"]["battery"]["fix_storage_to_connection_ratio"] = 4
    builder = ModelBuilder(spec, seed=1)
    result = builder.build()
    params = {(pv[0], pv[1] if isinstance(pv[1], str) else "__".join(pv[1]), pv[2]): pv[3]
              for pv in result["parameter_values"]}
    storages = sorted(name for cls, name, _ in result["entities"] if cls == "storage")
    assert len(storages) == 2 and all(name.startswith("battery_") and name.endswith("_elec") for name in storages)
    entities = {(cls, name if isinstance(name, str) else tuple(name)) for cls, name, _ in result["entities"]}
    for name in storages:
        assert ("node", name) in entities
        assert ("storage__node", (name, name)) in entities
        assert ("node", name, "node_type") not in params
        assert params[("storage", name, "storage_method")] == "node_is_the_storage"
        assert params[("storage", name, "unit_size_energy")] == 1000.0
        assert params[("storage", name, "invest_method")] == "invest_no_limit"
        assert params[("storage", name, "invest_cost_energy")] == 300
        assert params[("storage", name, "storage_binding_method")] == "bind_within_solve"
        assert params[("storage", name, "lifetime_technical")] == 20
        assert params[("storage", name, "discount_rate")] == 0.05
        assert not [key for key in params if key[0] == "node" and key[1] == name]

    db_path = tmp_path / "built.sqlite"
    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(db_path))
    url = f"sqlite:///{db_path}"
    with open_database_mapping(url) as db:
        _, errors = import_data(db, **result)
        assert errors == []
        db.commit_session("built model")
    reader = SpineDbReader(url, scenario=builder.scenario)

    def by_node(parameter: str) -> dict[str, object]:
        frame = reader.parameter("node", parameter)
        return {str(n): v for n, v in frame.select("name", "value").iter_rows() if str(n) in storages}

    assert by_node("node_type") == dict.fromkeys(storages, "storage")
    assert by_node("invest_cost") == dict.fromkeys(storages, 300.0)
    assert by_node("virtual_unitsize") == dict.fromkeys(storages, 1000.0)
    coeff = reader.parameter("node", "constraint_invested_capacity_coeff")
    assert {str(n) for n in coeff["name"]} == set(storages)
