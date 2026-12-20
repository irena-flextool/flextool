"""Tests for the DC power flow input-derivation pipeline.

Post-Step-2.5-F Phase B the legacy
``flextool.flextoolrunner.input_writer._write_dc_power_flow_data`` no
longer exists — the BFS reference-node selection + susceptance
computation lives in
:mod:`flextool.input_derivation._dc_power_flow` and emits its four
frames to a :class:`FlexDataProvider` (no disk writes).

These tests exercise the derivation through the Provider directly:

- Group-level transfer_method override logic
- DC power flow connection/node identification
- Susceptance computation (base_MVA / reactance)
- Reference bus auto-detection (BFS + largest existing capacity)
- ``input/{node,connection}_dc_power_flow``,
  ``input/node_reference_angle``,
  ``input/p_connection_susceptance`` Provider frames
- Process method override (the ct_method overrides passed to ``derive_process_method``)
- Integration test: full FlexTool run on PGLib case14 IEEE (DC-OPF)
"""

import logging
import subprocess
import sys
from pathlib import Path

import pytest
from spinedb_api import import_data

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.input_derivation._specs import METHODS_MAPPING
from flextool.input_derivation._dc_power_flow import derive_dc_power_flow
from flextool.input_derivation._process_method import derive_process_method
from flextool.spinedb_backend import SpineDBBackend
from flextool.update_flextool.db_handle import open_database_mapping


logger = logging.getLogger("test_dc_power_flow")


# ---------------------------------------------------------------------------
# Backend / Provider helpers
# ---------------------------------------------------------------------------


def _run_dc_pf(db) -> tuple[FlexDataProvider, dict[str, str]]:
    """Run :func:`derive_dc_power_flow` against an opened
    :class:`DatabaseMapping`.

    Returns ``(provider, ct_method_overrides)`` where *provider* holds
    the four DC PF frames under their canonical ``input/<name>`` keys.
    """
    backend = SpineDBBackend.__new__(SpineDBBackend)
    backend._db = db  # type: ignore[attr-defined]
    import spinedb_api as _api
    backend._api = _api  # type: ignore[attr-defined]
    provider = FlexDataProvider()
    overrides = derive_dc_power_flow(backend, provider, logger)
    return provider, overrides


def _column(provider: FlexDataProvider, key: str, column: str) -> list[str]:
    """Return one column of a Provider frame as a list of strings."""
    df = provider.get(key)
    if df is None:
        return []
    return df.get_column(column).to_list()


def _susceptance_map(provider: FlexDataProvider) -> dict[str, float]:
    """Materialise ``input/p_connection_susceptance`` as ``{process: float}``."""
    df = provider.get("input/p_connection_susceptance")
    if df is None or df.height == 0:
        return {}
    procs = df.get_column("process").to_list()
    vals = df.get_column("p_connection_susceptance").to_list()
    return {p: float(v) for p, v in zip(procs, vals)}


# ---------------------------------------------------------------------------
# Helper: create a minimal Spine DB with FlexTool-like schema
# ---------------------------------------------------------------------------

def _create_test_db(db_path: str) -> str:
    """Create a Spine DB with FlexTool entity classes + parameter defs.

    Returns the sqlite:/// URL.
    """
    url = f"sqlite:///{db_path}"
    with open_database_mapping(url, create=True) as db:
        entity_classes = [
            ("node", ()),
            ("unit", ()),
            ("connection", ()),
            ("group", ()),
            ("group__node", ("group", "node")),
            ("group__connection", ("group", "connection")),
            ("unit__inputNode", ("unit", "node")),
            ("unit__outputNode", ("unit", "node")),
            ("connection__node__node", ("connection", "node", "node")),
        ]
        parameter_definitions = [
            ("connection", "transfer_method"),
            ("connection", "startup_method"),
            ("connection", "reactance"),
            ("connection", "existing"),
            ("connection", "is_DC"),
            ("unit", "conversion_method"),
            ("unit", "startup_method"),
            ("group", "transfer_method"),
            ("group", "base_MVA"),
            ("group", "reference_node"),
            ("group", "candidate_precapacity_to_avoid_big_m"),
            ("node", "existing"),
            ("node", "virtual_unitsize"),
        ]
        count, errors = import_data(
            db,
            entity_classes=entity_classes,
            parameter_definitions=parameter_definitions,
        )
        assert not errors, f"DB init errors: {errors}"
        db.commit_session("init schema")
    return url


def _add_data(url: str, **kwargs) -> None:
    """Open the DB and import additional data (entities, parameter_values, etc.)."""
    with open_database_mapping(url) as db:
        count, errors = import_data(db, **kwargs)
        assert not errors, f"import_data errors: {errors}"
        db.commit_session("add test data")


# ---------------------------------------------------------------------------
# Process-method helper (Phase C) — runs ``derive_process_method``
# against an opened DatabaseMapping and returns the Provider's
# ``input/process_method`` frame as ``{process: method}``.
# ---------------------------------------------------------------------------


def _run_process_method(
    db, ct_method_overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Run :func:`derive_process_method` and return ``{process: method}``."""
    backend = SpineDBBackend.__new__(SpineDBBackend)
    backend._db = db  # type: ignore[attr-defined]
    import spinedb_api as _api
    backend._api = _api  # type: ignore[attr-defined]
    provider = FlexDataProvider()
    derive_process_method(
        backend, provider, logger,
        ct_method_overrides=ct_method_overrides or {},
    )
    df = provider.get("input/process_method")
    if df is None or df.height == 0:
        return {}
    return dict(zip(
        df.get_column("process").to_list(),
        df.get_column("method").to_list(),
    ))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def triangle_db(tmp_path: Path) -> str:
    """3-bus triangle DB for DC power flow tests.

    Topology::

        bus_A ---conn_AB--- bus_B
          \\                  /
         conn_AC          conn_BC
            \\              /
              --- bus_C ---

    All connections have reactance=0.1, existing=100.
    Group ``ac_network`` has transfer_method=dc_power_flow_with_angles, base_MVA=100.
    """
    db_path = str(tmp_path / "triangle.sqlite")
    url = _create_test_db(db_path)

    entities = [
        ("node", "bus_A"),
        ("node", "bus_B"),
        ("node", "bus_C"),
        ("connection", "conn_AB"),
        ("connection", "conn_BC"),
        ("connection", "conn_AC"),
        ("group", "ac_network"),
        ("group__node", ("ac_network", "bus_A")),
        ("group__node", ("ac_network", "bus_B")),
        ("group__node", ("ac_network", "bus_C")),
        ("connection__node__node", ("conn_AB", "bus_A", "bus_B")),
        ("connection__node__node", ("conn_BC", "bus_B", "bus_C")),
        ("connection__node__node", ("conn_AC", "bus_A", "bus_C")),
    ]

    parameter_values = [
        ("connection", "conn_AB", "transfer_method", "regular"),
        ("connection", "conn_BC", "transfer_method", "regular"),
        ("connection", "conn_AC", "transfer_method", "regular"),
        ("connection", "conn_AB", "reactance", 0.1),
        ("connection", "conn_BC", "reactance", 0.1),
        ("connection", "conn_AC", "reactance", 0.1),
        ("connection", "conn_AB", "existing", 100.0),
        ("connection", "conn_BC", "existing", 100.0),
        ("connection", "conn_AC", "existing", 100.0),
        ("group", "ac_network", "transfer_method", "dc_power_flow_with_angles"),
        ("group", "ac_network", "base_MVA", 100.0),
        ("node", "bus_A", "existing", 200.0),
        ("node", "bus_B", "existing", 0.0),
        ("node", "bus_C", "existing", 50.0),
    ]

    _add_data(url, entities=entities, parameter_values=parameter_values)
    return url


# ===================================================================
# Test 1: DC PF data pipeline — 3-bus triangle
# ===================================================================

class TestDCPowerFlowDataPipeline:
    """Tests for derive_dc_power_flow using the triangle fixture."""

    def test_dc_pf_nodes_frame(self, triangle_db: str) -> None:
        """All 3 nodes in the DC PF group appear on the Provider's
        input/node_dc_power_flow frame.
        """
        with open_database_mapping(triangle_db) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        nodes = _column(provider, "input/node_dc_power_flow", "node")
        assert sorted(nodes) == ["bus_A", "bus_B", "bus_C"]

    def test_dc_pf_connections_frame(self, triangle_db: str) -> None:
        """All 3 connections appear on the Provider's
        input/connection_dc_power_flow frame.
        """
        with open_database_mapping(triangle_db) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        conns = _column(provider, "input/connection_dc_power_flow", "process")
        assert sorted(conns) == ["conn_AB", "conn_AC", "conn_BC"]

    def test_susceptance_computation(self, triangle_db: str) -> None:
        """Susceptance = base_MVA / reactance = 100 / 0.1 = 1000 for each line."""
        with open_database_mapping(triangle_db) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        assert _susceptance_map(provider) == pytest.approx(
            {"conn_AB": 1000.0, "conn_AC": 1000.0, "conn_BC": 1000.0}
        )

    def test_reference_node_auto_detection(self, triangle_db: str) -> None:
        """Auto-selected reference node is bus_A (largest existing=200)."""
        with open_database_mapping(triangle_db) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        ref_nodes = _column(provider, "input/node_reference_angle", "node")
        assert ref_nodes == ["bus_A"]

    def test_reference_node_reads_existing_capacity(self, triangle_db: str) -> None:
        """With virtual_unitsize, existing is the number of units: bus_C's 50 × 10 = 500 is larger than bus_A's 200,
        so bus_C is the reference node."""
        _add_data(triangle_db, parameter_values=[("node", "bus_C", "virtual_unitsize", 10.0)])
        with open_database_mapping(triangle_db) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        assert _column(provider, "input/node_reference_angle", "node") == ["bus_C"]

    def test_ct_method_overrides_returned(self, triangle_db: str) -> None:
        """DC PF connections get ct_method override to no_losses_no_variable_cost."""
        with open_database_mapping(triangle_db) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            _, overrides = _run_dc_pf(db)

        assert overrides == {
            "conn_AB": "no_losses_no_variable_cost",
            "conn_BC": "no_losses_no_variable_cost",
            "conn_AC": "no_losses_no_variable_cost",
        }


# ===================================================================
# Test 2: Reference bus — explicit vs auto-detection
# ===================================================================

class TestReferenceNodeSelection:

    def test_explicit_reference_node(self, tmp_path: Path) -> None:
        """When reference_node is set on the group, it should be used."""
        db_path = str(tmp_path / "ref_explicit.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "c12"),
                ("group", "g1"),
                ("group__node", ("g1", "n1")),
                ("group__node", ("g1", "n2")),
                ("connection__node__node", ("c12", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "c12", "reactance", 0.2),
                ("connection", "c12", "existing", 50.0),
                ("group", "g1", "transfer_method", "dc_power_flow_with_angles"),
                ("group", "g1", "base_MVA", 100.0),
                ("group", "g1", "reference_node", "n2"),
                # n1 has larger capacity, but explicit ref overrides
                ("node", "n1", "existing", 999.0),
                ("node", "n2", "existing", 1.0),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        assert _column(provider, "input/node_reference_angle", "node") == ["n2"]

    def test_auto_select_largest_capacity(self, tmp_path: Path) -> None:
        """Without reference_node, the node with largest existing capacity is chosen."""
        db_path = str(tmp_path / "ref_auto.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "alpha"), ("node", "beta"), ("node", "gamma"),
                ("connection", "c_ab"), ("connection", "c_bg"),
                ("group", "net"),
                ("group__node", ("net", "alpha")),
                ("group__node", ("net", "beta")),
                ("group__node", ("net", "gamma")),
                ("connection__node__node", ("c_ab", "alpha", "beta")),
                ("connection__node__node", ("c_bg", "beta", "gamma")),
            ],
            parameter_values=[
                ("connection", "c_ab", "reactance", 0.5),
                ("connection", "c_bg", "reactance", 0.5),
                ("connection", "c_ab", "existing", 10.0),
                ("connection", "c_bg", "existing", 10.0),
                ("group", "net", "transfer_method", "dc_power_flow_with_angles"),
                ("group", "net", "base_MVA", 100.0),
                ("node", "alpha", "existing", 10.0),
                ("node", "beta", "existing", 500.0),  # largest
                ("node", "gamma", "existing", 100.0),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        assert _column(provider, "input/node_reference_angle", "node") == ["beta"]


# ===================================================================
# Test 3: Susceptance with non-default base_MVA
# ===================================================================

class TestSusceptanceComputation:

    def test_custom_base_mva(self, tmp_path: Path) -> None:
        """Susceptance = base_MVA / reactance with non-default base_MVA."""
        db_path = str(tmp_path / "susc.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "line"),
                ("group", "g"),
                ("group__node", ("g", "n1")),
                ("group__node", ("g", "n2")),
                ("connection__node__node", ("line", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "line", "reactance", 0.05),
                ("connection", "line", "existing", 200.0),
                ("group", "g", "transfer_method", "dc_power_flow_with_angles"),
                ("group", "g", "base_MVA", 200.0),  # non-default
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)

        susc = _susceptance_map(provider)
        assert susc == pytest.approx({"line": 4000.0})  # 200/0.05

    @pytest.mark.parametrize(("base_g2", "error"), [(200.0, True), (100.0, False)], ids=["different", "same"])
    def test_line_in_groups_with_different_base_mva(self, tmp_path: Path, base_g2: float, error: bool) -> None:
        """Chain n1 - n2 - n3 (c12, c23, reactance 0.1): g1 {n1, n2} base_MVA 100, g2 {n1, n2, n3} base_MVA
        ``base_g2``.  c12 is in both groups: with different base_MVA its susceptance (base_MVA / reactance) is
        undefined, an input error naming c12 and both groups (c23 is only in g2).  Before, the last group's value
        was taken.  The same base_MVA gives c12 = 100 / 0.1 = 1000, c23 = 1000."""
        url = _create_test_db(str(tmp_path / "base.sqlite"))
        entities = [("node", "n1"), ("node", "n2"), ("node", "n3"), ("connection", "c12"), ("connection", "c23"),
                    ("connection__node__node", ("c12", "n1", "n2")), ("connection__node__node", ("c23", "n2", "n3")),
                    ("group", "g1"), ("group", "g2"), ("group__node", ("g1", "n1")), ("group__node", ("g1", "n2")),
                    ("group__node", ("g2", "n1")), ("group__node", ("g2", "n2")), ("group__node", ("g2", "n3"))]
        values = [("connection", c, p, v) for c in ("c12", "c23") for p, v in (("reactance", 0.1), ("existing", 100.0))]
        values += [("group", g, "transfer_method", "dc_power_flow_with_angles") for g in ("g1", "g2")]
        values += [("group", "g1", "base_MVA", 100.0), ("group", "g2", "base_MVA", base_g2)]
        _add_data(url, entities=entities, parameter_values=values)
        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            if not error:
                provider, _ = _run_dc_pf(db)
                assert _susceptance_map(provider) == pytest.approx({"c12": 1000.0, "c23": 1000.0})
                return
            with pytest.raises(FlexToolConfigError) as err:
                _run_dc_pf(db)
        msg = str(err.value)
        assert "different base_MVA" in msg and "'c12' (g1: 100, g2: 200)" in msg and "c23" not in msg, msg

    @pytest.mark.parametrize("reactance", [0.0, -0.1, None], ids=["zero", "negative", "missing"])
    def test_line_without_positive_reactance_is_an_error(self, tmp_path: Path, reactance) -> None:
        """``groups.md``: dc_power_flow_with_angles requires each member line to have a reactance.  A line without a
        positive one has no susceptance, so its power-flow row would hold its flow at 0: an input error naming it."""
        url = _create_test_db(str(tmp_path / "react.sqlite"))
        values = [
            ("connection", "line", "existing", 100.0),
            ("connection", "ok", "existing", 100.0),
            ("connection", "ok", "reactance", 0.1),
            ("group", "g", "transfer_method", "dc_power_flow_with_angles"),
        ]
        if reactance is not None:
            values.append(("connection", "line", "reactance", reactance))
        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"), ("node", "n3"),
                ("connection", "line"), ("connection", "ok"),
                ("group", "g"),
                ("group__node", ("g", "n1")),
                ("group__node", ("g", "n2")),
                ("group__node", ("g", "n3")),
                ("connection__node__node", ("line", "n1", "n2")),
                ("connection__node__node", ("ok", "n2", "n3")),
            ],
            parameter_values=values,
        )
        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            with pytest.raises(FlexToolConfigError) as err:
                _run_dc_pf(db)
        msg = str(err.value)
        assert "'line'" in msg and "'ok'" not in msg
        assert "reactance" in msg


# ===================================================================
# Test 4: is_DC connections are excluded from DC PF
# ===================================================================

class TestIsDCExclusion:

    def test_is_dc_connection_excluded(self, tmp_path: Path) -> None:
        """Connection with is_DC=yes is not included in DC PF sets."""
        db_path = str(tmp_path / "is_dc.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "ac_line"), ("connection", "dc_link"),
                ("group", "g"),
                ("group__node", ("g", "n1")),
                ("group__node", ("g", "n2")),
                ("connection__node__node", ("ac_line", "n1", "n2")),
                ("connection__node__node", ("dc_link", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "ac_line", "reactance", 0.1),
                ("connection", "ac_line", "existing", 100.0),
                ("connection", "dc_link", "reactance", 0.1),
                ("connection", "dc_link", "existing", 100.0),
                ("connection", "dc_link", "is_DC", "yes"),
                ("group", "g", "transfer_method", "dc_power_flow_with_angles"),
                ("group", "g", "base_MVA", 100.0),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, overrides = _run_dc_pf(db)

        # Only ac_line should be in DC PF
        conns = _column(provider, "input/connection_dc_power_flow", "process")
        assert conns == ["ac_line"]

        # dc_link should NOT have a ct_method override
        assert "dc_link" not in overrides
        assert overrides == {"ac_line": "no_losses_no_variable_cost"}


# ===================================================================
# Test 5: Group transfer_method override (non-DC methods)
# ===================================================================

class TestGroupTransferMethodOverride:

    def test_regular_override(self, tmp_path: Path) -> None:
        """Group with transfer_method=regular overrides connection methods."""
        db_path = str(tmp_path / "reg_override.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "c12"),
                ("group", "g"),
                ("group__node", ("g", "n1")),
                ("group__node", ("g", "n2")),
                ("connection__node__node", ("c12", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "c12", "transfer_method", "no_losses_no_variable_cost"),
                ("group", "g", "transfer_method", "regular"),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, overrides = _run_dc_pf(db)

        # Override should be 'regular' (from group), not DC PF
        assert overrides == {"c12": "regular"}

        # No DC PF nodes or connections (since method is 'regular', not DC PF)
        assert _column(provider, "input/node_dc_power_flow", "node") == []
        assert _column(provider, "input/connection_dc_power_flow", "process") == []

    @pytest.mark.parametrize("order", ["inside_first", "inside_last"])
    def test_override_matches_any_node_pair(self, tmp_path: Path, order: str) -> None:
        """A connection with two connection__node__node rows, one inside the group (n1, n2) and one leaving it
        (n2, x): the group's override applies whatever the row order (groups.md: a connection with both
        endpoints in the group).  Two pairs make it fork_yes, so regular + fork_yes is not_applicable."""
        url = _create_test_db(str(tmp_path / f"pairs_{order}.sqlite"))
        pairs = [("connection__node__node", ("c", "n1", "n2")), ("connection__node__node", ("c", "n2", "x"))]
        if order == "inside_last":
            pairs.reverse()
        _add_data(
            url,
            entities=[("node", "n1"), ("node", "n2"), ("node", "x"), ("connection", "c"), ("group", "g"),
                      ("group__node", ("g", "n1")), ("group__node", ("g", "n2")), *pairs],
            parameter_values=[
                ("connection", "c", "transfer_method", "variable_cost_only"),
                ("group", "g", "transfer_method", "regular"),
            ],
        )
        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            _provider, overrides = _run_dc_pf(db)
            assert overrides == {"c": "regular"}
            assert _run_process_method(db, overrides) == {"c": "not_applicable"}

    def test_use_connection_transfer_methods_no_override(self, tmp_path: Path) -> None:
        """Group with use_connection_transfer_methods does not override anything."""
        db_path = str(tmp_path / "no_override.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "c12"),
                ("group", "g"),
                ("group__node", ("g", "n1")),
                ("group__node", ("g", "n2")),
                ("connection__node__node", ("c12", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "c12", "transfer_method", "exclusive_mip"),
                ("group", "g", "transfer_method", "use_connection_transfer_methods"),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            _, overrides = _run_dc_pf(db)

        # No override applied
        assert overrides == {}


# ===================================================================
# Test 6: derive_process_method with DC PF overrides
# ===================================================================


class TestProcessMethodWithOverrides:
    """Tests for :func:`derive_process_method` (Phase C)."""

    def test_dc_pf_override_changes_method(self, tmp_path: Path) -> None:
        """DC PF override changes connection method to method_2way_1var_off.

        no_losses_no_variable_cost + no_startup + fork_no -> method_2way_1var_off
        """
        db_path = str(tmp_path / "pm.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "line1"),
                ("connection__node__node", ("line1", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "line1", "transfer_method", "regular"),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            method_map = _run_process_method(
                db, ct_method_overrides={"line1": "no_losses_no_variable_cost"},
            )

        assert method_map["line1"] == "method_2way_1var_off"

    def test_regular_connection_without_override(self, tmp_path: Path) -> None:
        """Connection with transfer_method=regular (no override) -> method_2way_2var_exclude."""
        db_path = str(tmp_path / "pm_regular.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "c12"),
                ("connection__node__node", ("c12", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "c12", "transfer_method", "regular"),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            method_map = _run_process_method(db)

        assert method_map["c12"] == "method_2way_2var_exclude"

    def test_unit_method_not_affected_by_ct_overrides(self, tmp_path: Path) -> None:
        """Unit methods are not affected by connection ct_method overrides."""
        db_path = str(tmp_path / "pm_unit.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"),
                ("unit", "gen"),
                ("unit__outputNode", ("gen", "n1")),
            ],
            parameter_values=[
                ("unit", "gen", "conversion_method", "constant_efficiency"),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            method_map = _run_process_method(db)

        assert method_map["gen"] == "method_1way_1var_off"

    def test_fork_yes_with_multiple_sinks(self, tmp_path: Path) -> None:
        """Connection with >1 sink gets fork_yes, changing method variant."""
        db_path = str(tmp_path / "pm_fork.sqlite")
        url = _create_test_db(db_path)

        # connection__node__node creates both a source and a sink per row
        # Two rows => 2 sources + 2 sinks => fork_yes
        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"), ("node", "n3"),
                ("connection", "c123"),
                ("connection__node__node", ("c123", "n1", "n2")),
                ("connection__node__node", ("c123", "n1", "n3")),
            ],
            parameter_values=[
                ("connection", "c123", "transfer_method", "no_losses_no_variable_cost"),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            method_map = _run_process_method(db)

        # no_losses_no_variable_cost + no_startup + fork_yes -> method_2way_nvar_off
        assert method_map["c123"] == "method_2way_nvar_off"


# ===================================================================
# Test 7: Connection outside group not affected
# ===================================================================

class TestConnectionOutsideGroup:

    def test_connection_partially_outside_group(self, tmp_path: Path) -> None:
        """Connection with only one endpoint in the group is NOT overridden."""
        db_path = str(tmp_path / "partial.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "in_group"), ("node", "outside"),
                ("connection", "cross_border"),
                ("group", "g"),
                ("group__node", ("g", "in_group")),
                # 'outside' is NOT in the group
                ("connection__node__node", ("cross_border", "in_group", "outside")),
            ],
            parameter_values=[
                ("connection", "cross_border", "reactance", 0.1),
                ("connection", "cross_border", "existing", 100.0),
                ("group", "g", "transfer_method", "dc_power_flow_with_angles"),
                ("group", "g", "base_MVA", 100.0),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, overrides = _run_dc_pf(db)

        assert overrides == {}
        conns = _column(provider, "input/connection_dc_power_flow", "process")
        assert conns == []


# ===================================================================
# Test 8: Empty DC PF (no groups with dc_power_flow_with_angles)
# ===================================================================

class TestNoDCPowerFlow:

    def test_no_dc_pf_groups(self, tmp_path: Path) -> None:
        """When no DC PF groups exist, Provider frames are empty."""
        db_path = str(tmp_path / "empty_dc.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "n1"), ("node", "n2"),
                ("connection", "c12"),
                ("connection__node__node", ("c12", "n1", "n2")),
            ],
            parameter_values=[
                ("connection", "c12", "transfer_method", "regular"),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, overrides = _run_dc_pf(db)

        assert overrides == {}
        assert _column(provider, "input/node_dc_power_flow", "node") == []
        assert _column(provider, "input/connection_dc_power_flow", "process") == []
        assert _column(provider, "input/node_reference_angle", "node") == []
        assert _susceptance_map(provider) == {}


# ===================================================================
# Test 9: METHODS_MAPPING sanity checks
# ===================================================================

class TestMethodsMapping:

    def test_no_losses_no_startup_fork_no(self) -> None:
        assert METHODS_MAPPING[("no_losses_no_variable_cost", "no_startup", "fork_no")] == "method_2way_1var_off"

    def test_regular_no_startup_fork_no(self) -> None:
        assert METHODS_MAPPING[("regular", "no_startup", "fork_no")] == "method_2way_2var_exclude"

    def test_constant_efficiency_no_startup_fork_no(self) -> None:
        assert METHODS_MAPPING[("constant_efficiency", "no_startup", "fork_no")] == "method_1way_1var_off"

    def test_all_dc_pf_relevant_mappings_exist(self) -> None:
        """All ct_methods that DC PF might use must have valid mappings."""
        for ct in ["no_losses_no_variable_cost", "regular", "exclusive_mip", "variable_cost_only"]:
            key = (ct, "no_startup", "fork_no")
            assert key in METHODS_MAPPING, f"Missing mapping for {key}"


# ===================================================================
# Test 10: Multiple DC PF groups
# ===================================================================

class TestMultipleDCPFGroups:

    def test_two_independent_groups(self, tmp_path: Path) -> None:
        """Two separate DC PF groups produce correct combined outputs."""
        db_path = str(tmp_path / "multi_grp.sqlite")
        url = _create_test_db(db_path)

        _add_data(
            url,
            entities=[
                ("node", "a1"), ("node", "a2"),
                ("node", "b1"), ("node", "b2"),
                ("connection", "line_a"), ("connection", "line_b"),
                ("group", "grp_a"), ("group", "grp_b"),
                ("group__node", ("grp_a", "a1")),
                ("group__node", ("grp_a", "a2")),
                ("group__node", ("grp_b", "b1")),
                ("group__node", ("grp_b", "b2")),
                ("connection__node__node", ("line_a", "a1", "a2")),
                ("connection__node__node", ("line_b", "b1", "b2")),
            ],
            parameter_values=[
                ("connection", "line_a", "reactance", 0.1),
                ("connection", "line_a", "existing", 100.0),
                ("connection", "line_b", "reactance", 0.2),
                ("connection", "line_b", "existing", 100.0),
                ("group", "grp_a", "transfer_method", "dc_power_flow_with_angles"),
                ("group", "grp_a", "base_MVA", 100.0),
                ("group", "grp_b", "transfer_method", "dc_power_flow_with_angles"),
                ("group", "grp_b", "base_MVA", 200.0),
                # Different existing capacities for each group's auto-ref detection
                ("node", "a1", "existing", 50.0),
                ("node", "a2", "existing", 100.0),
                ("node", "b1", "existing", 300.0),
                ("node", "b2", "existing", 10.0),
            ],
        )

        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, overrides = _run_dc_pf(db)

        # All 4 nodes present
        nodes = sorted(_column(provider, "input/node_dc_power_flow", "node"))
        assert nodes == ["a1", "a2", "b1", "b2"]

        # Both connections present
        conns = sorted(_column(provider, "input/connection_dc_power_flow", "process"))
        assert conns == ["line_a", "line_b"]

        # Susceptance: line_a = 100/0.1 = 1000, line_b = 200/0.2 = 1000
        assert _susceptance_map(provider) == pytest.approx(
            {"line_a": 1000.0, "line_b": 1000.0}
        )

        # Reference nodes: a2 (existing=100 > 50) and b1 (existing=300 > 10)
        ref_nodes = sorted(_column(provider, "input/node_reference_angle", "node"))
        assert ref_nodes == sorted(["a2", "b1"])

        # Both connections overridden
        assert overrides == {
            "line_a": "no_losses_no_variable_cost",
            "line_b": "no_losses_no_variable_cost",
        }


class TestReferencePerNetwork:
    """One reference angle per connected network over all DC power-flow lines (``groups.md`` ``reference_node``):
    groups that share a node are one network.  Chain n1 - n2 - n3 (lines c12, c23, reactance 0.1)."""

    @staticmethod
    def _chain(tmp_path: Path, groups: dict[str, tuple[str, ...]], refs: dict[str, str],
               existing: dict[str, float] | None = None, extra_nodes: tuple[str, ...] = (),
               extra_lines: dict[str, tuple[str, str]] | None = None) -> str:
        url = _create_test_db(str(tmp_path / "net.sqlite"))
        lines = {"c12": ("n1", "n2"), "c23": ("n2", "n3"), **(extra_lines or {})}
        entities = [("node", n) for n in ("n1", "n2", "n3", *extra_nodes)]
        values = []
        for c, (a, b) in lines.items():
            entities += [("connection", c), ("connection__node__node", (c, a, b))]
            values += [("connection", c, "reactance", 0.1), ("connection", c, "existing", 100.0)]
        for g, members in groups.items():
            entities += [("group", g)] + [("group__node", (g, n)) for n in members]
            values.append(("group", g, "transfer_method", "dc_power_flow_with_angles"))
        values += [("group", g, "reference_node", n) for g, n in refs.items()]
        values += [("node", n, "existing", v) for n, v in (existing or {}).items()]
        _add_data(url, entities=entities, parameter_values=values)
        return url

    @staticmethod
    def _refs(url: str) -> list[str]:
        with open_database_mapping(url) as db:
            db.fetch_all("entity")
            db.fetch_all("parameter_value")
            provider, _ = _run_dc_pf(db)
        return _column(provider, "input/node_reference_angle", "node")

    def test_groups_sharing_a_node_get_one_reference(self, tmp_path: Path) -> None:
        # g1 {n1, n2} and g2 {n2, n3} meet at n2: one network.  Largest existing capacity: n3 (300 > 200 > 0).
        url = self._chain(tmp_path, {"g1": ("n1", "n2"), "g2": ("n2", "n3")}, {},
                          existing={"n2": 200.0, "n3": 300.0})
        assert self._refs(url) == ["n3"]

    def test_explicit_reference_of_one_group_serves_the_network(self, tmp_path: Path) -> None:
        url = self._chain(tmp_path, {"g1": ("n1", "n2"), "g2": ("n2", "n3")}, {"g1": "n1"},
                          existing={"n3": 300.0})
        assert self._refs(url) == ["n1"]

    def test_same_explicit_reference_in_two_groups(self, tmp_path: Path) -> None:
        url = self._chain(tmp_path, {"g1": ("n1", "n2"), "g2": ("n1", "n2", "n3")}, {"g1": "n2", "g2": "n2"})
        assert self._refs(url) == ["n2"]

    def test_two_explicit_references_in_one_network_are_an_error(self, tmp_path: Path) -> None:
        url = self._chain(tmp_path, {"g1": ("n1", "n2"), "g2": ("n2", "n3")}, {"g1": "n1", "g2": "n3"})
        with pytest.raises(FlexToolConfigError) as err:
            self._refs(url)
        msg = str(err.value)
        assert "g1" in msg and "g2" in msg and "'n1'" in msg and "'n3'" in msg

    def test_part_not_connected_to_the_explicit_reference_gets_its_own(self, tmp_path: Path) -> None:
        # One group over two islands: n1 - n2 - n3 (reference n1) and m1 - m2 (no reference; m2 existing 50 > 10).
        url = self._chain(tmp_path, {"g": ("n1", "n2", "n3", "m1", "m2")}, {"g": "n1"},
                          existing={"m1": 10.0, "m2": 50.0}, extra_nodes=("m1", "m2"),
                          extra_lines={"cm": ("m1", "m2")})
        assert self._refs(url) == ["m2", "n1"]


# ===================================================================
# Test 11: PGLib case14 IEEE integration test (full FlexTool run)
# ===================================================================

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CASE14_PATH = _PROJECT_ROOT / "tests" / "data" / "pglib_opf_case14_ieee.m"


@pytest.mark.slow
class TestPGLibCase14Integration:
    """Integration test: run FlexTool on PGLib case14 IEEE and validate DC-OPF results.

    The test parses the MATPOWER file, creates a FlexTool Spine DB,
    runs the full model, and checks the objective value and reference
    bus angle against known DC-OPF results.

    For case14 with linear costs only (c2=0 for all generators):
    - Only 2 generators have Pmax > 0: bus 1 (340 MW, $7.92/MWh) and
      bus 2 (59 MW, $23.27/MWh)
    - Total demand = 259 MW, all supplied by the cheapest generator
    - Expected hourly cost = 259 * 7.920951 = $2,051.53/h
    - FlexTool annualizes: v_obj = hourly_cost * 8760
    """

    @pytest.fixture()
    def case14_run(self, tmp_path: Path) -> dict[str, object]:
        """Parse case14, create DB, run FlexTool, return results dict."""

        from flextool.process_inputs.read_matpower import (
            create_flextool_db_from_matpower,
            read_matpower,
        )

        # Parse MATPOWER file
        case = read_matpower(str(_CASE14_PATH))
        assert case.name == "pglib_opf_case14_ieee"
        assert len(case.buses) == 14
        assert len(case.generators) == 5
        assert len(case.branches) == 20

        # Create FlexTool DB
        db_path = str(tmp_path / "case14.sqlite")
        url = create_flextool_db_from_matpower(case, db_path)

        # Run FlexTool with --work-folder + --output-location both inside
        # ``tmp_path`` so the test is fully self-contained and never writes
        # under the repo root.
        work_dir = tmp_path / "work"
        work_dir.mkdir()
        output_loc = tmp_path / "out"
        output_loc.mkdir()

        scenario = "dc_opf_test"
        result = subprocess.run(
            [
                sys.executable, "run_flextool.py",
                url,
                "--scenario-name", scenario,
                "--work-folder", str(work_dir),
                "--output-location", str(output_loc),
                "--write-methods", "parquet",
            ],
            capture_output=True,
            text=True,
            cwd=str(_PROJECT_ROOT),
            timeout=120,
        )
        assert result.returncode == 0, (
            f"FlexTool failed (rc={result.returncode}).\n"
            f"--- stdout ---\n{result.stdout[-2000:]}\n"
            f"--- stderr ---\n{result.stderr[-2000:]}"
        )

        # The native cascade no longer keeps the per-solve
        # ``output_raw/v_obj__*.parquet`` / ``v_angle__*.parquet`` lean
        # files around after ``write_outputs`` runs (``output_raw/`` is
        # cleaned up unless ``--csv-dump`` is passed).  The canonical
        # outputs after ``write_outputs`` are:
        #
        #   * Objective value → the solve summary printed at the end of the
        #     run (``--- Solve summary ---``; summary_solve.csv's content).
        #   * Per-bus angles  → ``output_parquet/<scenario>/dc_angle_dt_e.parquet``
        #     produced by the ``dc_power_flow`` output func
        #     (out_ancillary.py:370) and aggregated by ``write_outputs``
        #     with a top-level ``scenario`` column axis.
        from flextool.lean_parquet import read_lean_parquet

        from tests._support.solve_summary import summary_objectives

        objectives = summary_objectives(result.stdout)
        assert objectives, (
            "No solve summary in FlexTool stdout.\n"
            f"--- stdout tail ---\n{result.stdout[-2000:]}"
        )
        obj_value = list(objectives.values())[-1]

        angle_pq = output_loc / "output_parquet" / scenario / "dc_angle_dt_e.parquet"
        assert angle_pq.exists(), (
            f"Expected aggregated DC angle parquet at {angle_pq}.\n"
            f"output_parquet contents: "
            f"{sorted(p.name for p in (output_loc / 'output_parquet' / scenario).glob('*')) if (output_loc / 'output_parquet' / scenario).exists() else 'MISSING'}"
        )
        angle_df = read_lean_parquet(angle_pq)
        # ``write_outputs`` wraps each result in ``pd.concat({scenario: df},
        # axis=1, names=['scenario'])`` so columns become a MultiIndex
        # ``(scenario, node)`` — drop the scenario level to recover the
        # node-keyed columns the original test expected.
        if hasattr(angle_df.columns, "nlevels") and angle_df.columns.nlevels > 1:
            angle_df = angle_df.droplevel("scenario", axis=1)
        # Build the original ``angle_row`` shape — ``{bus_label: value_str}``
        # — using the first realised timestep.  Values arrive numeric so
        # str-cast to mirror the legacy CSV ``DictReader`` behaviour.
        angle_row = {
            str(col): str(angle_df[col].iloc[0])
            for col in angle_df.columns
        }

        return {
            "case": case,
            "obj_value": obj_value,
            "angle_row": angle_row,
            "stdout": result.stdout,
            "work_dir": work_dir,
            "output_loc": output_loc,
        }

    def test_objective_value(self, case14_run: dict) -> None:
        """Total annualized cost matches expected DC-OPF result within 1%."""
        obj_value = case14_run["obj_value"]

        # Expected: all 259 MW demand served by gen at bus 1 ($7.920951/MWh)
        # Total demand = sum of Pd for all buses
        total_demand = sum(b.pd for b in case14_run["case"].buses)
        assert total_demand == pytest.approx(259.0, abs=0.1)

        # Hourly cost = total_demand * cheapest_gen_cost
        expected_hourly_cost = total_demand * 7.920951  # $2,051.53/h
        # FlexTool annualizes: objective = hourly_cost * 8760
        expected_annual = expected_hourly_cost * 8760

        assert obj_value == pytest.approx(expected_annual, rel=0.01), (
            f"Objective mismatch: got {obj_value:.2f}, "
            f"expected {expected_annual:.2f} "
            f"(hourly: {obj_value / 8760:.2f} vs {expected_hourly_cost:.2f})"
        )

    def test_reference_bus_angle_zero(self, case14_run: dict) -> None:
        """Reference bus (bus 1, type=3 slack) has angle = 0."""
        angle_row = case14_run["angle_row"]
        assert float(angle_row["bus_1"]) == 0.0

    def test_nonreference_buses_have_nonzero_angles(self, case14_run: dict) -> None:
        """Non-reference buses have non-zero voltage angles."""
        angle_row = case14_run["angle_row"]
        for bus_col in ["bus_2", "bus_3", "bus_5", "bus_9", "bus_14"]:
            assert float(angle_row[bus_col]) != 0.0, (
                f"{bus_col} should have non-zero angle"
            )


# ===================================================================
# Test 12: MATPOWER converter parameter regression (LATENT BUG B2)
# ===================================================================
#
# The MATPOWER → FlexTool converter has to write three things that are
# easy to forget and silently produce a wrong LP:
#
# 1. ``unit.conversion_method`` — must be a FlexTool method enum
#    (e.g. ``constant_efficiency``), NEVER the raw integer from
#    ``gencost.model``.
# 2. ``commodity.price`` — must reflect the linear coefficient ``c1``
#    from ``gencost`` so the cheap-fuel route is actually cheap.
# 3. ``node.node_type = "commodity"`` on the per-generator fuel node
#    — otherwise the node behaves as ``none``, the unit's input flow
#    has no inflow source, and the model serves load through
#    ``vq_state_up`` at the bus's ``penalty_up`` instead.  This was the
#    proximate cause of LATENT BUG B2 (case14 v_obj 1264× too large).
class TestMatpowerConverterRegression:
    """Regression: read_matpower converter writes the parameters that
    LATENT BUG B2 showed were necessary for a non-slack LP solution.
    """

    def test_converter_writes_node_type_commodity(self, tmp_path: Path) -> None:

        from flextool.process_inputs.read_matpower import (
            create_flextool_db_from_matpower,
            read_matpower,
        )

        case = read_matpower(str(_CASE14_PATH))
        db_path = str(tmp_path / "case14.sqlite")
        url = create_flextool_db_from_matpower(case, db_path)

        with open_database_mapping(url) as db:
            # Inspect every commodity_gen* node, plus collect the gen_*
            # unit parameters and the fuel_gen* commodity prices.
            commodity_nodes: dict[str, dict] = {}
            unit_params: dict[str, dict] = {}
            commodity_params: dict[str, dict] = {}

            for ent in db.get_entity_items(entity_class_name="node"):
                name = ent["name"]
                if name.startswith("commodity_gen"):
                    commodity_nodes[name] = {}
            for ent in db.get_entity_items(entity_class_name="unit"):
                name = ent["name"]
                if name.startswith("gen_"):
                    unit_params[name] = {}
            for ent in db.get_entity_items(entity_class_name="commodity"):
                name = ent["name"]
                if name.startswith("fuel_gen"):
                    commodity_params[name] = {}

            for pv in db.get_parameter_value_items(entity_class_name="node"):
                if pv["entity_name"] in commodity_nodes:
                    commodity_nodes[pv["entity_name"]][
                        pv["parameter_definition_name"]
                    ] = pv["parsed_value"]
            for pv in db.get_parameter_value_items(entity_class_name="unit"):
                if pv["entity_name"] in unit_params:
                    unit_params[pv["entity_name"]][
                        pv["parameter_definition_name"]
                    ] = pv["parsed_value"]
            for pv in db.get_parameter_value_items(entity_class_name="commodity"):
                if pv["entity_name"] in commodity_params:
                    commodity_params[pv["entity_name"]][
                        pv["parameter_definition_name"]
                    ] = pv["parsed_value"]

        # At least gen_1 and gen_2 are non-zero-capacity in case14.
        assert "gen_1" in unit_params and "gen_2" in unit_params

        # (1) conversion_method must be a FlexTool method enum, not the
        #     raw MATPOWER ``gencost.model`` integer.
        for name, params in unit_params.items():
            assert "conversion_method" in params, (
                f"{name}: conversion_method missing"
            )
            method = params["conversion_method"]
            # Defensive: spinedb_api may hand us back ``str`` or
            # ``ParameterValue`` wrappers.  Normalise to ``str`` and assert
            # against the documented FlexTool enum.
            method_str = str(method)
            assert method_str == "constant_efficiency", (
                f"{name}.conversion_method = {method_str!r}; expected "
                "'constant_efficiency' (must be a FlexTool method enum, "
                "NOT the raw gencost.model integer)"
            )

        # (2) commodity.price must reflect the linear cost coefficient
        #     from gencost.  case14 gen_1 has c1 = 7.920951.
        assert "fuel_gen1" in commodity_params
        assert float(commodity_params["fuel_gen1"]["price"]) == pytest.approx(
            7.920951, rel=1e-9,
        ), (
            "fuel_gen1.price must equal gencost c1 (7.920951 for case14); "
            f"got {commodity_params['fuel_gen1'].get('price')!r}"
        )
        # gen_2 cost 23.269494 in case14.
        assert "fuel_gen2" in commodity_params
        assert float(commodity_params["fuel_gen2"]["price"]) == pytest.approx(
            23.269494, rel=1e-9,
        )

        # (3) Each per-generator fuel node must declare node_type =
        #     "commodity".  Without this, the unit's input has no inflow
        #     source and the LP serves load through vq_state_up slack
        #     (the proximate cause of LATENT BUG B2).
        assert "commodity_gen1" in commodity_nodes
        assert "commodity_gen2" in commodity_nodes
        for name, params in commodity_nodes.items():
            assert "node_type" in params, (
                f"{name}: node_type parameter missing — LATENT BUG B2 "
                "regression"
            )
            assert str(params["node_type"]) == "commodity", (
                f"{name}.node_type = {params['node_type']!r}; expected "
                "'commodity'. Without this, FlexTool treats the node as "
                "default ``none`` with no inflow source, and load is "
                "served by vq_state_up slack at penalty_up."
            )
