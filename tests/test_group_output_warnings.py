"""Tests for the validation warnings emitted when a group-level output
flag is set but the group has no members of the required entity class.

The warnings are emitted by
``flextool.input_derivation._validators.validate_group_output_memberships``
and cover three silent-no-op cases (v58 vocabulary):

* ``group.print_dispatch: yes`` with no ``group__node`` row
* ``group.print_indicators: yes`` with no ``group__node`` row
* ``flowGroup.flow_aggregator`` set to a non-``none`` method with no
  ``flowGroup__unit__node`` or ``flowGroup__connection__node`` row

plus the double-counting guard.  They are coded warnings (W-0002, W-0001, W-0003 of
``flextool.run_warnings``): one line per case naming how many groups and the first, the
full list in the ``flextool.warnings`` debug log.
"""
from __future__ import annotations

import logging

import pytest

from flextool import run_warnings
from flextool.engine.input._storage_step import with_storages
from flextool.input_data import InputBuilder, InputData
from flextool.input_derivation._validators import validate_group_output_memberships

# Parameter names whose class is ``flowGroup`` (the v58 carve-out); every
# other parameter checked by the validator lives on ``group``.
_FLOWGROUP_PARAMS = {"flow_aggregator"}


#: The dimensions of the membership classes.
_MEMBERSHIPS = {"group__node": ("group", "node"), "flowGroup__unit__node": ("flowGroup", "unit", "node"),
                "flowGroup__connection__node": ("flowGroup", "connection", "node"),
                "flowGroup__storage": ("flowGroup", "storage"), "storage__node": ("storage", "node")}


def _input(parameter_values: list[tuple[str, str, str]], memberships: dict[str, list[tuple[str, ...]]],
           storage_values: dict[tuple[str, str], str | float] | None = None) -> InputData:
    """An input with the *parameter_values* ``(entity, parameter, value)``, of ``flowGroup`` for
    :data:`_FLOWGROUP_PARAMS` and else of ``group``, the *memberships* ``{class: rows}``, the *storage_values*
    ``{(storage, parameter): value}`` and every entity they name."""
    builder = InputBuilder(["base"], {"s": ["base"]}, "s")
    values = [("flowGroup" if name in _FLOWGROUP_PARAMS else "group", entity, name, value)
              for entity, name, value in parameter_values]
    values += [("storage", storage, name, value) for (storage, name), value in (storage_values or {}).items()]
    named = {(cls, entity) for cls, entity, _name, _value in values}
    named |= {member for cls, rows in memberships.items() for row in rows for member in zip(_MEMBERSHIPS[cls], row)}
    for cls in ("group", "flowGroup", "node", "unit", "connection", "storage"):
        builder.add_class(cls)
    for cls, entity in sorted(named):
        builder.add_entity(cls, (entity,))
    for cls, rows in memberships.items():
        builder.add_class(cls, _MEMBERSHIPS[cls])
        for row in rows:
            builder.add_entity(cls, row)
    for cls, entity, name, value in values:
        builder.add_value(cls, name, (entity,), "base", value, "str" if isinstance(value, str) else "float")
    return builder.build()


def _run_validation(data: InputData, caplog, level: int = logging.WARNING) -> list[logging.LogRecord]:
    """The records of the ``flextool.warnings`` logger at *level* or above (DEBUG adds the full lists)."""
    caplog.set_level(level, logger=run_warnings.LOGGER_NAME)
    run_warnings.start_run()
    validate_group_output_memberships(*with_storages(data))
    return [r for r in caplog.records if r.name == run_warnings.LOGGER_NAME and r.levelno >= level]


def test_print_dispatch_missing_group_node(caplog: pytest.LogCaptureFixture) -> None:
    data = _input(
        parameter_values=[("gNoNodes", "print_dispatch", "yes")],
        memberships={},
    )
    records = _run_validation(data, caplog)
    msgs = [r.getMessage() for r in records]
    assert any("gNoNodes" in m and "print_dispatch" in m
               and "group__node" in m for m in msgs), msgs


def test_print_indicators_missing_group_node(caplog: pytest.LogCaptureFixture) -> None:
    data = _input(
        parameter_values=[("gNoNodes", "print_indicators", "yes")],
        memberships={},
    )
    records = _run_validation(data, caplog)
    msgs = [r.getMessage() for r in records]
    assert any("gNoNodes" in m and "print_indicators" in m
               and "group__node" in m for m in msgs), msgs


def test_flow_aggregator_missing_flow_members(caplog: pytest.LogCaptureFixture) -> None:
    data = _input(
        parameter_values=[("gNoFlows", "flow_aggregator", "both")],
        memberships={},
    )
    records = _run_validation(data, caplog)
    msgs = [r.getMessage() for r in records]
    assert msgs == ["Warning: flowGroup has flow_aggregator but no flow members ('gNoFlows') [W-0001]"], msgs


def test_flow_aggregator_none_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    """``flow_aggregator: none`` requests no output — never warns even
    without flow members."""
    data = _input(
        parameter_values=[("gNoFlows", "flow_aggregator", "none")],
        memberships={},
    )
    records = _run_validation(data, caplog)
    assert records == [], [r.getMessage() for r in records]


def test_overlap_double_count_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Two dispatch-bound flowGroups sharing one (process, node) arc must
    trigger the double-counting warning naming both flowGroups."""
    data = _input(
        parameter_values=[
            ("fgA", "flow_aggregator", "both"),
            ("fgB", "flow_aggregator", "dispatch_plots_only"),
        ],
        memberships={
            "flowGroup__unit__node": [
                ("fgA", "u1", "nA"),
                ("fgB", "u1", "nA"),
            ],
        },
    )
    records = _run_validation(data, caplog, logging.DEBUG)
    msgs = [r.getMessage() for r in records]
    assert [m for m in msgs if m.startswith("Warning")] == [
        "Warning: flow is in several dispatch-plot flowGroups (counted twice) ('u1, nA') [W-0003]"], msgs
    assert "W-0003 u1, nA: in flowGroups fgA, fgB" in msgs, msgs        # the flowGroups go to the debug log


def test_overlap_standalone_only_no_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Two flowGroups sharing an arc where one is
    ``standalone_aggregator_only`` are NOT both dispatch-bound, so the
    overlap is legitimate and no double-count warning fires."""
    data = _input(
        parameter_values=[
            ("fgA", "flow_aggregator", "both"),
            ("fgStandalone", "flow_aggregator", "standalone_aggregator_only"),
        ],
        memberships={
            "flowGroup__unit__node": [
                ("fgA", "u1", "nA"),
                ("fgStandalone", "u1", "nA"),
            ],
        },
    )
    records = _run_validation(data, caplog)
    msgs = [r.getMessage() for r in records]
    assert not any("W-0003" in m for m in msgs), msgs


def test_no_warnings_when_memberships_match(caplog: pytest.LogCaptureFixture) -> None:
    """Setting the flag with the right membership must be silent."""
    data = _input(
        parameter_values=[
            ("gNode", "print_dispatch", "yes"),
            ("gNode", "print_indicators", "yes"),
            ("fgUnit", "flow_aggregator", "dispatch_plots_only"),
            ("fgConn", "flow_aggregator", "both"),
        ],
        memberships={
            "group__node": [("gNode", "nA")],
            "flowGroup__unit__node": [("fgUnit", "u1", "nA")],
            "flowGroup__connection__node": [("fgConn", "c1", "nA")],
        },
    )
    records = _run_validation(data, caplog)
    assert records == [], [r.getMessage() for r in records]


def test_several_groups_give_one_line_per_case(caplog: pytest.LogCaptureFixture) -> None:
    """Three groups with print_dispatch and no nodes, two flowGroups without flows: one line each, naming how
    many and the first; the full lists are in the debug log."""
    data = _input(
        parameter_values=[(g, "print_dispatch", "yes") for g in ("g3", "g1", "g2")]
        + [("fgB", "flow_aggregator", "both"), ("fgA", "flow_aggregator", "standalone_aggregator_only")],
        memberships={},
    )
    msgs = [r.getMessage() for r in _run_validation(data, caplog, logging.DEBUG)]
    assert [m for m in msgs if m.startswith("Warning")] == [
        "Warning: group has print_dispatch: yes but no group__node members (3 cases, e.g. 'g1') [W-0002]",
        "Warning: flowGroup has flow_aggregator but no flow members (2 cases, e.g. 'fgA') [W-0001]",
    ], msgs
    assert "W-0002 all cases: g1; g2; g3" in msgs, msgs
    assert "W-0001 fgB: flow_aggregator: both" in msgs, msgs


def test_a_built_in_storage_is_a_flow_member(caplog: pytest.LogCaptureFixture) -> None:
    """A ``flowGroup__storage`` member has the flows of its storage's internal connection: the flowGroups are not
    without flows (no W-0001), and two of them count the storage's flow at its node twice; the storage is named."""
    data = _input(
        parameter_values=[("fgA", "flow_aggregator", "both"), ("fgB", "flow_aggregator", "dispatch_plots_only")],
        memberships={"storage__node": [("battery", "nA")],
                     "flowGroup__storage": [("fgA", "battery"), ("fgB", "battery")]},
        storage_values={("battery", "storage_method"): "round_trip_combined_limit",
                        ("battery", "unit_size_energy"): 4.0, ("battery", "unit_size_flow"): 1.0},
    )
    msgs = [r.getMessage() for r in _run_validation(data, caplog, logging.DEBUG)]
    assert "W-0003 battery, nA: in flowGroups fgA, fgB" in msgs, msgs
    assert not any("W-0001" in m for m in msgs), msgs
