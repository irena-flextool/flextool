"""A group's ``transfer_method`` overrides the transfer method of its connections on every path.

docs/reference/groups.md: a group ``transfer_method`` other than ``use_connection_transfer_methods`` applies to the
connections with both endpoints in the group (``dc_power_flow_with_angles``: the DC power-flow lines, one
signed flow each).  The input derivation applies it (the ct_method overrides → ``input/process_method``), and the
engine reads that classification (``_derived._process_method.process_methods``), so the DB-path topology follows
it: a case14 DC line has no second ``v_flow`` arc in the reverse direction (which would be in ``nodeBalance_eq``
and ``maxFlow`` but not in ``dc_flow_eq``, a lossless path around the DC power-flow physics), and a group
``unidirectional`` override makes the connection one-way.

Fixtures (JSON, never a checked-in .sqlite): ``case14_dc_power_flow.json`` ``dc_opf_test``; ``tests.json``
network chain with a group ``gwe`` over west and east overriding west_east (regular) to ``unidirectional``
and to ``exclusive_mip``.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import FLEXTOOL_ROOT, b64, make_db, run, utf8

pytestmark = pytest.mark.solver

NET = ["init", "west", "coal", "wind", "network"]
CASE14 = FLEXTOOL_ROOT / "tests" / "fixtures" / "case14_dc_power_flow.json"


def _group(method: str) -> tuple[list, list]:
    ents = [["group", "gwe", None], ["group__node", ["gwe", "west"], None],
            ["group__node", ["gwe", "east"], None]]
    return ents, [["group", "gwe", "transfer_method", b64(method, "str")]]


@pytest.fixture(scope="module")
def cases(tmp_path_factory) -> dict:
    out = {}
    url, scen = make_db(tmp_path_factory, alt="gto_case14", values=[], base_chain=["base"], fixture_json=CASE14)
    out["case14"] = (url, scen, list(run(tmp_path_factory, url, scen).values())[-1])
    for method in ("unidirectional", "exclusive_mip"):
        ents, vals = _group(method)
        url, scen = make_db(tmp_path_factory, alt=f"gto_{method}", values=vals, base_chain=NET, entities=ents)
        out[method] = (url, scen, list(run(tmp_path_factory, url, scen).values())[-1])
    return out


def _connection_methods(step) -> dict:
    """``{connection: method}`` of the run's ``input/process_method``."""
    pm = utf8(step.flex_data_provider.get("input/process_method"))
    return dict(pm.filter(pl.col("klass") == "connection").select("process", "method").iter_rows())


@pytest.mark.parametrize("case", ["case14", "unidirectional", "exclusive_mip"])
def test_classification_applies_group_override(cases, case) -> None:
    """The run's process classification gives the connection its group's transfer method."""
    _url, _scen, step = cases[case]
    expected = {"case14": "method_2way_1var_off", "unidirectional": "method_1way_1var_off",
                "exclusive_mip": "method_2way_2var_MIP_exclude"}[case]
    conn = "line_10_11" if case == "case14" else "west_east"
    assert _connection_methods(step)[conn] == expected


def test_dc_lines_have_one_arc(cases) -> None:
    """Every DC power-flow line has exactly one v_flow arc (its reverse flow is v_flow_back, tied to the
    angles by dc_flow_eq)."""
    _url, _scen, step = cases["case14"]
    pss = utf8(step.flex_data.process_source_sink)
    lines = pss.filter(pl.col("p").str.starts_with("line_"))
    assert lines.height > 0
    assert lines.group_by("p").len()["len"].to_list() == [1] * lines["p"].n_unique()
    back = utf8(step.flex_data.process_source_sink_2way_1var)
    assert set(back["p"].to_list()) == set(lines["p"].to_list())


def test_unidirectional_override_is_one_way(cases) -> None:
    _url, _scen, step = cases["unidirectional"]
    pss = utf8(step.flex_data.process_source_sink).filter(pl.col("p") == "west_east")
    assert pss.select("source", "sink").rows() == [("west", "east")]


def _two_groups(m1: str, m2: str) -> tuple[list, list]:
    ents, vals = [], []
    for g, m in (("gwe", m1), ("gwe2", m2)):
        ents += [["group", g, None], ["group__node", [g, "west"], None], ["group__node", [g, "east"], None]]
        vals.append(["group", g, "transfer_method", b64(m, "str")])
    return ents, vals


def test_conflicting_group_overrides_raise(tmp_path_factory) -> None:
    """Two groups over west and east with different overrides: the run (its input derivation) raises, naming the
    connection and the groups."""
    from flextool.engine.input._solve_state import FlexToolConfigError

    ents, vals = _two_groups("unidirectional", "exclusive_mip")
    url, scen = make_db(tmp_path_factory, alt="gto_conflict", values=vals, base_chain=NET, entities=ents)
    with pytest.raises(FlexToolConfigError, match=r"west_east \(gwe: unidirectional, gwe2: exclusive_mip\)"):
        run(tmp_path_factory, url, scen)


def test_equal_group_overrides_agree(tmp_path_factory) -> None:
    """Two groups with the same override are no conflict: one arc, as with a single group."""
    ents, vals = _two_groups("unidirectional", "unidirectional")
    url, scen = make_db(tmp_path_factory, alt="gto_same", values=vals, base_chain=NET, entities=ents)
    step = list(run(tmp_path_factory, url, scen).values())[-1]
    assert _connection_methods(step)["west_east"] == "method_1way_1var_off"
    pss = utf8(step.flex_data.process_source_sink).filter(pl.col("p") == "west_east")
    assert pss.select("source", "sink").rows() == [("west", "east")]
