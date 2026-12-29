"""Tests for the solution → parquet extraction (``process_outputs.read_highs_solution``).

Covers:
  * ``extract_variable`` on a hand-built ``polar_high.Solution``: every spec shape (MultiIndex vs single column, time vs
    period-only, variable vs dual), coarse steps, realized-step filtering, value scale, and the empty result;
  * the registry: no duplicate output names;
  * the custom writers with hand-computed values.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
from polar_high import Param, Solution

from flextool.engine.output._prices import solution_node_prices
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from tests._support.result_frames import read_lean_parquet
from flextool.process_outputs._solve_tables import Cells
from flextool.process_outputs.read_highs_solution import (
    VARIABLE_SPECS,
    VariableSpec,
    write_v_dual_invest_by_class,
    write_v_dual_node_balance,
    write_v_obj,
    write_variable,
)
from flextool.process_outputs.read_highs_solution._extract import added
from tests._support.provider import provider_from_csv_dirs
from tests._support.result_files import raw_files
from tests._support.result_frames import extract_variable
from tests._support.solutions import hand_solution


def _param(*dims: str, **cols) -> Param:
    """A real :class:`Param` built from column lists, e.g.
    ``_param("d", "t", d=["p2020"], t=["t0001"], value=[2.0])``."""
    return Param(dims, pl.DataFrame(cols))


_FLOW, _STATE, _INVEST = ("p", "source", "sink", "d", "t"), ("n", "d", "t"), ("p", "d")


# ---------------------------------------------------------------------------
# Registry sanity
# ---------------------------------------------------------------------------


def test_variable_specs_output_names_unique() -> None:
    """Every spec must write to a distinct parquet file."""
    out_names = [s.output_name or s.name for s in VARIABLE_SPECS]
    assert len(out_names) == len(set(out_names)), (
        f"duplicate output names: {[n for n in out_names if out_names.count(n) > 1]}"
    )


# ---------------------------------------------------------------------------
# extract_variable — shape permutations
# ---------------------------------------------------------------------------


def test_extract_multiindex_columns_with_time() -> None:
    sol = hand_solution({"v_flow": (_FLOW, [("p1", "srcA", "sinkX", "d1", "t1", 0.5),
                                            ("p1", "srcA", "sinkX", "d1", "t2", 0.6),
                                            ("p2", "srcB", "sinkY", "d1", "t1", 1.2)]),
                         "v_invest_p": (_INVEST, [("e1", "d1", 99.0)])})     # unrelated: must be ignored
    df = extract_variable(sol, "v_flow", ("process", "source", "sink"), solve_name="s1")
    assert df.index.names == ["solve", "period", "time"]
    assert df.columns.names == ["process", "source", "sink"]
    assert df.shape == (2, 2)
    assert df.loc[("s1", "d1", "t1"), ("p1", "srcA", "sinkX")] == 0.5
    # Missing (p2,srcB,sinkY, d1, t2) must be filled with 0.0
    assert df.loc[("s1", "d1", "t2"), ("p2", "srcB", "sinkY")] == 0.0


def _coarse_case(b: str = "B"):
    """A (coarse: the step t1 holds t1 and t2), ``b`` and C (fine); the solve realizes (d1, t2), (d1, t1), in that order."""
    fd = SimpleNamespace(
        realized_dispatch=pl.DataFrame({"period": ["d1", "d1"], "step": ["t2", "t1"]}),
        process_coarse_step=pl.DataFrame({"p": ["A", "A"], "d": ["d1", "d1"], "b_first": ["t1", "t1"], "t": ["t1", "t2"]}))
    sol = hand_solution({
        "v_flow": (_FLOW, [("A", "a", "x", "d1", "t1", 2.0), (b, "b", "x", "d1", "t1", 5.0),
                           (b, "b", "x", "d1", "t2", -0.0), (b, "b", "x", "d1", "t3", 7.0),
                           ("C", "c", "x", "d2", "t1", 9.0)]),
        "v_startup_linear": (("p", "d", "t"), [("A", "d1", "t1", 1.0)])})
    return sol, fd


@pytest.mark.parametrize("b", ["B", "B, old", "'B'"])
def test_extract_coarse_steps_in_the_realized_order(b) -> None:
    """Rows: the realized steps in their order.  Columns: the LP's order, also C's, which has no realized cell.  The
    coarse flow is copied to t2, the coarse start-up stays at t1; -0.0 is written as 0.0; (d1, t3) is not realized.
    The names come from the index columns, so a comma or quotes in one change nothing."""
    sol, fd = _coarse_case(b)
    flow = extract_variable(sol, "v_flow", ("process", "source", "sink"), solve_name="s1", flex_data=fd)
    assert list(flow.index) == [("s1", "d1", "t2"), ("s1", "d1", "t1")]
    assert list(flow.columns) == [("A", "a", "x"), (b, "b", "x"), ("C", "c", "x")]
    assert flow.to_numpy().tolist() == [[2.0, 0.0, 0.0], [2.0, 5.0, 0.0]]
    assert not np.signbit(flow.to_numpy()).any()
    start = extract_variable(sol, "v_startup_linear", ("process",), solve_name="s1", flex_data=fd)
    assert list(start.columns) == ["A"]
    assert start["A"].to_list() == [0.0, 1.0]
    none = extract_variable(sol, "v_state", ("node",), solve_name="s1", flex_data=fd)
    assert none.shape == (2, 0) and list(none.index) == list(flow.index)


def test_extract_without_a_realized_set_keeps_the_lp_rows_first() -> None:
    """No realized set (the ``--csv-dump`` mirrors): the steps in the order the LP has them, then those a coarse step adds."""
    sol, fd = _coarse_case()
    flow = extract_variable(sol, "v_flow", ("process", "source", "sink"), solve_name="s1",
                            coarse_steps=fd.process_coarse_step)
    assert [(d, t) for _s, d, t in flow.index] == [("d1", "t1"), ("d1", "t2"), ("d1", "t3"), ("d2", "t1")]
    fine = hand_solution({"v_flow": (_FLOW, [("A", "a", "x", "d1", "t1", 2.0), ("C", "c", "x", "d2", "t1", 9.0)])})
    flow = extract_variable(fine, "v_flow", ("process", "source", "sink"), solve_name="s1",
                            coarse_steps=fd.process_coarse_step)
    assert [(d, t) for _s, d, t in flow.index] == [("d1", "t1"), ("d2", "t1"), ("d1", "t2")]


def test_extract_single_col_with_time() -> None:
    sol = hand_solution({"v_state": (_STATE, [("nA", "d1", "t1", 10.0), ("nA", "d1", "t2", 20.0)])})
    df = extract_variable(sol, "v_state", ("node",), solve_name="s1")
    assert df.index.names == ["solve", "period", "time"]
    # Single-level column index with name preserved
    assert not isinstance(df.columns, pd.MultiIndex)
    assert df.columns.name == "node"
    assert list(df.columns) == ["nA"]


def test_extract_investments_of_processes_and_storages_are_one_table() -> None:
    """``v_invest``: the columns of ``v_invest_p``, then those of ``v_invest_n``."""
    sol = hand_solution({"v_invest_p": (("p", "d"), [("A", "d1", 3.0)]), "v_invest_n": (("n", "d"), [("N", "d1", 4.0)])})
    df = extract_variable(sol, "v_invest", ("entity",), solve_name="s1", has_time=False)
    assert df.index.names == ["solve", "period"]
    assert df.columns.name == "entity"
    assert list(df.columns) == ["A", "N"]
    assert df.loc[("s1", "d1")].to_list() == [3.0, 4.0]


def test_extract_a_unit_and_a_storage_of_one_name_give_the_storage_value() -> None:
    """A node may have the name of a process.  The table has one column for the two, with the storage's number: the
    storage part comes last in the LP.  It does not depend on the row order of a join (200 names, two periods)."""
    names = [f"x{i}" for i in range(200)]
    sol = hand_solution({"v_invest_p": (("p", "d"), [(x, d, 1.0) for d in ("d1", "d2") for x in names]),
                         "v_invest_n": (("n", "d"), [(x, d, 2.0) for d in ("d1", "d2") for x in names])})
    df = extract_variable(sol, "v_invest", ("entity",), solve_name="s1", has_time=False)
    assert list(df.columns) == names
    assert (df.to_numpy() == 2.0).all()


def test_extract_index_after_the_period_is_a_column() -> None:
    """``v_trade[c, n, d, i]``: the tier stands after the period in the LP and is the last column level."""
    sol = hand_solution({"v_trade": (("c", "n", "d", "i"), [("gas", "hub", "d1", "1", 6.0), ("gas", "hub", "d2", "2", 7.0)])})
    df = extract_variable(sol, "v_trade", ("commodity", "node"), solve_name="s1", has_time=False,
                          trailing_col_names=("tier",))
    assert df.columns.names == ["commodity", "node", "tier"]
    assert df.loc[("s1", "d1"), ("gas", "hub", "1")] == 6.0
    assert df.loc[("s1", "d2")].to_list() == [0.0, 7.0]


def test_extract_empty_result_has_correct_index_shape() -> None:
    """When no variables match, return a well-typed empty frame."""
    sol = hand_solution({"v_other": (("a", "b"), [("a", "b", 1.0)])})
    df = extract_variable(sol, "v_flow", ("process", "source", "sink"), solve_name="s1")
    assert df.shape == (0, 0)
    assert df.index.names == ["solve", "period", "time"]
    assert df.columns.names == ["process", "source", "sink"]


def test_extract_dual_uses_the_row_duals_and_applies_scale() -> None:
    sol = hand_solution({"v_flow": (_FLOW, [("p1", "a", "b", "d1", "t1", 999.0)])},      # must be ignored
                        duals={"maxInvest_entity_period": (("p", "d"), [("e1", "d1", 2.5e-3), ("e2", "d1", -1.1e-3)])})
    df = extract_variable(
        sol, "maxInvest_entity_period", ("entity",),
        solve_name="s1", has_time=False, source="row_dual", value_scale=1e6,
    )
    # scale of 1e6 applied
    assert df.loc[("s1", "d1"), "e1"] == pytest.approx(2500.0)
    assert df.loc[("s1", "d1"), "e2"] == pytest.approx(-1100.0)


def test_extract_col_dual_reads_the_reduced_costs() -> None:
    """source='col_dual' gives the reduced costs, not the values."""
    sol = hand_solution({"v_invest_p": (_INVEST, [("e1", "d1", 10.0)]), "v_invest_n": (("n", "d"), [("e2", "d1", 20.0)])},
                        reduced_costs={"v_invest_p": [0.5], "v_invest_n": [-1.2]})
    df = extract_variable(sol, "v_invest", ("entity",), solve_name="s1", has_time=False, source="col_dual")
    assert df.loc[("s1", "d1"), "e1"] == 0.5
    assert df.loc[("s1", "d1"), "e2"] == -1.2


@pytest.mark.parametrize("no_duals", [None, np.zeros(0)], ids=["missing", "empty"])
def test_extract_without_duals_has_the_rows_and_no_columns(no_duals) -> None:
    """A solver that returns no duals (Gurobi's result file): the table of its realized rows, without columns."""
    fd = SimpleNamespace(realized_dispatch=pl.DataFrame({"period": ["d1"], "step": ["t1"]}))
    sol = hand_solution(duals={"nodeBalance_eq": (_STATE, [("nA", "d1", "t1", 1.0)])})
    sol.row_dual = no_duals
    df = extract_variable(sol, "nodeBalance_eq", ("node",), solve_name="s1", source="row_dual", flex_data=fd)
    assert df.shape == (1, 0) and list(df.index) == [("s1", "d1", "t1")]


@pytest.mark.parametrize("source", ["row_dual", "col_dual"])
def test_extract_stops_when_the_lp_and_the_values_differ_in_number(source) -> None:
    """Two rows (columns) and one number: an error, never a table with a cell missing."""
    rows = [("nA", "d1", "t1", 1.0), ("nB", "d1", "t1", 2.0)]
    sol = hand_solution({"v_state": (_STATE, rows)}, duals={"nodeBalance_eq": (_STATE, rows)})
    setattr(sol, source, np.array([1.0]))
    with pytest.raises(ValueError, match="has 1 values"):
        extract_variable(sol, "nodeBalance_eq" if source == "row_dual" else "v_state", ("node",), solve_name="s1",
                         source=source)


def test_extract_no_period_produces_solve_only_index() -> None:
    """has_period=False collapses row index to ``(solve,)``."""
    sol = hand_solution(duals={"maxInvest_entity_total": (("p",), [("g1", 1.5), ("g2", -2.0)])})
    df = extract_variable(
        sol, "maxInvest_entity_total", ("group",), solve_name="s1",
        has_time=False, has_period=False, source="row_dual", value_scale=2.0,
    )
    assert df.index.names == ["solve"]
    assert df.index.tolist() == ["s1"]
    assert df.columns.name == "group"
    assert df.loc["s1", "g1"] == 3.0  # 1.5 × scale
    assert df.loc["s1", "g2"] == -4.0


def test_extract_node_balance_duals() -> None:
    """nodeBalance_eq is ``[node, period, time]``."""
    sol = hand_solution(duals={"nodeBalance_eq": (_STATE, [("nA", "d1", "t1", 1.0), ("nB", "d1", "t1", 2.0)])})
    df = extract_variable(sol, "nodeBalance_eq", ("node",), solve_name="s1", has_time=True, source="row_dual")
    assert df.columns.name == "node"
    assert list(df.columns) == ["nA", "nB"]
    assert df.loc[("s1", "d1", "t1"), "nA"] == 1.0
    assert df.loc[("s1", "d1", "t1"), "nB"] == 2.0


def test_extract_variable_with_another_index_is_an_error() -> None:
    """A variable whose LP index is not the one its spec names: an error, never a table without it."""
    sol = hand_solution({"v_state": (("x", *_STATE), [("extra", "nA", "d1", "t1", 99.0)])})
    with pytest.raises(ValueError, match="v_state.*x, n, d, t"):
        extract_variable(sol, "v_state", ("node",), solve_name="s1")


def test_extract_duals_with_another_index_are_left_out(caplog: pytest.LogCaptureFixture) -> None:
    """The rows of a stochastic investment solve carry the scenario leaf too (``minInvest_entity_total_path_p``): no table
    holds them, so the family is left out with one warning."""
    sol = hand_solution(duals={"minInvest_entity_total_path_p": (("p", "leaf"), [("u", "b1", 1.0), ("u", "b2", 2.0)])})
    with caplog.at_level("WARNING"):
        df = extract_variable(sol, "minInvest_entity_total_path_p", ("entity",), solve_name="s1", has_time=False,
                              has_period=False, source="row_dual")
    assert df.shape == (1, 0)
    assert caplog.text.count("minInvest_entity_total_path_p") == 1


@pytest.mark.parametrize("source", ["row_dual", "col_dual"])
@pytest.mark.parametrize("n", [1, 3])
def test_extract_stops_for_more_or_fewer_duals_than_lp_names(source, n) -> None:
    """An LP of two columns and two rows, with their names, and 1 or 3 numbers: neither may be read by position."""
    rows = [("nA", "d1", "t1", 1.0), ("nB", "d1", "t1", 2.0)]
    sol = hand_solution({"v_state": (_STATE, rows)}, duals={"nodeBalance_eq": (_STATE, rows)})
    sol.row_names, sol.col_names = ["r1", "r2"], ["c1", "c2"]
    setattr(sol, source, np.ones(n))
    with pytest.raises(RuntimeError, match=f"{n} {source} values for 2 LP names"):
        extract_variable(sol, "nodeBalance_eq" if source == "row_dual" else "v_state", ("node",), solve_name="s1",
                         source=source)


def test_duals_without_the_constraint_index_are_an_error() -> None:
    """A Solution built for a solve in another process without ``constraints=``: polar-high's error, not a table without
    prices."""
    sol = Solution(optimal=True, obj=0.0, col_value=np.zeros(0), row_dual=np.array([1.0]), col_names=[],
                   row_names=["nodeBalance_eq[nA,d1,t1]"], vars={})
    with pytest.raises(RuntimeError, match="constraints="):
        extract_variable(sol, "nodeBalance_eq", ("node",), solve_name="s1", source="row_dual")


@pytest.mark.parametrize("node", ["N", "'N'", "N, old"])
def test_the_node_price_and_the_co2_price_of_hand_written_duals(tmp_path, node) -> None:
    """Objective scale 1e-6, all weights 1.  Node price 4e-5 / 1e-6 = 40 at t1 and 0 at t2, also in the reader of the
    engine's handoff; CO2 dual -2e-6 / 1e-6 = -2.  The node's name is an index value: a comma or quotes change nothing."""
    fd = SimpleNamespace(realized_dispatch=pl.DataFrame({"period": ["d1", "d1"], "step": ["t1", "t2"]}),
                         dt=pl.DataFrame({"d": ["d1", "d1"], "t": ["t1", "t2"]}))
    sol = hand_solution(duals={"nodeBalance_eq": (_STATE, [(node, "d1", "t1", 4e-5), (node, "d1", "t2", 0.0)]),
                               "co2_max_annual": (("g", "d"), [("G", "d1", -2e-6)])})
    (spec,) = [s for s in VARIABLE_SPECS if s.name == "co2_max_annual"]
    with raw_files(tmp_path, "s1") as block:
        write_v_dual_node_balance(sol, solve_name="s1", block=block, flex_data=fd, scale_the_objective=1e-6)
        write_variable(sol, spec, solve_name="s1", block=block, flex_data=fd, scale_the_objective=1e-6)
    price = read_lean_parquet(tmp_path / "v_dual_node_balance__s1.parquet")
    assert list(price.columns) == [node]
    assert price[node].to_list() == pytest.approx([40.0, 0.0])
    handoff = solution_node_prices(sol, fd, inv_scale=1e6).sort("t")
    assert handoff.select("n", "d", "t").rows() == [(node, "d1", "t1"), (node, "d1", "t2")]
    assert handoff["price"].to_list() == pytest.approx([40.0, 0.0])
    assert read_lean_parquet(tmp_path / "v_dual_co2_max_annual__s1.parquet").loc[("s1", "d1"), "G"] == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# Realized-dispatch / realized-periods filtering (integrated cheaply)
# ---------------------------------------------------------------------------


def test_realized_dispatch_filter(tmp_path: Path) -> None:
    """Item 163: no disk fallback — the (period, step) filter frame comes from the provider,
    keyed ``solve_data/realized_dispatch`` (the key ``_provider_lookup`` derives from the
    ``realized_dispatch_csv`` path's parent/stem)."""
    sd = tmp_path / "solve_data"
    sd.mkdir()
    # Only t1 is realized; t2 must be dropped.
    (sd / "realized_dispatch.csv").write_text("period,step\nd1,t1\n")
    provider = provider_from_csv_dirs(solve_data_dir=sd)
    sol = hand_solution({"v_state": (_STATE, [("nA", "d1", "t1", 10.0), ("nA", "d1", "t2", 20.0)])})
    df = extract_variable(
        sol, "v_state", ("node",), solve_name="s1",
        realized_dispatch_csv=sd / "realized_dispatch.csv",
        provider=provider,
    )
    assert df.shape == (1, 1)
    assert ("s1", "d1", "t1") in df.index
    assert ("s1", "d1", "t2") not in df.index


def test_realized_periods_filter(tmp_path: Path) -> None:
    """Item 163: a dispatch-only roll — an EMPTY realized-INVEST period list — makes a
    ``period_source="invest"`` variable (``v_invest`` / ``v_divest``) emit NO rows for the roll, even
    though its dispatch axis (``flex_data.realized_dispatch``) has periods.  This is the still-
    provider-driven mechanism in :func:`_load_realized_invest_periods_list` (no disk fallback), keyed
    ``solve_data/realized_invest_periods_of_current_solve`` — see the ``period_source="invest"``
    VariableSpec comment for why a dispatch-only roll must contribute no rows.
    """
    sd = tmp_path / "solve_data"
    sd.mkdir()
    (sd / "realized_invest_periods_of_current_solve.csv").write_text("period\n")  # empty: no investment this roll
    provider = provider_from_csv_dirs(solve_data_dir=sd)
    fd = SimpleNamespace(
        realized_dispatch=pl.DataFrame({"period": ["d1", "d2"], "step": ["t1", "t1"]}),
        recourse_invest=False,
    )
    sol = hand_solution({"v_invest_p": (_INVEST, [("e1", "d1", 42.0), ("e1", "d2", 99.0)])})
    df = extract_variable(
        sol, "v_invest", ("entity",), solve_name="s1",
        has_time=False, period_source="invest",
        realized_periods_csv=sd / "realized_invest_periods_of_current_solve.csv",
        provider=provider, flex_data=fd,
    )
    assert df.shape == (0, 1)
    assert ("s1", "d1") not in df.index
    assert ("s1", "d2") not in df.index


# ---------------------------------------------------------------------------
# write_variable / write_all_variables — file I/O round-trip
# ---------------------------------------------------------------------------


def test_write_variable_round_trip(tmp_path: Path) -> None:
    sol = hand_solution({"v_state": (_STATE, [("nA", "d1", "t1", 1.5), ("nB", "d1", "t1", 2.5)])})
    spec = VariableSpec("v_state", ("node",))
    with raw_files(tmp_path, "s1") as block:
        write_variable(sol, spec, solve_name="s1", block=block)
    back = read_lean_parquet(tmp_path / "v_state__s1.parquet")
    assert back.columns.name == "node"
    assert back.index.names == ["solve", "period", "time"]
    assert back.loc[("s1", "d1", "t1"), "nB"] == 2.5


def test_a_quantity_of_several_lp_families_is_their_sum(tmp_path: Path) -> None:
    """The families p and n hold different entities, and u is in both: 1 + 10.  A family without a row adds nothing.  The
    columns are in the order of their names, also when one family has rows only (n1 is after u in the LP)."""
    rows = {"cap_p": (_INVEST, [("u", "d1", 1.0), ("w", "d1", 2.0)]), "cap_n": (("n", "d"), [("u", "d1", 10.0), ("n1", "d1", 3.0)])}
    fd = SimpleNamespace(realized_dispatch=pl.DataFrame({"period": ["d1"], "step": ["t1"]}))
    with raw_files(tmp_path, "s1") as block:
        for name, sources in (("both", ("cap_p", "cap_n")), ("one", ("cap_none", "cap_n"))):
            spec = VariableSpec(name, ("entity",), has_time=False, derived_from=sources)
            write_variable(hand_solution(rows), spec, solve_name="s1", block=block, flex_data=fd)
    assert read_lean_parquet(tmp_path / "both__s1.parquet").loc[("s1", "d1")].to_dict() == {"u": 11.0, "w": 2.0, "n1": 3.0}
    assert read_lean_parquet(tmp_path / "one__s1.parquet").loc[("s1", "d1")].to_dict() == {"u": 10.0, "n1": 3.0}
    assert [list(read_lean_parquet(tmp_path / f"{name}__s1.parquet")) for name in ("both", "one")] == [["n1", "u", "w"], ["n1", "u"]]


def test_a_ladder_purchase_is_written_as_its_realized_part(tmp_path: Path) -> None:
    """Purchases 8 (tier 1) and 4 (tier 2) of gas in d1, of which the solve realizes a quarter; none of oil's 6."""
    trade = [("gas", "n", "d1", "1", 8.0), ("gas", "n", "d1", "2", 4.0), ("oil", "n", "d1", "1", 6.0)]
    spec = VariableSpec("v_trade", ("commodity", "node"), has_time=False, trailing_col_names=("tier",), realized_part=True)
    fd = SimpleNamespace(realized_dispatch=pl.DataFrame({"period": ["d1"], "step": ["t1"]}))
    with raw_files(tmp_path, "s1") as block:
        write_variable(hand_solution({"v_trade": (("c", "n", "d", "i"), trade)}), spec, solve_name="s1", block=block,
                       flex_data=fd, realized_shares={("gas", "n", "d1"): 0.25})
    row = read_lean_parquet(tmp_path / "v_trade__s1.parquet").loc[("s1", "d1")]
    assert row.to_dict() == {("gas", "n", "1"): 2.0, ("gas", "n", "2"): 1.0, ("oil", "n", "1"): 0.0}


def test_write_v_obj_scalar(tmp_path: Path) -> None:
    """v_obj file contains the (solve,)-indexed objective in user units: ``Solution.obj``, which has the objective
    constant in it, × 1e6 (the default scale)."""
    sol = hand_solution(obj=1.234)
    with raw_files(tmp_path, "s1") as block:
        write_v_obj(sol, solve_name="s1", block=block)
    df = read_lean_parquet(tmp_path / "v_obj__s1.parquet")
    assert df.index.name == "solve"
    assert df.loc["s1", "objective"] == pytest.approx(1.234e6)


def test_write_v_dual_invest_by_class_splits_entities(tmp_path: Path) -> None:
    """Produces 3 parquets; each keeps only entities matching its class.

    Item 163: the entity-class membership comes from the sub-solve's
    FlexDataProvider (``input/process_unit`` / ``input/process_connection`` /
    ``input/node``), never from a work-folder CSV — a normal run never
    writes those CSVs.

    Also pins the col-dual scaling: HiGHS returns the reduced cost in
    scaled-objective units, so the writer multiplies by
    ``1 / scale_the_objective``.  With ``scale_the_objective=1e-6`` the
    written values equal the raw col duals × 1e6.
    """
    provider = FlexDataProvider()
    provider.put("input/process_unit", pl.DataFrame({"process_unit": ["u1", "u2"]}))
    provider.put("input/process_connection", pl.DataFrame({"process_connection": ["c1"]}))
    provider.put("input/node", pl.DataFrame({"node": ["n1"]}))

    sol = hand_solution({"v_invest_p": (_INVEST, [(p, "p2020", 0.0) for p in ("u1", "u2", "c1")]),
                         "v_invest_n": (("n", "d"), [("n1", "p2020", 0.0)])},
                        reduced_costs={"v_invest_p": [1.1, 2.2, 3.3], "v_invest_n": [4.4]})

    scale = 1e-6
    with raw_files(tmp_path / "output_raw", "s1") as block:
        write_v_dual_invest_by_class(
            sol, solve_name="s1",
            block=block,
            provider=provider,
            scale_the_objective=scale,
        )
    assert len(list((tmp_path / "output_raw").glob("*.parquet"))) == 3
    unit_df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_invest_unit__s1.parquet")
    conn_df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_invest_connection__s1.parquet")
    node_df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_invest_node__s1.parquet")

    inv_scale = 1.0 / scale  # 1e6
    assert sorted(unit_df.columns) == ["u1", "u2"]
    assert list(conn_df.columns) == ["c1"]
    assert list(node_df.columns) == ["n1"]
    assert unit_df.loc[("s1", "p2020"), "u1"] == pytest.approx(1.1 * inv_scale)
    assert unit_df.loc[("s1", "p2020"), "u2"] == pytest.approx(2.2 * inv_scale)
    assert conn_df.loc[("s1", "p2020"), "c1"] == pytest.approx(3.3 * inv_scale)
    assert node_df.loc[("s1", "p2020"), "n1"] == pytest.approx(4.4 * inv_scale)


def test_write_v_dual_invest_by_class_honours_custom_scale(tmp_path: Path) -> None:
    """A non-default scale_the_objective scales the reduced cost by 1/scale."""
    provider = FlexDataProvider()
    provider.put("input/process_unit", pl.DataFrame({"process_unit": ["u1"]}))
    provider.put(
        "input/process_connection",
        pl.DataFrame({"process_connection": []}, schema={"process_connection": pl.Utf8}),
    )
    provider.put("input/node", pl.DataFrame({"node": []}, schema={"node": pl.Utf8}))

    sol = hand_solution({"v_invest_p": (_INVEST, [("u1", "p2020", 0.0)])}, reduced_costs={"v_invest_p": [5.0]})
    scale = 2e-3
    with raw_files(tmp_path / "output_raw", "s1") as block:
        write_v_dual_invest_by_class(
            sol, solve_name="s1",
            block=block,
            provider=provider,
            scale_the_objective=scale,
        )
    unit_df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_invest_unit__s1.parquet")
    assert unit_df.loc[("s1", "p2020"), "u1"] == pytest.approx(5.0 / scale)


def test_v_dual_invest_classes_ignore_input_csvs(tmp_path: Path) -> None:
    """A stale ``input/process_connection.csv`` (left by an earlier run / dump) must not override
    the provider's entity-class membership — item 163 T8: the writer never reads the work folder."""
    (tmp_path / "input").mkdir()
    # Stale disk file: claims u1 is a connection. The writer must ignore it.
    (tmp_path / "input" / "process_connection.csv").write_text("process_connection\nu1\n")

    provider = FlexDataProvider()
    provider.put("input/process_unit", pl.DataFrame({"process_unit": ["u1"]}))
    provider.put(
        "input/process_connection",
        pl.DataFrame({"process_connection": []}, schema={"process_connection": pl.Utf8}),
    )
    provider.put("input/node", pl.DataFrame({"node": []}, schema={"node": pl.Utf8}))

    sol = hand_solution({"v_invest_p": (_INVEST, [("u1", "p2020", 0.0)])}, reduced_costs={"v_invest_p": [1.0]})
    with raw_files(tmp_path / "output_raw", "s1") as block:
        write_v_dual_invest_by_class(
            sol, solve_name="s1",
            block=block,
            provider=provider,
            scale_the_objective=1e-6,
        )
    unit_df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_invest_unit__s1.parquet")
    conn_df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_invest_connection__s1.parquet")
    assert list(unit_df.columns) == ["u1"]
    assert list(conn_df.columns) == []


def test_write_v_dual_invest_by_class_requires_provider(tmp_path: Path) -> None:
    """Item 163: a None provider is a wiring bug, not a tolerated absence — raise, don't silently
    revert to an empty entity-class split."""
    sol = hand_solution({"v_invest_p": (_INVEST, [("u1", "p2020", 0.0)])}, reduced_costs={"v_invest_p": [1.0]})
    with pytest.raises(ValueError, match="FlexDataProvider"):
        with raw_files(tmp_path / "output_raw", "s1") as block:
            write_v_dual_invest_by_class(
                sol, solve_name="s1", block=block, provider=None,
            )


def test_write_v_dual_node_balance_applies_per_period_inflation(tmp_path: Path) -> None:
    """price = +raw_dual × 1e6 / (timestep_weight · inflation / period_share); arity-3 polars row names.

    Item 163: the weights come from ``flex_data`` only (no ``solve_data`` CSV fallback) — a stub carrying
    the values the CSVs used to.  The default scale 1e-6 applies without ``scale_the_objective`` given.
    """
    fd = SimpleNamespace(
        p_timestep_weight=_param("d", "t", d=["p2020"], t=["t0001"], value=[2.0]),
        p_inflation_op=_param("d", d=["p2020", "p2025"], value=[1.0, 2.0]),
        p_period_share=_param("d", d=["p2020", "p2025"], value=[0.5, 0.25]),
        pdt_branch_weight=None,
        p_step_duration=None,
        # ``dt`` is the (d, t) domain :func:`price_weight_from_components` unions in: without it, a period
        # with no ``p_timestep_weight`` row (p2025 here) would be absent from the weight frame entirely and
        # fall back to weight 1 (null -> fill_null(1.0)) instead of the period-only components' 2.0/0.25=8.
        dt=pl.DataFrame({"d": ["p2020", "p2025"], "t": ["t0001", "t0001"]}),
    )
    sol = hand_solution(duals={"nodeBalance_eq": (_STATE, [("nA", "p2020", "t0001", 3e-6),
                                                           ("nA", "p2025", "t0001", -4e-6)])})     # scaled duals
    with raw_files(tmp_path / "output_raw", "s1") as block:
        write_v_dual_node_balance(
            sol, solve_name="s1",
            block=block,
            flex_data=fd,
        )
    df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_node_balance__s1.parquet")
    # (s1, p2020, t0001): 3e-6 × 1e6 / (2.0 · 1.0 / 0.5) = 0.75
    # (s1, p2025, t0001): -4e-6 × 1e6 / (1.0 · 2.0 / 0.25) = -0.5   (no timestep weight row → 1)
    assert df.loc[("s1", "p2020", "t0001"), "nA"] == pytest.approx(0.75)
    assert df.loc[("s1", "p2025", "t0001"), "nA"] == pytest.approx(-0.5)


def test_write_v_dual_reserve_balance_sums_requirement_rows(tmp_path: Path) -> None:
    """reserve_price_t = the sum of the duals of the group's requirement rows (timeseries, dynamic, and the
    large-failure rows of every failing process), whatever the group's reserve_method; no method CSV needed.
    Price = Σ dual × 1e6 (default scale, no weight components → weight 1).

    Item 163: no FlexData weight components at all, but ``dt`` still supplies the (period, time) domain so
    the weight frame covers the dual's cell (an empty domain would give a null price, not weight 1).
    """
    from flextool.process_outputs.read_highs_solution import write_v_dual_reserve_balance

    fd = SimpleNamespace(
        p_timestep_weight=None, p_inflation_op=None, p_period_share=None,
        pdt_branch_weight=None, p_step_duration=None,
        dt=pl.DataFrame({"d": ["p2020"], "t": ["t0001"]}),
    )
    rug, at = ("r", "ud", "g"), ("p2020", "t0001")
    sol = hand_solution(duals={
        "reserveBalance_timeseries_eq": ((*rug, "d", "t"), [("both", "up", "g1", *at, 1.5e-6)]),
        "reserveBalance_dynamic_eq": ((*rug, "d", "t"), [("both", "up", "g1", *at, 7.0e-6), ("dz", "up", "g2", *at, 2.5e-6),
                                                         ("mix", "up", "g3", *at, 3.5e-6)]),
        "reserveBalance_up_n_1_eq": ((*rug, "p_fail", "d", "t"), [
            ("mix", "up", "g3", "f1", *at, 0.5e-6), ("mix", "up", "g3", "f2", *at, 1.0e-6),
            ("n1", "up", "g4", "f1", *at, 2.0e-6), ("n1", "up", "g4", "f2", *at, 0.25e-6)]),
        "reserveBalance_down_n_1_eq": ((*rug, "p_fail", "d", "t"), [("nd", "down", "g5", "f1", *at, 0.75e-6)])})
    with raw_files(tmp_path / "output_raw", "s1") as block:
        write_v_dual_reserve_balance(sol, solve_name="s1", block=block, flex_data=fd)
    df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_reserve__upDown__group__period__t__s1.parquet")
    cols = {tuple(str(x) for x in c): c for c in df.columns}
    expected = {("both", "up", "g1"): 8.5, ("dz", "up", "g2"): 2.5, ("mix", "up", "g3"): 5.0,
                ("n1", "up", "g4"): 2.25, ("nd", "down", "g5"): 0.75}
    assert set(cols) == set(expected)
    for key, price in expected.items():
        assert df.loc[("s1", "p2020", "t0001"), cols[key]] == pytest.approx(price)


def test_write_v_dual_reserve_balance_divides_by_step_and_weights(tmp_path: Path) -> None:
    """reserve_price = dual / s / (Δt · tw · inflation / period_share): 6e-6 × 1e6 / (2 · 0.5 · 3 / 0.25) = 0.5.

    Item 163: every weight component is a FlexData stub (no ``solve_data`` CSVs)."""
    from flextool.process_outputs.read_highs_solution import write_v_dual_reserve_balance

    fd = SimpleNamespace(
        p_timestep_weight=_param("d", "t", d=["p2020"], t=["t0001"], value=[0.5]),
        p_inflation_op=_param("d", d=["p2020"], value=[3.0]),
        p_period_share=_param("d", d=["p2020"], value=[0.25]),
        pdt_branch_weight=None,
        p_step_duration=_param("d", "t", d=["p2020"], t=["t0001"], value=[2.0]),
        dt=pl.DataFrame({"d": ["p2020"], "t": ["t0001"]}),
    )
    sol = hand_solution(duals={"reserveBalance_timeseries_eq": (("r", "ud", "g", "d", "t"),
                                                                [("r", "up", "g", "p2020", "t0001", 6e-6)])})
    with raw_files(tmp_path / "output_raw", "s1") as block:
        write_v_dual_reserve_balance(sol, solve_name="s1", block=block, flex_data=fd)
    df = read_lean_parquet(tmp_path / "output_raw" / "v_dual_reserve__upDown__group__period__t__s1.parquet")
    assert df.iloc[0, 0] == pytest.approx(0.5)


def test_the_sum_of_tables_with_different_rows_is_an_error() -> None:
    """Rows of one table must not be added to other steps of the next.  a = 1, 2 and 10, 20 in the key that both have; b only in the second."""
    first = Cells([["p", "p"], ["t1", "t2"]], [("a",)], ["str"], np.array([[1.0, 2.0]]))
    second = Cells([["p", "p"], ["t1", "t2"]], [("b",), ("a",)], ["str"], np.array([[5.0, 6.0], [10.0, 20.0]]))
    both = added([first, second])
    assert both.keys == [("a",), ("b",)] and both.values.tolist() == [[11.0, 22.0], [5.0, 6.0]]
    with pytest.raises(ValueError, match="different rows"):
        added([first, Cells([["p"], ["t1"]], [("a",)], ["str"], np.array([[1.0]]))])
