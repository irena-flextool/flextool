"""The result tables of N-1 security (``engine/output/_n_1_report.py``, ``process_outputs/out_n_1_security.py``).

Hand values, MW, with the networks of ``test_n_1_security.py`` (P = the output of gA; two steps of one hour, so an hour of the
model stands for 4380 hours of the year).

**Triangle**, demand 180.  Ratio 1: P = 100, ab carries 66.7, ac and cb 33.3.  With ab out the others carry 100, with ac or cb out ab
does: every line is at 100 of 100.  Ratio 1.2: P = 120, every line at 120 of 120.  Ratio 2: P = 150 (the limit before an outage), every
line at 150 of 200, and no row of the model can bind.

**Double line**: P = 200, D (2 circuits of 100) carries 133.3 and E 66.7.  One circuit of D out: the other carries 100 of 100 and E
100 of 100.  E out: D carries 200 of 200, as full as after its own circuit, whose name comes first.  When both circuits can fail
together: P = 100, D 66.7 and E 33.3.  One circuit out: 50 of 100, and E 50; E out: D 100 of 200; both circuits out: E 100 of 100.

**Overload**: gA alone, demand 150, a penalty of 1000: 150 on every line after its worst outage.  The ratings after an outage are
140 in the first hour and 100 in the second: 10 and 50 MW over.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.lean_parquet import read_lean_parquet, read_lean_parquet_column_meta
from flextool.result_table import ResultTable
from tests.engine._unit_db import RunCache, b64, build, cstr_over, write_run_outputs
from tests.model._n_1_db import ONE_CIRCUIT, ROLLING, SOLVE, STEPS, by_index, dc_model, double_line, names, triangle

pytestmark = pytest.mark.solver

_RUNS = RunCache()
HOURS = 4380.0
FIRST_OVER = {"t0001": 1.4, "t0002": 1.0}
TABLES = {"n_1_loading_dt_e", "n_1_worst_outage_dt_e", "n_1_loading_d_e", "n_1_worst_outage_d_e", "n_1_lost_dt_e", "n_1_lost_d_e"}


def _run(tmp_path_factory, alt: str, model: tuple[list, list], *, write_methods=("parquet",)) -> tuple[list, "object"]:
    """The solves, and the folder of the result tables."""
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1], results=True)
    return list(steps.values()), write_run_outputs(steps, work, scenario, tmp_path_factory.mktemp(f"{alt}_out"), write_methods=write_methods)


def _cells(folder, name: str) -> dict[str, dict]:
    """``{column: {row: value}}`` of the table *name*; labels of one level as they are, of more as a tuple.  The rows are the steps, or
    the period."""
    table: ResultTable = read_lean_parquet(folder / f"{name}.parquet").without_first_level()
    rows = [row[-1] for row in table.rows.rows()]
    return {column[0] if len(column) == 1 else column: dict(zip(rows, table.values[f"c{i}"].to_list(), strict=True))
            for i, column in enumerate(table.columns.rows())}


def _of(folder, name: str, parameter: str) -> dict[str, list]:
    """``{connection: values}`` of one parameter."""
    return {line: list(values.values()) for (line, what), values in _cells(folder, name).items() if what == parameter}


def _near(expected: dict[str, list], **kwargs) -> dict:
    return {k: pytest.approx(v, abs=1e-4, **kwargs) for k, v in expected.items()}


def _overloaded(ratio=None, **kwargs) -> tuple[list, list]:
    extra = [["group", "net", "penalty_n_1_overload", b64(1000.0)], *kwargs.pop("extra", ())]
    return triangle(150.0, ratio=by_index("time", FIRST_OVER) if ratio is None else ratio, units={"gA": 20.0}, extra=extra, **kwargs)


@pytest.mark.parametrize("ratio, flow, loading", [(1.0, 100.0, 1.0), pytest.param(1.2, 120.0, 1.0, marks=pytest.mark.release_only), (2.0, 150.0, 0.75)])
def test_triangle(tmp_path_factory, ratio, flow, loading) -> None:
    [step], folder = _run(tmp_path_factory, f"n1r_tri_{ratio}", triangle(ratio=ratio))
    lines = ("ab", "ac", "cb")
    for parameter, value in (("loading", loading), ("rating_after", 100.0 * ratio), ("overload", 0.0)):
        assert _of(folder, "n_1_loading_dt_e", parameter) == _near({line: [value] * 2 for line in lines}), parameter
    # Every line is named after its nodes in the direction of the power.
    assert _of(folder, "n_1_loading_dt_e", "flow_after") == _near({"ab": [flow] * 2, "ac": [flow] * 2, "cb": [flow] * 2})
    # Every line is exactly full at ratio 1 and 1.2: no overload, so no outage that causes one.
    assert _of(folder, "n_1_worst_outage_dt_e", "outage") == {"ab": ["ac"] * 2, "ac": ["ab"] * 2, "cb": ["ab"] * 2}
    assert _of(folder, "n_1_worst_outage_dt_e", "overload_outage") == {line: [None] * 2 for line in lines}
    assert _of(folder, "n_1_loading_d_e", "overload_hours") == {line: [0.0] for line in lines}
    assert _of(folder, "n_1_loading_d_e", "loading_max") == _near({line: [loading] for line in lines})
    assert _of(folder, "n_1_loading_d_e", "overload_energy") == {line: [0.0] for line in lines}
    if ratio == 2.0:
        assert cstr_over(build(step.flex_data), "n_1_rating_forward") is None
    assert not (folder / "n_1_lost_dt_e.parquet").exists()


def test_double_line(tmp_path_factory) -> None:
    _, folder = _run(tmp_path_factory, "n1r_dbl", double_line(fails=ONE_CIRCUIT))
    assert _of(folder, "n_1_loading_dt_e", "loading") == _near({"D": [1.0] * 2, "E": [1.0] * 2})
    assert _of(folder, "n_1_loading_dt_e", "rating_after") == _near({"D": [100.0] * 2, "E": [100.0] * 2})
    assert _of(folder, "n_1_worst_outage_d_e", "outage") == {"D": ["D"], "E": ["D"]}
    assert _of(folder, "n_1_worst_outage_d_e", "outage_kind") == {"D": ["circuit"], "E": ["circuit"]}


def test_double_line_that_fails_whole(tmp_path_factory) -> None:
    _, folder = _run(tmp_path_factory, "n1r_dbl_both", double_line())
    assert _of(folder, "n_1_loading_dt_e", "loading") == _near({"D": [0.5] * 2, "E": [1.0] * 2})
    assert _of(folder, "n_1_worst_outage_d_e", "outage") == {"D": ["D"], "E": ["D__all_circuits"]}
    assert _of(folder, "n_1_worst_outage_d_e", "outage_kind") == {"D": ["circuit"], "E": ["all_circuits"]}


def test_a_line_that_is_the_only_path_loses_its_flow(tmp_path_factory) -> None:
    """One line A-B, demand 80 at B: its outage loses the 80 MW, in both hours.  No outage leaves a line to look at."""
    _, folder = _run(tmp_path_factory, "n1r_bridge", dc_model({"ab": ("A", "B", {"existing": 100.0, "reactance": 0.1})}, 80.0))
    assert _cells(folder, "n_1_lost_dt_e") == {"ab": dict.fromkeys(STEPS, pytest.approx(80.0, abs=1e-5))}
    assert _cells(folder, "n_1_lost_d_e") == {"ab": {"p2020": pytest.approx(80.0, abs=1e-5)}}       # the largest, not 160
    assert not (folder / "n_1_loading_dt_e.parquet").exists()


@pytest.mark.parametrize("fails, name, mw", [pytest.param(ONE_CIRCUIT, "link", 20.0, marks=pytest.mark.release_only), ({}, "link__all_circuits", 40.0)], ids=["one_pole", "both"])
def test_a_link_that_is_the_only_path_loses_the_power_of_its_failed_poles(tmp_path_factory, fails, name, mw) -> None:
    """A-C and B-D, joined by an ``is_DC`` link A-B of 2 poles of 30 MW, demand 40 at B: one pole loses 20 MW, both 40."""
    line = {"existing": 100.0, "reactance": 0.1}
    link = {"is_DC": "yes", "existing": 2.0, "virtual_unitsize": 30.0, **fails}
    _, folder = _run(tmp_path_factory, f"n1r_{name}", dc_model(
        {"ac": ("A", "C", line), "bd": ("B", "D", line), "link": ("A", "B", link)}, 40.0, units={"gA": 20.0},
        entities=[["group__connection", ["net", "link"], None]]))
    assert _cells(folder, "n_1_lost_d_e") == {name: {"p2020": pytest.approx(mw, abs=1e-5)}}


def test_a_line_that_no_outage_changes(tmp_path_factory) -> None:
    """The triangle with a line cd to 30 MW of demand at D (100 MW).  An outage of the triangle leaves cd at its 30 MW, the first by
    name is ab; the outage of cd splits the network and loses 30 MW."""
    ents, vals = triangle(ratio=2.0, extra=[["node", "D", "inflow", b64(-30.0)], ["node", "D", "node_type", b64("balance")],
                                            ["connection", "cd", "existing", b64(100.0)], ["connection", "cd", "reactance", b64(0.1)]])
    ents += [["node", "D", None], ["group__node", ["net", "D"], None], ["connection", "cd", None],
             ["connection__node__node", ["cd", "C", "D"], None]]
    _, folder = _run(tmp_path_factory, "n1r_spur", (ents, vals))
    assert _of(folder, "n_1_loading_dt_e", "loading")["cd"] == pytest.approx([0.3, 0.3], abs=1e-6)
    assert _of(folder, "n_1_worst_outage_dt_e", "outage")["cd"] == ["ab"] * 2
    assert _of(folder, "n_1_loading_dt_e", "flow_after")["cd"] == pytest.approx([30.0, 30.0], abs=1e-4)
    assert _cells(folder, "n_1_lost_dt_e") == {"cd": dict.fromkeys(STEPS, pytest.approx(30.0, abs=1e-4))}


def test_overload(tmp_path_factory, coded_log) -> None:
    _, folder = _run(tmp_path_factory, "n1r_over", _overloaded(), write_methods=("parquet", "csv"))
    lines = ("ab", "ac", "cb")
    assert _of(folder, "n_1_loading_dt_e", "loading") == _near({line: [150.0 / 140.0, 1.5] for line in lines})
    assert _of(folder, "n_1_loading_dt_e", "overload") == _near({line: [10.0, 50.0] for line in lines})
    assert _of(folder, "n_1_loading_d_e", "loading_max") == _near({line: [1.5] for line in lines})
    assert _of(folder, "n_1_loading_d_e", "overload_hours") == _near({line: [2 * HOURS] for line in lines})
    assert _of(folder, "n_1_loading_d_e", "overload_energy") == {line: pytest.approx([60.0 * HOURS], rel=1e-6) for line in lines}
    assert _of(folder, "n_1_worst_outage_d_e", "time") == {line: ["t0002"] for line in lines}
    units = {tuple(k) if isinstance(k, (list, tuple)) else k: v["unit"]
             for k, v in read_lean_parquet_column_meta(folder / "n_1_loading_dt_e.parquet").items()}
    assert {unit for column, unit in units.items() if "'loading'" in str(column)} == {"-"}
    assert {unit for column, unit in units.items() if "'overload'" in str(column)} == {"MW"}
    [csv] = (folder.parent.parent / "output_csv" / folder.name).glob("n_1_worst_outage_d_e*.csv")
    assert "ac,line,t0002,ac,line,t0002" in csv.read_text(encoding="utf-8")
    [line] = [x for x in coded_log().splitlines() if "is not N-1 secure" in x]
    assert f"solve '{SOLVE}' is not N-1 secure: 3 lines, 2 steps, worst 50 MW on ab after ac" in line


def test_the_largest_overload_can_be_of_another_outage_than_the_largest_loading(tmp_path_factory, coded_log) -> None:
    """D (2 circuits of 100 MW, reactance 0.1) beside E (400 MW, 0.1/0.45), demand 285 at B, gA alone.  One circuit of D out: susceptances
    5 and 4.5 (per 0.1), so D carries 285 x 5/9.5 = 150 on 100: loading 1.5, 50 MW over.  E out: D carries 285 on 200: loading 1.425,
    85 MW over.  E carries 285 x 4.5/9.5 = 135 of 400 after the circuit of D."""
    lines = {"D": ("A", "B", {"existing": 2.0, "virtual_unitsize": 100.0, "reactance": 0.1, **ONE_CIRCUIT}),
             "E": ("A", "B", {"existing": 400.0, "reactance": 0.1 / 0.45})}
    _, folder = _run(tmp_path_factory, "n1r_two_worst", dc_model(lines, 285.0, units={"gA": 20.0},
                                                                 extra=[["group", "net", "penalty_n_1_overload", b64(1000.0)]]))
    for parameter, d, e in (("loading", 1.5, 135.0 / 400.0), ("flow_after", 150.0, 135.0), ("rating_after", 100.0, 400.0), ("overload", 85.0, 0.0)):
        assert _of(folder, "n_1_loading_dt_e", parameter) == _near({"D": [d] * 2, "E": [e] * 2}), parameter
    assert _of(folder, "n_1_worst_outage_dt_e", "outage") == {"D": ["D"] * 2, "E": ["D"] * 2}
    assert _of(folder, "n_1_worst_outage_dt_e", "overload_outage") == {"D": ["E"] * 2, "E": [None] * 2}
    period = {what: value for (line, what), values in _cells(folder, "n_1_worst_outage_d_e").items() if line == "D" for value in values.values()}
    assert period == {"outage": "D", "outage_kind": "circuit", "time": "t0001",
                      "overload_outage": "E", "overload_outage_kind": "line", "overload_time": "t0001"}
    assert _of(folder, "n_1_loading_d_e", "overload_hours") == _near({"D": [2 * HOURS], "E": [0.0]})
    assert _of(folder, "n_1_loading_d_e", "overload_energy")["D"] == pytest.approx([85.0 * 2 * HOURS], rel=1e-6)
    [line] = [x for x in coded_log().splitlines() if "is not N-1 secure" in x]
    assert "1 lines, 2 steps, worst 85 MW on D after E" in line


def test_the_costs_with_an_overload_add_up_to_the_objective(tmp_path_factory) -> None:
    """The model of the overload above.  gA: 150 MW x 20 CUR/MWh in both hours, 150 x 20 x 8760 = 26.28 MCUR a year.  Overload: 10 and
    50 MW on each of 3 lines x 1000 CUR/MWh = 30 000 and 150 000 CUR in the hours, 180 000 x 4380 = 788.4 MCUR a year, a third on each
    line.  One year without discounting: their sum is the objective."""
    [step], folder = _run(tmp_path_factory, "n1r_over", _overloaded(), write_methods=("parquet", "csv"))
    assert _cells(folder, "costs_dt_p")["N-1 overload penalty"] == pytest.approx(dict(zip(STEPS, (30e3, 150e3))), rel=1e-6)
    costs = {column: value["p2020"] for column, value in _cells(folder, "annualized_costs_d_p").items() if value["p2020"]}
    assert costs == {"other operational": pytest.approx(26.28, rel=1e-6), "N-1 overload penalty": pytest.approx(788.4, rel=1e-6)}
    by_line = read_lean_parquet(folder / "cost_connection_annualized_d_ec.parquet").without_first_level()
    place = by_line.columns["category"].to_list().index("N-1 overload penalty")
    found = dict(zip(by_line.rows["connection"].to_list(), by_line.values[f"c{place}"].to_list(), strict=True))
    assert {line: value for line, value in found.items() if value} == dict.fromkeys(("ab", "ac", "cb"), pytest.approx(262.8, rel=1e-6))
    discounted = read_lean_parquet(folder / "costs_discounted_d_p.parquet")
    assert sum(discounted.values[c].sum() for c in discounted.values.columns) == pytest.approx(step.solution.obj / 1e6, rel=1e-9)
    # A run without an overload has no such line.
    _, secure = _run(tmp_path_factory, "n1r_tri_1.0", triangle(ratio=1.0))
    assert "N-1 overload penalty" not in _cells(secure, "costs_dt_p")


def test_rolls_are_one_solve(tmp_path_factory, coded_log) -> None:
    """Each hour from its own roll: the table and the one line of the run log are those of the single solve."""
    steps, folder = _run(tmp_path_factory, "n1r_rolls", _overloaded(extra=ROLLING))
    assert len(steps) == 2
    assert _of(folder, "n_1_loading_dt_e", "overload") == _near({line: [10.0, 50.0] for line in ("ab", "ac", "cb")})
    assert _of(folder, "n_1_loading_d_e", "overload_energy")["ab"] == pytest.approx([60.0 * HOURS], rel=1e-6)
    assert _of(folder, "n_1_worst_outage_d_e", "time")["ab"] == ["t0002"]
    [line] = [x for x in coded_log().splitlines() if "is not N-1 secure" in x]
    assert f"solve '{SOLVE}' is not N-1 secure: 3 lines, 2 steps, worst 50 MW on ab after ac" in line


def test_a_coarse_line(tmp_path_factory) -> None:
    """All nodes balance over both hours together: one flow, and the mean rating of 120 in both hours, 30 MW over in each."""
    _, folder = _run(tmp_path_factory, "n1r_coarse", _overloaded(extra=[["group", "net", "new_stepduration", b64(2.0)]]))
    lines = ("ab", "ac", "cb")
    assert _of(folder, "n_1_loading_dt_e", "loading") == _near({line: [1.25] * 2 for line in lines})
    assert _of(folder, "n_1_loading_dt_e", "rating_after") == _near({line: [120.0] * 2 for line in lines})
    assert _of(folder, "n_1_loading_dt_e", "overload") == _near({line: [30.0] * 2 for line in lines})


def test_the_overload_of_a_coarse_line_in_each_step(tmp_path_factory) -> None:
    """Demand 100 at B over ab (70 MW) and ac-cb, which balance over both hours, and ad-db, which does not.  Susceptances of the three
    paths 10, 5 and 1.25: with ac (or cb) out ab carries 100 x 10/11.25 = 88.89, 18.89 over, in both hours.  The model has one row
    for the mean of the two hours, so it is free to price 37.78 in one of them."""
    big = {"existing": 100.0, "reactance": 0.1}
    lines = {"ab": ("A", "B", {"existing": 70.0, "reactance": 0.1}), "ac": ("A", "C", big), "cb": ("C", "B", big),
             "ad": ("A", "D", {**big, "reactance": 0.4}), "db": ("D", "B", {**big, "reactance": 0.4})}
    _, folder = _run(tmp_path_factory, "n1r_part_coarse", dc_model(
        lines, 100.0, units={"gA": 20.0},
        extra=[["group", "coarse", "new_stepduration", b64(2.0)], ["group", "net", "penalty_n_1_overload", b64(1000.0)]],
        entities=[["group", "coarse", None]] + [["group__node", ["coarse", n], None] for n in "ABC"]))
    over = 100.0 * 10.0 / 11.25 - 70.0
    assert _of(folder, "n_1_loading_dt_e", "overload")["ab"] == pytest.approx([over] * 2, abs=1e-4)
    assert _of(folder, "n_1_worst_outage_dt_e", "overload_outage")["ab"] == ["ac"] * 2
    assert _of(folder, "n_1_loading_d_e", "overload_hours")["ab"] == [2 * HOURS]
    assert _of(folder, "n_1_loading_d_e", "overload_energy")["ab"] == pytest.approx([over * 2 * HOURS], rel=1e-6)


def test_coarse_steps_of_two_lengths(tmp_path_factory) -> None:
    """Demand 100 at B over ab and ab2 (60 MW each), whose nodes balance over 4 hours, and ac-cb, where C balances over 2.  Susceptances 10,
    10 and 5: with ab2 out ab carries 100 x 10/15 = 66.67, 6.67 over, and with ab out ab2 does.  4 hours stand for the year.  The rows of
    ab have steps of 4 hours (ab2 out) and of 2 hours (ac out)."""
    small, big = {"existing": 60.0, "reactance": 0.1}, {"existing": 100.0, "reactance": 0.1}
    ents, vals = dc_model({"ab": ("A", "B", small), "ab2": ("A", "B", small), "ac": ("A", "C", big), "cb": ("C", "B", big)}, 100.0, units={"gA": 20.0},
                          extra=[["group", "four", "new_stepduration", b64(4.0)], ["group", "two", "new_stepduration", b64(2.0)],
                                 ["group", "net", "penalty_n_1_overload", b64(1000.0)]],
                          entities=[["group", "four", None], ["group", "two", None], ["group__node", ["four", "A"], None],
                                    ["group__node", ["four", "B"], None], ["group__node", ["two", "C"], None]])
    vals = [[*v[:3], by_index("period", {"t0001": 4.0})] if v[2] == "timeset_duration" else v for v in vals]
    [step], folder = _run(tmp_path_factory, "n1r_two_lengths", (ents, vals))
    over = 100.0 * 10.0 / 15.0 - 60.0
    assert _of(folder, "n_1_loading_dt_e", "overload") == _near({"ab": [over] * 4, "ab2": [over] * 4, "ac": [0.0] * 4, "cb": [0.0] * 4})
    assert _of(folder, "n_1_loading_d_e", "overload_energy")["ab"] == pytest.approx([over * 8760.0], rel=1e-6)
    # 100 MW x 20 CUR/MWh and the overload of two lines at 1000, in MCUR a year.
    assert step.solution.obj / 1e6 == pytest.approx((2000.0 + 2.0 * over * 1000.0) * 8760.0 / 1e6, rel=1e-6)


@pytest.mark.parametrize("link, loading", [({"existing": 0.0}, None),
                                           ({"existing": 50.0, "availability": by_index("time", dict(zip(STEPS, (0.0, 1.0))))}, [None, 0.5])])
def test_a_link_out_of_service_is_no_outage(tmp_path_factory, link, loading) -> None:
    """Demand 100 at B over the line ab (200 MW) and an ``is_DC`` link k beside it; bc leads to a node without demand.  The outages of ab and bc
    split the network of the lines, so k is the only one that is checked, and ab carries all 100 after it: 0.5.  Not where k has no
    capacity or is out of service: there no outage is left to look at."""
    lines = {"ab": ("A", "B", {"existing": 200.0, "reactance": 0.1}), "bc": ("B", "C", {"existing": 50.0, "reactance": 0.1}),
             "k": ("A", "B", {"is_DC": "yes", **link})}
    [step], folder = _run(tmp_path_factory, f"n1r_link_{'none' if loading is None else 'steps'}", dc_model(
        lines, 100.0, units={"gA": 20.0}, entities=[["group__connection", ["net", c], None] for c in lines]))
    assert set(step.flex_data.n_1_outage["o"].to_list()) == ({"ab", "bc"} if loading is None else {"ab", "bc", "k"})
    if loading is None:
        assert not (folder / "n_1_loading_dt_e.parquet").exists()
    else:
        assert _of(folder, "n_1_loading_dt_e", "loading")["ab"] == [None, pytest.approx(0.5, abs=1e-6)]
        assert _of(folder, "n_1_worst_outage_dt_e", "outage")["ab"] == [None, "k"]
    assert _cells(folder, "n_1_lost_dt_e")["ab"]["t0001"] == pytest.approx(100.0, abs=1e-4)


def test_the_names_of_the_outages_in_a_workbook_and_a_database(tmp_path_factory) -> None:
    """gA alone, demand 150, ratings after an outage 200 in the first hour and 100 in the second: an overload, and the name of its outage,
    only in the second; its cell in the first hour is empty in a workbook and has no key in the map of a results
    database, which has the loadings too: 150 of 200 MW, then 150 of 100."""
    import openpyxl

    from flextool.update_flextool.db_handle import open_database_mapping

    model = _overloaded(ratio=by_index("time", dict(zip(STEPS, (2.0, 1.0)))))
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt="n1r_names", base_chain=["init"], entities=model[0], values=model[1], results=True)
    out = tmp_path_factory.mktemp("n1r_names_out")
    url = "sqlite:///" + (out / "results.sqlite").as_posix()
    write_run_outputs(steps, work, scenario, out, write_methods=("parquet", "excel", "spinedb"), results_db_url=url)

    [path] = out.rglob("*.xlsx")
    book = openpyxl.load_workbook(path)
    by_step, by_period = ([[cell.value for cell in row] for row in book[name].iter_rows()] for name in ("n_1_worst_outage_dt_e", "n_1_worst_outage_d_e"))
    book.close()
    assert by_step[0] == [None, "connection", "ab", None, "ac", None, "cb", None]
    assert by_step[1] == [None, "parameter", *["outage", "overload_outage"] * 3]
    assert by_step[-2:] == [["p2020", "t0001", "ac", None, "ab", None, "ab", None], [None, "t0002", "ac", "ac", "ab", "ab", "ab", "ab"]]
    names = ["outage", "outage_kind", "time", "overload_outage", "overload_outage_kind", "overload_time"]
    assert by_period[1] == ["parameter", *names * 3]
    assert by_period[-1] == ["p2020", *["ac", "line", "t0002"] * 2, *["ab", "line", "t0002"] * 4]

    def plain(value):
        return {str(i): plain(v) for i, v in zip(value.indexes, value.values)} if hasattr(value, "indexes") else value

    with open_database_mapping(url) as db:
        held = {(pv["entity_byname"][0], pv["parameter_definition_name"]): plain(pv["parsed_value"])
                for pv in db.find_parameter_values(entity_class_name="connection") if pv["parameter_definition_name"].startswith("n_1_")}
        assert not [pv for pv in db.find_parameter_values(entity_class_name="model") if pv["parameter_definition_name"].startswith("n_1_")]
    assert held.keys() == {(line, f"n_1_{what}{step}") for line in ("ab", "ac", "cb") for what in ("loading", "worst_outage") for step in ("", "_t")}
    assert held["ab", "n_1_worst_outage_t"] == {"outage": {SOLVE: {"p2020": {"t0001": "ac", "t0002": "ac"}}},
                                               "overload_outage": {SOLVE: {"p2020": {"t0002": "ac"}}}}
    flows = {"loading": (0.75, 1.5), "flow_after": (150.0, 150.0), "rating_after": (200.0, 100.0), "overload": (0.0, 50.0)}
    assert held["ab", "n_1_loading_t"] == {name: {SOLVE: {"p2020": {t: pytest.approx(v, abs=1e-4) for t, v in zip(STEPS, values)}}} for name, values in flows.items()}
    # 50 MW in one of the two hours of the period, which stand for the year.
    assert held["ab", "n_1_loading"] == {name: {SOLVE: {"p2020": pytest.approx(value, rel=1e-6)}}
                                         for name, value in (("loading_max", 1.5), ("overload_hours", 4380.0), ("overload_energy", 219000.0))}
    assert held["cb", "n_1_worst_outage"] == {name: {SOLVE: {"p2020": value}} for name, value in zip(names, ("ab", "line", "t0002") * 2)}


@pytest.mark.parametrize("left_out", ["n_1", pytest.param("dc_power_flow", marks=pytest.mark.release_only)])
def test_a_solve_without_n_1_has_empty_cells(tmp_path_factory, left_out) -> None:
    """s1 (p2020) leaves N-1 security out, s2 (p2025) has it: no number in p2020, not 0."""
    extra = [["model", "flexTool", "solves", names(["s1", "s2"])], ["solve", "s1", "reduce_network_detail_method", b64(left_out)]]
    for solve, period in (("s1", "p2020"), ("s2", "p2025")):
        extra += [["solve", solve, "period_timeset", by_index("period", {period: "2day"})], ["solve", solve, "solve_mode", b64("single_solve")],
                  ["solve", solve, "years_represented", by_index("period", {period: 5.0})], ["solve", solve, "realized_periods", names([period])]]
    _, folder = _run(tmp_path_factory, f"n1r_left_{left_out}", triangle(extra=extra, entities=[["solve", "s1", None], ["solve", "s2", None]]))
    assert _of(folder, "n_1_loading_d_e", "loading_max")["ab"] == [None, pytest.approx(1.0, abs=1e-6)]
    assert _of(folder, "n_1_worst_outage_d_e", "outage")["ab"] == [None, "ac"]
    table = read_lean_parquet(folder / "n_1_worst_outage_dt_e.parquet")
    assert table.rows["period"].to_list() == ["p2020"] * 2 + ["p2025"] * 2
    assert table.values["c0"].to_list() == [None, None, "ac", "ac"]


def test_a_line_without_rating_has_an_overload_but_no_loading() -> None:
    """Rating 0 in the first step, with 5 MW after outage x; 40 of 50 MW after y in the second, 40 of 100 after x in the third.  The model
    priced 5 MW, and 2 MW of the other direction."""
    from flextool.process_outputs.out_n_1_security import _with_loading, by_period

    report = pl.DataFrame({"period": ["d"] * 3, "time": ["a", "b", "c"], "connection": ["l"] * 3, "flow_after": [5.0, -40.0, 40.0],
                           "rating_after": [0.0, 50.0, 100.0], "outage": ["x", "y", "x"], "outage_kind": ["line"] * 3,
                           "overload": [5.0, 0.0, 0.0], "overload_outage": ["x", None, None], "overload_outage_kind": ["line", None, None],
                           "priced": [7.0, 0.0, 0.0], "hours": [2.0, 1.0, 1.0]})
    rows = _with_loading(report)
    assert rows["loading"].to_list() == [None, 0.8, 0.4]
    half = ResultTable.total(pl.DataFrame({"period": ["d"]}), pl.Series([0.5]))
    assert by_period(rows, half).rows() == [("d", "l", 0.8, 4.0, 28.0, "y", "line", "b", "x", "line", "a")]
    assert by_period(rows.head(1), half).rows() == [("d", "l", None, 4.0, 28.0, "x", "line", "a", "x", "line", "a")]
    assert by_period(rows.tail(1), half).rows() == [("d", "l", 0.4, 0.0, 0.0, "x", "line", "c", None, None, None)]
