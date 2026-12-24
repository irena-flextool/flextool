"""``tools/plot_snapshot.py`` as a gate: the ordering rule on small hand-made tables, the form of a plan, and a
snapshot of two fixtures that compares clean unchanged and fails on one changed plan value or pixel.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

from plot_snapshot_parts import classify, images, order_check, plan_form, plan_reader  # noqa: E402
from plot_snapshot_parts.fixtures import relabel  # noqa: E402
from plot_snapshot_parts.order_check import CATEGORY, ENTITY, SCENARIO, TIME, PlotRule, ResultTable  # noqa: E402

# Two periods, p2 before p10 in the timeline (p10 before p2 as text); p2 has the steps t9, t10 and p10 the steps t10,
# t11, t1: no single order of the steps, only one per period.
STEPS = [("p2", "t9"), ("p2", "t10"), ("p10", "t10"), ("p10", "t11"), ("p10", "t1")]
TABLE = ResultTable(["period", "time"], STEPS, ["unit", "kind"],
                    [("u10", "starts"), ("U3", "starts"), ("u2", "co2"), ("coal", "co2")])
CLASSES = {"period": TIME, "time": TIME, "unit": ENTITY, "kind": CATEGORY, "scenario": SCENARIO}


def _order(labels, *levels, listed=(), rule=None):
    labels = [t if isinstance(t, tuple) else (t,) for t in labels]
    return order_check.expected_order(rule or PlotRule([TABLE], CLASSES), labels, list(levels), list(listed))


def test_entities_are_ordered_without_case_and_by_number():
    # digits count as numbers (2 < 10) and U is u: u2, U3, u10; as text it would be U3, u10, u2
    assert _order(["coal", "u2", "U3", "u10"], "unit") is None
    assert _order(["U3", "coal", "u10", "u2"], "unit") == [("coal",), ("u2",), ("U3",), ("u10",)]
    # labels that differ in case only: by code point, C (67) before c (99)
    assert _order(["b", "Coal", "coal"], "unit") is None
    assert _order(["b", "coal", "Coal"], "unit") == [("b",), ("Coal",), ("coal",)]


def test_time_is_in_the_order_of_the_result_table():
    assert _order(["p2", "p10"], "period") is None
    assert _order(["p10", "p2"], "period") == [("p2",), ("p10",)]
    assert _order(STEPS, "period", "time") is None
    assert _order(sorted(STEPS), "period", "time") == STEPS


def test_steps_without_their_period_keep_the_order_of_each_period():
    # t9 < t10 in p2 and t10 < t11 < t1 in p10; t9 and t1 share no period, so nothing orders them
    assert _order(["t9", "t10", "t11", "t1"], "time") is None
    assert _order(["t1", "t10", "t11", "t9"], "time") is not None
    # the row before a timeline break is repeated for the gap
    assert _order(["t9", "t9", "t9", "t10"], "time") is None


def _merged_rule(*scenarios: list) -> PlotRule:
    """The rule of a plot of several scenarios, each given by its rows: steps, or ``(period, step)`` pairs."""
    levels = ["time"] if isinstance(scenarios[0][0], str) else ["period", "time"]
    return PlotRule([ResultTable(levels, [r if isinstance(r, tuple) else (r,) for r in rows], ["unit"], [("u",)])
                     for rows in scenarios], CLASSES)


@pytest.mark.parametrize(("scenarios", "right", "wrong"), [
    # t2 is in B only and stands between t1 and t3 there; after t3 it would be as first seen
    ((["t1", "t3"], ["t1", "t2", "t3"]), [["t1", "t2", "t3"]], [["t1", "t3", "t2"], ["t2", "t1", "t3"]]),
    # t1 and t2 come before t10 in one scenario each; nothing orders them, t1 is seen first
    ((["t1", "t10"], ["t2", "t10"]), [["t1", "t2", "t10"]], [["t2", "t1", "t10"], ["t1", "t10", "t2"]]),
    # no common step: as first seen, not by text or number
    ((["t9", "t11"], ["t1", "t10"]), [["t9", "t11", "t1", "t10"]], [["t1", "t9", "t10", "t11"], ["t1", "t10", "t9", "t11"]]),
    # an order over a chain: t1 < t2 in A, t2 < t3 in B, so t3 (seen first, in C) comes last
    ((["t3"], ["t1", "t2"], ["t2", "t3"]), [["t1", "t2", "t3"]], [["t3", "t1", "t2"]]),
    # b and c in opposite orders: as first seen, between a and d, which nothing contradicts
    ((["a", "b", "c"], ["c", "b", "d"]), [["a", "b", "c", "d"]], [["a", "c", "b", "d"], ["b", "c", "a", "d"]]),
])
def test_steps_of_compared_scenarios_are_merged(scenarios, right, wrong):
    rule = _merged_rule(*scenarios)
    for drawn in right:
        assert _order(drawn, "time", rule=rule) is None
    for drawn in wrong:
        assert _order(drawn, "time", rule=rule) == [(t,) for t in right[0]]


def test_merged_periods_stay_in_one_piece():
    # A has no (p2, t2) and B no p10; the step of B goes into p2, before p10
    rule = _merged_rule([("p2", "t1"), ("p10", "t1")], [("p2", "t1"), ("p2", "t2")])
    assert _order([("p2", "t1"), ("p2", "t2"), ("p10", "t1")], "period", "time", rule=rule) is None
    assert _order([("p2", "t1"), ("p10", "t1"), ("p2", "t2")], "period", "time", rule=rule) is not None


def test_periods_keep_the_order_of_every_entity():
    # u1 has no p5; as first seen the periods would be p1, p10, p5, which u2 contradicts
    table = ResultTable(["unit", "period"], [("u1", "p1"), ("u1", "p10"), ("u2", "p1"), ("u2", "p5"), ("u2", "p10")],
                        ["kind"], [("x",)])
    rule = PlotRule([table], CLASSES)
    assert _order(["p1", "p5", "p10"], "period", rule=rule) is None
    assert _order(["p1", "p10", "p5"], "period", rule=rule) == [("p1",), ("p5",), ("p10",)]


def test_categories_keep_the_order_of_the_table():
    assert _order(["starts", "co2"], "kind") is None
    assert _order(["co2", "starts"], "kind") == [("starts",), ("co2",)]


def test_listed_labels_come_first_and_the_rule_orders_the_rest():
    assert _order(["u10", "coal", "u2"], "unit", listed=["u10"]) is None
    assert _order(["coal", "u10", "u2"], "unit", listed=["u10"]) == [("u10",), ("coal",), ("u2",)]
    rule = PlotRule([TABLE], CLASSES, settings={"scenario": ["wind"]}, listed=lambda item: {"U3": 0}.get(item[0]))
    assert _order(["wind", "a2", "a10"], "scenario", rule=rule) is None
    assert order_check.expected_items(rule, [("U3",), ("u2",), ("u10",)], ["unit"]) is None
    assert order_check.expected_items(rule, [("u2",), ("U3",), ("u10",)], ["unit"]) == [("U3",), ("u2",), ("u10",)]


def test_levels_are_ordered_one_within_the_other():
    assert _order([("u2", "starts"), ("u2", "co2"), ("u10", "starts")], "unit", "kind") is None
    # u2 is not in one piece
    assert _order([("u2", "starts"), ("u10", "starts"), ("u2", "co2")], "unit", "kind") == [
        ("u2", "starts"), ("u2", "co2"), ("u10", "starts")]


def test_labels_of_the_plot_settings_come_first_on_rows_groups_and_subplots():
    # the settings list U10 (found without regard to case) and coal; the others follow by the rule: u2, U3
    rule = PlotRule([TABLE], CLASSES, settings={"unit": ["U10", "coal"]})
    listed, by_rule = ["u10", "coal", "u2", "U3"], ["coal", "u2", "U3", "u10"]

    def findings(units: list[str]) -> set[str]:
        labels = [[u] for u in units]
        info = {"result_key": "k", "sub_config": "s", "chart_type": "bar", "title": "", "row_levels": ["unit"],
                "rows": None, "series_levels": ["unit"], "subplot_levels": ["unit"], "legend": [],
                "subplots": [{"title": u, "file": 0, "sub": [u], "rows": labels, "series": labels} for u in units],
                "meta": {"expand_axis_level_names": ["unit"]}}
        return {f["axis"] for f in order_check.check_plan(plan_form.PlanForm(info), rule)}
    assert findings(listed) == set()
    assert findings(by_rule) == {"rows", "groups", "subplots"}
    # subplot_order goes before the settings
    assert _order(["U3", "u10", "coal", "u2"], "unit", listed=["U3"], rule=rule) is None


def _plans(tmp_path: Path, frame: pd.DataFrame, setting: dict) -> plan_form.PlanForm:
    from flextool.plot_outputs.orchestrator import compute_all_plot_plans

    compute_all_plot_plans({"flow_dt_ee": frame}, {"flow_dt_ee": {"default": setting}}, tmp_path)
    (key, sub, plan), = plan_reader.read_plans(tmp_path / "plot_plans")
    return plan_reader.plan_form(key, sub, plan)


@pytest.fixture
def flows() -> pd.DataFrame:
    """Three steps of period p1; coal and wind into node west, coal into node east; wind is empty at t2."""
    rows = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2"), ("p1", "t3")], names=["period", "time"])
    columns = pd.MultiIndex.from_tuples([("wind", "west"), ("coal", "west"), ("coal", "east")], names=["unit", "node"])
    return pd.DataFrame([[1.0, 4.0, 7.0], [np.nan, 5.0, 8.0], [3.0, 6.0, 9.0]], index=rows, columns=columns)


def test_form_of_a_time_plan(tmp_path: Path, flows: pd.DataFrame):
    form = _plans(tmp_path, flows, {"map_dimensions_for_plots": ["dt_ee", "tt_lu"], "legend": "shared"})
    assert form.info["rows"] == [["p1", "t1"], ["p1", "t2"], ["p1", "t3"]]
    assert form.info["series_levels"] == ["unit"] and form.info["subplot_levels"] == ["node"]
    assert [(s["title"], s["series"]) for s in form.info["subplots"]] == [
        ("east", [["coal"]]), ("west", [["coal"], ["wind"]])]
    np.testing.assert_array_equal(form.values[0], [[7.0], [8.0], [9.0]])
    np.testing.assert_array_equal(form.values[1], [[4.0, 1.0], [5.0, np.nan], [6.0, 3.0]])    # empty stays empty


def test_one_changed_value_label_or_empty_cell_is_a_difference(tmp_path: Path, flows: pd.DataFrame):
    form = _plans(tmp_path, flows, {"map_dimensions_for_plots": ["dt_ee", "tt_lu"], "legend": "shared"})
    plan_form.save_form(form, tmp_path, "x")

    def changed(change) -> list[str]:
        other = plan_form.load_form(tmp_path, "x")
        change(other)
        return plan_form.diff_forms(form, other)

    assert changed(lambda f: None) == []
    assert changed(lambda f: f.values[1].__setitem__((2, 1), 3.0 * (1 + 1e-13))) == []      # within rtol 1e-12
    assert len(changed(lambda f: f.values[1].__setitem__((2, 1), 3.0 * (1 + 1e-11)))) == 1
    assert len(changed(lambda f: f.values[1].__setitem__((1, 1), 0.0))) == 1                # empty is not 0
    assert len(changed(lambda f: f.info["rows"][0].__setitem__(1, "t01"))) == 1


def test_the_label_that_colours_a_subplot_is_compared(tmp_path: Path, flows: pd.DataFrame):
    """One file per unit, its bars in the unit's colour: the file of coal is coloured by coal.  A form without the label (of an
    earlier tool) gets it from the title of its file."""
    from flextool.plot_outputs.plan import compute_member_plans
    from flextool.plot_outputs.config import PlotConfig

    bars = flows.groupby(level="period").sum()
    coal, _wind = compute_member_plans(bars, PlotConfig(map_dimensions_for_plots=["d_ee", "b_fe"], color_entity_class="unit"),
                                       "Flows")
    form = plan_reader.plan_form("flow_d_ee", "default", coal)
    assert [sub["color_label"] for sub in form.info["subplots"]] == ["coal"]
    assert plan_form.color_label(form.info, 0) == "coal"
    plan_form.save_form(form, tmp_path, "x")
    path = tmp_path / "x.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"color_label": "coal"', '"color_label": "wind"'), encoding="utf-8")
    other = plan_form.load_form(tmp_path, "x")
    assert len(plan_form.diff_forms(form, other)) == len(classify.form_content(form, other)) == 1
    stored = json.loads(path.read_text(encoding="utf-8"))
    del stored["subplots"][0]["color_label"]
    path.write_text(json.dumps(stored), encoding="utf-8")
    assert plan_form.diff_forms(form, plan_form.load_form(tmp_path, "x")) == []


def test_infinite_values_and_number_types_are_exact(tmp_path: Path, flows: pd.DataFrame):
    inf, nan = np.inf, np.nan
    a = np.array([[inf, -inf, nan, 5.0, inf, inf, inf]])
    b = np.array([[inf, -inf, nan, inf, 5.0, -inf, nan]])
    assert plan_form.diff_values(a, b).tolist() == [[0, 3], [0, 4], [0, 5], [0, 6]]
    assert [plan_form.close(x, y) for x, y in zip(a[0], b[0], strict=True)] == [True] * 3 + [False] * 4
    assert plan_form.diff_tree({"n": 3}, {"n": 3.0}) == ["n: 3 != 3.0"]
    assert plan_form.diff_tree({"n": True}, {"n": 1}) == ["n: True != 1"]
    assert plan_form.diff_tree({"n": 3}, {"n": 3}) == [] == plan_form.diff_tree({"n": 3.0}, {"n": 3.0 * (1 + 1e-15)})


def test_an_order_hides_no_other_difference(tmp_path: Path, flows: pd.DataFrame):
    """The subplots, series and legend turned round are an order; anything else is told beside it."""
    form = _plans(tmp_path, flows, {"map_dimensions_for_plots": ["dt_ee", "tt_lu"], "legend": "shared"})
    plan_form.save_form(form, tmp_path, "x")
    assert form_axes(form, lambda f: None, tmp_path) == {}

    def turned(change=lambda f: None):
        def turn(f):
            f.info["subplots"].reverse()
            f.values.reverse()
            f.info["meta"]["subplot_y_ranges"].reverse()
            f.info["subplots"][0]["series"].reverse()
            f.values[0] = f.values[0][:, ::-1]
            f.info["legend"].reverse()
            change(f)
        return form_axes(form, turn, tmp_path)

    order = {"ORDER": ["subplots, series, legend; NOT in BASE's order findings: subplots, legend"]}
    assert turned() == order
    # coal had the first colour of the palette and wind the second; now each label keeps its place's colour
    palette = turned(lambda f: [x.__setitem__(1, y) for x, y in zip(
        f.info["legend"], [c for _, c in form.info["legend"]], strict=True)])
    assert palette.keys() == {"PALETTE", "ORDER"} and palette["ORDER"] == order["ORDER"]
    for change, text in (
            (lambda f: f.info["subplots"][0].__setitem__("title", "elsewhere"), "elsewhere"),
            (lambda f: f.info["subplots"][1].__setitem__("file", 1), "file of each subplot"),
            (lambda f: f.info["meta"].__setitem__("ylabel", "MW"), "meta.ylabel"),
            (lambda f: f.info["meta"]["subplot_y_ranges"][0].__setitem__(1, 99.0), "y range of subplot"),
            (lambda f: f.info["legend"][0].__setitem__(1, [0.0, 0.0, 0.0]), "legend colours"),
            (lambda f: f.values[0].__setitem__((0, 0), 99.0), "1 cells differ")):
        found = turned(change)
        assert "ORDER" in found and len(found["CONTENT"]) == 1 and text in found["CONTENT"][0], (text, found)


def form_axes(form, change, folder: Path) -> dict[str, list[str]]:
    """The kinds of difference of a changed copy of *form* (kept as ``x`` in *folder*), with a finding on series."""
    other = plan_form.load_form(folder, "x")
    change(other)
    return dict(classify.classify_forms(form, other, {"series"}, set()))


def _figure(subplots: list[str], colors=("#111111ff",), legend=("a", "b"), title="Flows (1/2)") -> dict:
    return {"title": title, "size": [6.0, 4.0], "subplots": [
        {"title": t, "xlabel": "", "ylabel": "MW" if i == 0 else "", "xlim": [0.0, 1.0], "ylim": [0.0, 1.0],
         "xticks": ["t1"], "yticks": ["0"], "legend": list(legend) if i == 0 else None, "shapes": 1,
         "colors": list(colors)} for i, t in enumerate(subplots)]}


def test_the_csvs_of_a_plot_are_compared_cell_by_cell_whatever_their_order():
    base = {"f_01.csv": b"subplot,period,u2,u10\nwest,p2,1,2\nwest,p10,3,\n", "f_02.csv": b"period,u2\np2,7\n"}
    figures = {"f_01.png": _figure(["west", "north"]), "f_02.png": _figure(["east"], title="Flows (2/2)")}

    def verdict(new: dict, new_figures=figures) -> str:
        return classify.classify_csvs([base, new], [figures, new_figures], 1, {})
    # rows and columns turned round, and the subplots in the other file
    moved = {"f_01.csv": b"period,u2\np2,7\n", "f_02.csv": b"subplot,period,u10,u2\nwest,p10,,3\nwest,p2,2,1\n"}
    assert verdict(moved, {"f_01.png": figures["f_02.png"], "f_02.png": figures["f_01.png"]}).startswith("ORDER")
    for old, new, text in ((b"west,p2,1,2", b"west,p2,2,1", "2 cells differ"),      # values under the other label
                           (b"west,p10,3,", b"west,p10,3.0,", "1 cells differ"),
                           (b"3,\n", b"3,\njunk,line\n", "a line of 2 instead of 4 cells"),
                           (b"west,p10,3,\n", b"", "1 cells only in BASE"),
                           (b"\n", b"\r\n", "written differently")):
        found = verdict({**base, "f_01.csv": base["f_01.csv"].replace(old, new)})
        assert found.startswith("CONTENT") and text in found, found


def test_the_figures_of_a_plot_are_compared_whatever_their_order():
    base = [_figure(["west", "north"])]
    assert classify.classify_figures(base, [_figure(["north", "west"], legend=("b", "a"))], {}).startswith("ORDER")
    for new, text in ((_figure(["west", "south"]), "subplot titles"), (_figure(["west", "north"], legend=("a", "c")),
                      "legend entries"), (_figure(["west", "north"], colors=("#222222ff",)), "colours"),
                      (_figure(["west", "north"]), "the drawing, with the same description")):
        found = classify.classify_figures(base, [new], {})
        assert found.startswith("CONTENT") and text in found, found


def test_one_pixel_is_a_difference(tmp_path: Path):
    from matplotlib.image import imsave

    picture = np.full((4, 5, 3), 200, dtype=np.uint8)
    imsave(tmp_path / "a.png", picture)
    picture[2, 3] = 201
    imsave(tmp_path / "b.png", picture)
    assert images.diff_pngs(tmp_path / "a.png", tmp_path / "a.png") == ""
    assert images.diff_pngs(tmp_path / "a.png", tmp_path / "b.png", tmp_path / "d.png") == (
        "1 pixels differ in x 3..3, y 2..2 of 5x4")
    assert tuple(images.read_pixels(tmp_path / "d.png")[2, 3][:3]) == (220, 0, 0)


def test_relabelling_renames_steps_periods_and_entities_only():
    data = relabel(json.loads((REPO / "tests/fixtures/tests.json").read_text(encoding="utf-8")))
    units = {name for cls, name, *_ in data["entities"] if cls == "unit"}
    assert {"u2", "u10", "U3"} <= units and not {"wind_plant", "coal_plant", "coal_chp"} & units
    assert "coal_chp" in {row[0] for row in data["alternatives"]}       # an alternative of the same name keeps it


def _tool(*args, home: Path | None = None) -> subprocess.CompletedProcess:
    """The tool in a process of its own; with *home* as a user starts it, whose home folder that is."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    if home is not None:
        env = {k: v for k, v in env.items() if not k.startswith(("XDG_", "FLEXTOOL_"))}
        env |= {"HOME": str(home), "USERPROFILE": str(home), "APPDATA": str(home / "AppData/Roaming"),
                "LOCALAPPDATA": str(home / "AppData/Local")}
    return subprocess.run([sys.executable, str(REPO / "tools" / "plot_snapshot.py"), *map(str, args)], env=env,
                          cwd=str(REPO), capture_output=True, text=True, encoding="utf-8")


def _tree(folder: Path) -> dict[str, tuple]:
    return {str(p.relative_to(folder)): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else b"")
            for p in [folder, *folder.rglob("*")]}


def test_the_tool_refuses_to_write_into_the_user_folders(tmp_path: Path):
    """The folders FlexTool keeps the user's settings and cache in; what lies there can be read."""
    if sys.platform != "linux":
        pytest.skip("the folders are found through HOME on Linux only")
    folder = tmp_path / ".cache" / "flextool" / "plotsnap"
    (folder / "old" / "plots").mkdir(parents=True)
    before = _tree(tmp_path)
    for args in (["snapshot", folder / "new"], ["order", folder / "old"], ["live-vs-plan", folder / "old"],
                 ["compare", tmp_path / "a", tmp_path / "b", "--pictures", folder / "diff"],
                 ["compare", tmp_path / "a", folder / "old"]):
        done = _tool(*args, home=tmp_path)
        assert done.returncode == 2 and "user folder" in done.stderr, (args, done.stderr)
    assert _tree(tmp_path) == before


def test_a_replay_that_does_not_take_the_tables_of_the_run_fails(tmp_path: Path, monkeypatch):
    import pickle

    import flextool.process_outputs.write_outputs as writer
    import plot_snapshot

    solved = tmp_path / "solved" / "coal"
    (solved / "results").mkdir(parents=True)
    (solved / "tables.pickle").write_bytes(pickle.dumps({}))
    monkeypatch.setattr(writer, "_replay_table", writer._replay_table)      # put back after the tool's own patch
    monkeypatch.setattr(writer, "write_outputs", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="did not call _replay_table"):
        plot_snapshot._plot_scenario("coal", tmp_path / "solved", tmp_path / "out")


@pytest.mark.solver
def test_a_snapshot_repeats_itself_and_catches_one_changed_value(tmp_path: Path):
    home = tmp_path / "home"                                    # a user's, with settings the runs must not touch
    for file in (".config/flextool/solver_settings.json", ".cache/flextool/assistant/model_lists.json"):
        (home / file).parent.mkdir(parents=True)
        (home / file).write_text("{}", encoding="utf-8")
    kept, tool = _tree(home), partial(_tool, home=home)
    base, new = tmp_path / "base", tmp_path / "new"
    names = "--fixtures", "stoch_two_period,stoch_recourse"
    done = tool("snapshot", base, *names, "-j", 2)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "0 fixtures differ" in done.stdout                   # the plots kept are the plots of the run
    done = tool("snapshot", new, *names, "-j", 2, "--solved", base / "solved")
    assert done.returncode == 0, done.stdout + done.stderr
    assert str(REPO / "flextool") == json.loads((new / "provenance.json").read_text(encoding="utf-8"))["engine"]
    done = tool("compare", base, new)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count(": identical") == 2

    one = tmp_path / "one"                                      # a snapshot of one of the two fixtures
    done = tool("snapshot", one, "--fixtures", "stoch_recourse", "--solved", base / "solved")
    assert done.returncode == 0, done.stdout + done.stderr
    done = tool("compare", base, one)
    assert done.returncode == 1 and "stoch_two_period: NOT IN NEW" in done.stdout
    assert tool("compare", base, one, "--fixtures", "stoch_recourse").returncode == 0
    done = tool("snapshot", one, "--fixtures", "stoch_two_period", "--solved", base / "solved")      # and then both
    assert done.returncode == 0 and tool("compare", base, one).returncode == 0

    plan = new / "plots" / "stoch_two_period" / "plans" / "unit_capacity_ed_p__default"
    shutil.copy(plan.with_suffix(".npz"), tmp_path / "kept.npz")
    form = plan_form.load_form(plan.parent, plan.name)
    form.values[0][0, 0] += 1e-6
    plan_form.save_form(form, plan.parent, plan.name)
    done = tool("compare", base, new)
    assert done.returncode == 1
    assert "stoch_two_period: 1 differences" in done.stdout and "plan unit_capacity_ed_p__default: CONTENT" in done.stdout
    assert "stoch_recourse: identical" in done.stdout

    shutil.copy(tmp_path / "kept.npz", plan.with_suffix(".npz"))
    picture = sorted((new / "plots" / "stoch_recourse" / "live").glob("*.png"))[0]
    from matplotlib.image import imsave
    pixels = images.read_pixels(picture)
    pixels[0, 0, :3] = 7
    imsave(picture, pixels)
    done = tool("compare", base, new)
    assert done.returncode == 1
    assert f"live/{picture.name}: 1 pixels differ" in done.stdout and "stoch_two_period: identical" in done.stdout
    assert _tree(home) == kept
