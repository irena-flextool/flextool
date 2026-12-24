"""``tools/plot_snapshot.py`` as a gate: the ordering rule on small hand-made tables, the form of a plan, and a
snapshot of two fixtures that compares clean unchanged and fails on one changed plan value or pixel.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))

from plot_snapshot_parts import images, order_check, plan_form, plan_reader  # noqa: E402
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


def test_categories_keep_the_order_of_the_table():
    assert _order(["starts", "co2"], "kind") is None
    assert _order(["co2", "starts"], "kind") == [("starts",), ("co2",)]


def test_listed_labels_come_first_and_the_rule_orders_the_rest():
    assert _order(["u10", "coal", "u2"], "unit", listed=["u10"]) is None
    assert _order(["coal", "u10", "u2"], "unit", listed=["u10"]) == [("u10",), ("coal",), ("u2",)]
    rule = PlotRule([TABLE], CLASSES, scenario_order=["wind"], listed=lambda item: {"U3": 0}.get(item[0]))
    assert _order(["wind", "a2", "a10"], "scenario", rule=rule) is None
    assert order_check.expected_items(rule, [("U3",), ("u2",), ("u10",)], ["unit"]) is None
    assert order_check.expected_items(rule, [("u2",), ("U3",), ("u10",)], ["unit"]) == [("U3",), ("u2",), ("u10",)]


def test_levels_are_ordered_one_within_the_other():
    assert _order([("u2", "starts"), ("u2", "co2"), ("u10", "starts")], "unit", "kind") is None
    # u2 is not in one piece
    assert _order([("u2", "starts"), ("u10", "starts"), ("u2", "co2")], "unit", "kind") == [
        ("u2", "starts"), ("u2", "co2"), ("u10", "starts")]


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

    def swap(f):
        sub = f.info["subplots"][1]
        sub["series"].reverse()
        f.values[1] = f.values[1][:, ::-1]
    swapped = plan_form.load_form(tmp_path, "x")
    swap(swapped)
    assert plan_form.diff_forms(form, swapped) and plan_form.same_content(form, swapped)
    swapped.values[1][0, 0] = 99.0
    assert not plan_form.same_content(form, swapped)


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


def _tool(*args) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run([sys.executable, str(REPO / "tools" / "plot_snapshot.py"), *map(str, args)], env=env,
                          cwd=str(REPO), capture_output=True, text=True, encoding="utf-8")


@pytest.mark.solver
def test_a_snapshot_repeats_itself_and_catches_one_changed_value(tmp_path: Path):
    base, new = tmp_path / "base", tmp_path / "new"
    names = "--fixtures", "stoch_two_period,stoch_recourse"
    done = _tool("snapshot", base, *names, "-j", 2)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "0 fixtures differ" in done.stdout                   # the plots kept are the plots of the run
    done = _tool("snapshot", new, *names, "-j", 2, "--solved", base / "solved")
    assert done.returncode == 0, done.stdout + done.stderr
    assert str(REPO / "flextool") == json.loads((new / "provenance.json").read_text(encoding="utf-8"))["engine"]
    done = _tool("compare", base, new)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count(": identical") == 2

    plan = new / "plots" / "stoch_two_period" / "plans" / "unit_capacity_ed_p__default"
    shutil.copy(plan.with_suffix(".npz"), tmp_path / "kept.npz")
    form = plan_form.load_form(plan.parent, plan.name)
    form.values[0][0, 0] += 1e-6
    plan_form.save_form(form, plan.parent, plan.name)
    done = _tool("compare", base, new)
    assert done.returncode == 1
    assert "stoch_two_period: 1 differences" in done.stdout and "plan unit_capacity_ed_p__default: CONTENT" in done.stdout
    assert "stoch_recourse: identical" in done.stdout

    shutil.copy(tmp_path / "kept.npz", plan.with_suffix(".npz"))
    picture = sorted((new / "plots" / "stoch_recourse" / "live").glob("*.png"))[0]
    from matplotlib.image import imsave
    pixels = images.read_pixels(picture)
    pixels[0, 0, :3] = 7
    imsave(picture, pixels)
    done = _tool("compare", base, new)
    assert done.returncode == 1
    assert f"live/{picture.name}: 1 pixels differ" in done.stdout and "stoch_two_period: identical" in done.stdout
