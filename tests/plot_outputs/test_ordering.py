"""The order of labels in plots (``plot_outputs.ordering``) and the time charts drawn in it.  Expected orders by hand."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from flextool.plot_outputs.config import PlotConfig
from flextool.plot_outputs.ordering import (
    CATEGORY, ENTITY, TIME, level_kind, merged_rows, ordered_keys, ordered_labels, settings_labels,
)
from flextool.plot_outputs.plan import compute_live_plan, plan_order_is_current

SETTINGS = {"entities": {"unit": {"Wind": "#111111", "coal": "#222222"}, "storage": {"battery": "#333333"},
                         "node": {"west": "#444444"}},
            "scenarios": {"S2": "#555555"}}


@pytest.mark.parametrize(("level", "letter", "kind"), [
    ("period", "d", TIME), ("time", "t", TIME), ("solve", "s", TIME), ("branch", "b", TIME),
    ("scenario", "s", ENTITY), ("unit", "e", ENTITY), ("group", "g", ENTITY), ("parameter", "p", CATEGORY)])
def test_kind_of_a_level(level, letter, kind):
    assert level_kind(level, letter) == kind


def test_entities_ignore_case_and_read_numbers():
    # u2 < U3 < u10 (2 < 3 < 10, U is u); by text it would be U3, u10, u2.  Coal and coal: C (67) before c (99).
    assert ordered_labels(["u10", "coal", "U3", "u2", "Coal"], ENTITY) == ["Coal", "coal", "u2", "U3", "u10"]


@pytest.mark.parametrize("kind", [TIME, CATEGORY])
def test_time_and_categories_keep_the_order_of_the_table(kind):
    assert ordered_labels(["p2", "p10", "p1", "p2"], kind) == ["p2", "p10", "p1"]


def test_labels_of_the_plot_settings_come_first():
    # found without regard to case; the others follow by the rule
    assert ordered_labels(["u10", "wind", "u2", "coal"], ENTITY, listed=["Wind", "coal"]) == ["wind", "coal", "u2", "u10"]
    assert ordered_labels(["b", "wind", "a"], CATEGORY, listed=["Wind"]) == ["wind", "b", "a"]


def test_the_scenario_goes_before_the_other_levels():
    keys = [("u2", "S10"), ("u2", "S9"), ("u10", "S9")]
    orders = {"unit": ["u2", "u10"], "scenario": ["S9", "S10"]}
    assert ordered_keys(keys, ["unit", "scenario"], orders) == [("u2", "S9"), ("u10", "S9"), ("u2", "S10")]
    assert ordered_keys(keys, ["unit", "period"], {"unit": ["u2", "u10"], "period": ["S9", "S10"]}) == [
        ("u2", "S9"), ("u2", "S10"), ("u10", "S9")]


def test_settings_of_a_level():
    assert settings_labels(SETTINGS, "unit") == ["Wind", "coal"]
    assert settings_labels(SETTINGS, "node") == ["west", "battery"]         # a storage is also a node
    assert settings_labels(SETTINGS, "scenario") == ["S2"]
    assert settings_labels(SETTINGS, "parameter") == [] and settings_labels({}, "unit") == []


@pytest.fixture
def table() -> pd.DataFrame:
    """Units u10, u2, wind in node n1, periods p2 and p10 (in this order in the timeline) with one step each."""
    index = pd.MultiIndex.from_tuples([("p2", "t9"), ("p10", "t10")], names=["period", "time"])
    columns = pd.MultiIndex.from_product([["u10", "u2", "wind"], ["n1"]], names=["unit", "node"])
    return pd.DataFrame(np.arange(1.0, 7.0).reshape(2, 3), index=index, columns=columns)


def test_periods_as_subplots_and_lines_follow_the_timeline(table):
    subplots = compute_live_plan(table, PlotConfig(map_dimensions_for_plots=["dt_ee", "ut_lm"]), "x")
    assert [sub.title for sub in subplots.subplots] == ["p2", "p10"]
    lines = compute_live_plan(table, PlotConfig(map_dimensions_for_plots=["dt_ee", "lt_um"], legend="shared"), "x")
    assert lines.series[:2] == [["p2"], ["p10"]] and list(lines.shared_color_map) == ["p2", "p10"]


def test_plot_settings_order_subplots_lines_and_legend(table, tmp_path):
    path = tmp_path / "plot_settings.yaml"
    path.write_text(yaml.safe_dump(SETTINGS, sort_keys=False), encoding="utf-8")
    cfg = PlotConfig(map_dimensions_for_plots=["dt_ee", "tt_um"])
    assert [s.title for s in compute_live_plan(table, cfg, "x").subplots] == ["u2", "u10", "wind"]
    plan = compute_live_plan(table, cfg, "x", color_path=path)
    assert [s.title for s in plan.subplots] == ["wind", "u2", "u10"]
    cfg = PlotConfig(map_dimensions_for_plots=["dt_ee", "tt_um"], subplot_order=["u10"])      # goes before the settings
    assert [s.title for s in compute_live_plan(table, cfg, "x", color_path=path).subplots] == ["u10", "wind", "u2"]
    cfg = PlotConfig(map_dimensions_for_plots=["dt_ee", "tt_lm"], legend="shared")
    assert list(compute_live_plan(table, cfg, "x", color_path=path).shared_color_map) == ["wind", "u2", "u10"]


def test_a_plan_is_current_until_the_settings_reorder_its_entities(table, tmp_path):
    """The names a comparison adds in the order of the rule change nothing; u10 listed before u2 does."""
    path = tmp_path / "plot_settings.yaml"
    plan = compute_live_plan(table, PlotConfig(map_dimensions_for_plots=["dt_ee", "tt_um"]), "x", color_path=path)
    for listed, current in ((["u2", "u10", "wind"], True), (["u10", "u2"], False), (["other"], True)):
        path = tmp_path / f"{len(listed)}{current}.yaml"
        path.write_text(yaml.safe_dump({"entities": {"unit": dict.fromkeys(listed, "#111111")}}, sort_keys=False),
                        encoding="utf-8")
        assert plan_order_is_current(plan, path) is current


def test_joined_pages_share_one_legend_order():
    """Files per group g1 (units b, d) and g2 (units a, c): the viewer's joined plan lists a, b, c, d."""
    index = pd.MultiIndex.from_product([["g1", "g2"], ["p1"], ["t1"]], names=["group", "period", "time"])
    df = pd.DataFrame({"b": [1.0, np.nan], "d": [1.0, np.nan], "a": [np.nan, 1.0], "c": [np.nan, 1.0]}, index=index)
    cfg = PlotConfig(map_dimensions_for_plots=["gdt_e", "ftt_l"], legend="shared")
    plan = compute_live_plan(df.rename_axis(columns="unit"), cfg, "x")
    assert plan.joined_members and list(plan.shared_color_map) == ["a", "b", "c", "d"]


# ---------------------------------------------------------------------------
#  Merging the orders of several scenarios, periods or rolls
# ---------------------------------------------------------------------------

def _steps(*sequences):
    rows, contradicted = merged_rows([[(t,) for t in s.split()] for s in sequences])
    return " ".join(t for t, in rows), " ".join(t for t, in contradicted)


@pytest.mark.parametrize(("sequences", "merged"), [
    (["t1 t3", "t1 t2 t3"], "t1 t2 t3"),            # t2 at its place, not after the steps of the first scenario
    (["t1 t10", "t2 t10"], "t1 t2 t10"),            # t10 last, though seen before t2
    (["t9 t11", "t1 t10"], "t9 t11 t1 t10"),        # nothing in common: as first seen, never by text or number
    (["t3", "t1 t2", "t2 t3"], "t1 t2 t3"),         # over a chain: t1 < t2 < t3
    (["t5 t6", "t1 t5", "t3"], "t1 t5 t6 t3"),      # t3 has no place: after what was seen before it
    (["t1 t2", "t1 t2"], "t1 t2"), (["t2 t1"], "t2 t1"), ([], ""),
])
def test_merged_steps(sequences, merged):
    assert _steps(*sequences) == (merged, "")


def test_contradicting_steps_are_as_first_seen():
    # b and c in opposite orders: as first seen (b, c), between a and d, whose places nothing contradicts
    assert _steps("a b c", "c b d") == ("a b c d", "b c")
    # a cycle over three scenarios contradicts too, though no pair of them does
    assert _steps("a b", "b c", "c a", "c d") == ("a b c d", "a b c")


def test_a_period_stays_in_one_piece():
    a, b = [("p2", "t1"), ("p10", "t1")], [("p2", "t1"), ("p2", "t2")]
    assert merged_rows([a, b]) == ([("p2", "t1"), ("p2", "t2"), ("p10", "t1")], [])


def test_steps_of_periods_shown_as_lines_are_merged():
    """Period p1 has the steps t1 and t3, p2 has t1, t2 and t3: the shared time axis is t1, t2, t3."""
    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t3"), ("p2", "t1"), ("p2", "t2"), ("p2", "t3")],
                                      names=["period", "time"])
    df = pd.DataFrame({"u": [1.0, 2, 3, 4, 5]}, index=index).rename_axis(columns="unit")
    plan = compute_live_plan(df, PlotConfig(map_dimensions_for_plots=["dt_e", "lt_u"]), "x")
    assert plan.time_index_values == ["t1", "t2", "t3"]
    assert plan.series == [["p1"], ["p2"]]
    assert plan.frame["s0"].to_list() == [1, None, 2] and plan.frame["s1"].to_list() == [3, 4, 5]


#: The levels of the plotted tables that FlexTool names itself; the other levels are time-like or entities.
_OWN_CATEGORIES = {"category", "parameter", "param", "type", "updown", "scope", "param_CO2", "horizon"}


def test_the_shipped_plots_declare_every_level_as_what_it_is() -> None:
    """The letters of ``map_dimensions_for_plots`` decide the order of the labels, so an entity level is ``e`` or ``g`` and a
    level with FlexTool's own labels is not, in the plots of one scenario and of a comparison."""
    from flextool._resources import package_data_path
    from flextool.plot_outputs.config import _is_single_config, flatten_new_format
    from flextool.process_outputs._output_meta import OUTPUT_DIMS
    from flextool.scenario_comparison.orchestrator import _derive_comparison_settings

    plots = flatten_new_format(yaml.safe_load(package_data_path("schemas/default_plots.yaml").read_text("utf-8"))["plots"])
    wrong, checked = [], 0
    for mode, settings in (("single", plots), ("comparison", _derive_comparison_settings(plots))):
        for table, entry in settings.items():
            dims = OUTPUT_DIMS.get(table)
            for name, setting in ({"default": entry} if _is_single_config(entry) else entry).items():
                letters = setting["map_dimensions_for_plots"][0].split("_")
                columns = letters[1][1:] if dims and len(letters[1]) == len(dims.columns) + 1 else letters[1]
                if dims is None or len(columns) != len(dims.columns) or len(letters[0]) != len(dims.rows):
                    continue
                for level, letter in zip([*dims.rows, *dims.columns], letters[0] + columns, strict=True):
                    checked += 1
                    expected = CATEGORY if level in _OWN_CATEGORIES else level_kind(level, "e")
                    if level_kind(level, letter) != expected:
                        wrong.append(f"{mode} {table}/{name}: {level} is {letter!r}")
    assert checked > 300 and not wrong, wrong
