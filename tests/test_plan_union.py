"""Tests for the merged-config comparison helpers in plan_union.py.

The legacy ``normalize_*`` and per-scenario plan-parquet helpers are gone;
comparison rendering is now driven by ``scenario_rule`` on the single
config (see ``derive_comparison_config``) and unioned raw parquets (see
``union_raw_data``).
"""
from __future__ import annotations

import math
import pathlib

import pandas as pd
import polars as pl
import pytest

from tests._support.result_frames import frame, write_lean_parquet
from flextool.plot_outputs.config import PlotConfig
from flextool.scenario_comparison.plan_union import (
    derive_comparison_config,
    has_comparison_view,
    union_raw_data,
)


# ---------------------------------------------------------------------------
#  derive_comparison_config
# ---------------------------------------------------------------------------


def test_derive_pure_inserts_scenario_into_col_part():
    cfg = PlotConfig(
        plot_name="bar",
        map_dimensions_for_plots=["d_e", "t_l"],
        scenario_rule="g",
    )
    out = derive_comparison_config(cfg)
    assert out.map_dimensions_for_plots == ["d_se", "t_gl"]


def test_derive_with_two_col_dims():
    cfg = PlotConfig(
        plot_name="bar",
        map_dimensions_for_plots=["ed_p", "bg_u"],
        scenario_rule="g",
    )
    out = derive_comparison_config(cfg)
    assert out.map_dimensions_for_plots == ["ed_sp", "bg_gu"]


def test_derive_applies_simple_overrides():
    cfg = PlotConfig(
        plot_name="bar",
        map_dimensions_for_plots=["d_e", "t_l"],
        max_subplots_per_file=8,
        legend="right",
        scenario_rule="l",
        comparison_overrides={"max_subplots_per_file": 2, "legend": "shared"},
    )
    out = derive_comparison_config(cfg)
    assert out.max_subplots_per_file == 2
    assert out.legend == "shared"
    # Auto-derived map_dims still wins when override doesn't include it
    assert out.map_dimensions_for_plots == ["d_se", "t_ll"]


def test_derive_lets_override_replace_map_dimensions():
    """When the comparison view wants different rules than 'single + scenario_rule'.

    Used by configs where the chart author chose a different visual
    treatment for an existing dim in comparison mode (e.g. period as bar
    in single, but as expand-axis in comparison).
    """
    cfg = PlotConfig(
        plot_name="cap",
        map_dimensions_for_plots=["ed_p", "bg_u"],
        scenario_rule="g",
        comparison_overrides={"map_dimensions_for_plots": ["ed_sp", "eb_gu"]},
    )
    out = derive_comparison_config(cfg)
    # Override should win, not the auto-derived ['ed_sp', 'bg_gu']
    assert out.map_dimensions_for_plots == ["ed_sp", "eb_gu"]


def test_derive_works_on_dict_input():
    cfg = {
        "plot_name": "bar",
        "map_dimensions_for_plots": ["d_e", "t_l"],
        "scenario_rule": "g",
        "comparison_overrides": {"legend": "shared"},
    }
    out = derive_comparison_config(cfg)
    assert out["map_dimensions_for_plots"] == ["d_se", "t_gl"]
    assert out["legend"] == "shared"
    # original unchanged
    assert cfg["map_dimensions_for_plots"] == ["d_e", "t_l"]


def test_derive_raises_when_scenario_rule_missing():
    cfg = PlotConfig(
        plot_name="bar", map_dimensions_for_plots=["d_e", "t_l"],
    )
    with pytest.raises(ValueError, match="scenario_rule"):
        derive_comparison_config(cfg)


def test_derive_without_scenario_rule_uses_override_map_dimensions():
    """No scenario_rule, but comparison_overrides give the full layout.

    scenario_rule is irrelevant here: the override fully specifies
    map_dimensions_for_plots (including the scenario dim), so no
    auto-derivation is needed and the config still renders.
    """
    cfg = PlotConfig(
        plot_name="bar",
        map_dimensions_for_plots=["d_e", "t_l"],
        comparison_overrides={"map_dimensions_for_plots": ["d_se", "t_gl"]},
    )
    out = derive_comparison_config(cfg)
    assert out.map_dimensions_for_plots == ["d_se", "t_gl"]


def test_derive_without_scenario_rule_override_md_on_dict():
    cfg = {
        "plot_name": "bar",
        "map_dimensions_for_plots": ["d_e", "t_l"],
        "comparison_overrides": {"map_dimensions_for_plots": ["d_se", "t_gl"]},
    }
    out = derive_comparison_config(cfg)
    assert out["map_dimensions_for_plots"] == ["d_se", "t_gl"]


def test_has_comparison_view():
    # scenario_rule set → renderable
    assert has_comparison_view(
        PlotConfig(plot_name="x", map_dimensions_for_plots=["d_e", "t_l"],
                   scenario_rule="g")
    )
    # override map_dimensions_for_plots set, no scenario_rule → renderable
    assert has_comparison_view(
        PlotConfig(plot_name="x", map_dimensions_for_plots=["d_e", "t_l"],
                   comparison_overrides={"map_dimensions_for_plots": ["d_se", "t_gl"]})
    )
    # neither → not renderable
    assert not has_comparison_view(
        PlotConfig(plot_name="x", map_dimensions_for_plots=["d_e", "t_l"])
    )
    # comparison_overrides without map_dimensions_for_plots → not renderable
    assert not has_comparison_view(
        PlotConfig(plot_name="x", map_dimensions_for_plots=["d_e", "t_l"],
                   comparison_overrides={"legend": "shared"})
    )
    # dict form works too
    assert has_comparison_view({"scenario_rule": "g"})
    assert not has_comparison_view({"legend": "shared"})


def test_derive_raises_on_malformed_index_types():
    cfg = PlotConfig(
        plot_name="bar",
        map_dimensions_for_plots=["dewithoutunderscore", "rules_x"],
        scenario_rule="g",
    )
    with pytest.raises(ValueError, match="index_types"):
        derive_comparison_config(cfg)


def test_derive_raises_on_malformed_rules():
    cfg = PlotConfig(
        plot_name="bar",
        map_dimensions_for_plots=["d_e", "rules_no_underscore"[:5]],
        scenario_rule="g",
    )
    # 'rules' (5 chars, no underscore) — should fail
    cfg.map_dimensions_for_plots = ["d_e", "rules"]
    with pytest.raises(ValueError, match="rules"):
        derive_comparison_config(cfg)


# ---------------------------------------------------------------------------
#  union_raw_data
# ---------------------------------------------------------------------------


def _write_per_scenario_raw(
    project: pathlib.Path, scenario: str, result_key: str, df: pd.DataFrame,
) -> None:
    out_dir = project / "output_parquet" / scenario
    out_dir.mkdir(parents=True, exist_ok=True)
    write_lean_parquet(df, out_dir / f"{result_key}.parquet")


def _folders(project: pathlib.Path, scenarios: list[str]) -> dict[str, pathlib.Path]:
    return {s: project / "output_parquet" / s for s in scenarios}


def _wide(table) -> dict:
    """``{column key: values in row order}`` of a table for the plots, ``None`` for an empty cell."""
    out = {key: [None if math.isnan(value) else value for value in line]
           for key, line in zip(table.columns.rows(), table.values.tolist(), strict=True)}
    assert len(out) == len(table.columns) and all(len(line) == len(table.rows) for line in out.values())
    return out


def _one_row(scenario: str, **values: float) -> pd.DataFrame:
    """The table of *scenario* as a run writes it: one entity x, a column per parameter."""
    return pd.DataFrame([list(values.values())], index=pd.Index(["x"], name="entity"), columns=pd.MultiIndex.from_tuples(
        [(scenario, param) for param in values], names=["scenario", "param"]))


def test_the_scenario_is_the_outermost_level(tmp_path: pathlib.Path):
    _write_per_scenario_raw(tmp_path, "scenA", "rk", _one_row("scenA", p1=1.0, p2=2.0))
    _write_per_scenario_raw(tmp_path, "scenB", "rk", _one_row("scenB", p1=10.0, p2=20.0))
    out = union_raw_data(_folders(tmp_path, ["scenA", "scenB"]), "rk")
    assert out.row_levels == ("entity",) and out.column_levels == ("scenario", "param")
    assert _wide(out) == {("scenA", "p1"): [1.0], ("scenA", "p2"): [2.0], ("scenB", "p1"): [10.0], ("scenB", "p2"): [20.0]}


def test_the_folder_names_the_scenario(tmp_path: pathlib.Path):
    """The scenario name in the file may differ from the folder's (a second source's run of one scenario): the folder's
    counts."""
    _write_per_scenario_raw(tmp_path, "scenA_2", "rk", _one_row("scenA", p1=1.0))
    assert _wide(union_raw_data(_folders(tmp_path, ["scenA_2"]), "rk")) == {("scenA_2", "p1"): [1.0]}


def test_no_table_in_any_folder(tmp_path: pathlib.Path):
    assert union_raw_data(_folders(tmp_path, ["scenA"]), "rk") is None


def test_a_folder_without_the_table_is_left_out(tmp_path: pathlib.Path, caplog):
    """A missing file without a word, a damaged one with a warning."""
    _write_per_scenario_raw(tmp_path, "scenA", "rk", _one_row("scenA", p1=1.0))
    (tmp_path / "output_parquet" / "damaged").mkdir()
    (tmp_path / "output_parquet" / "damaged" / "rk.parquet").write_bytes(b"no parquet")
    assert _wide(union_raw_data(_folders(tmp_path, ["scenA", "missing"]), "rk")) == {("scenA", "p1"): [1.0]}
    assert not caplog.records
    assert _wide(union_raw_data(_folders(tmp_path, ["damaged", "scenA"]), "rk")) == {("scenA", "p1"): [1.0]}
    assert "damaged" in caplog.text


def test_a_scenario_without_columns_adds_none(tmp_path: pathlib.Path):
    """B has the table but no parameter: only A's cells, on the rows of both."""
    _write_per_scenario_raw(tmp_path, "A", "rk", _one_row("A", p1=1.0))
    _write_per_scenario_raw(tmp_path, "B", "rk", pd.DataFrame(
        index=pd.Index(["x", "y"], name="entity"), columns=pd.MultiIndex.from_tuples([], names=["scenario", "param"])))
    assert _wide(union_raw_data(_folders(tmp_path, ["A", "B"]), "rk")) == {("A", "p1"): [1.0, None]}


def test_a_required_table_that_cannot_be_read_is_an_error(tmp_path: pathlib.Path):
    """The years of the periods: without a scenario's years its weighted sums would be plain ones."""
    _write_per_scenario_raw(tmp_path, "A", "rk", _one_row("A", p1=1.0))
    (tmp_path / "output_parquet" / "B").mkdir()
    (tmp_path / "output_parquet" / "B" / "rk.parquet").write_bytes(b"no parquet")
    with pytest.raises(Exception, match="(?i)parquet"):
        union_raw_data(_folders(tmp_path, ["A", "B"]), "rk", required=True)


def test_a_table_per_scenario_only_has_the_scenario_level(tmp_path: pathlib.Path):
    """A table without a column level of its own (the discounted costs): its one column is the scenario, and a scenario that
    is not shown has no column, as in every other table."""
    for name, value in (("A", 1.0), ("B", 2.0)):
        _write_per_scenario_raw(tmp_path, name, "rk", pd.DataFrame({name: [value]}, index=pd.Index(["fuel"], name="category"))
                                .rename_axis(columns="scenario"))
    folders = _folders(tmp_path, ["A", "B"])
    assert _wide(union_raw_data(folders, "rk")) == {("A",): [1.0], ("B",): [2.0]}
    assert _wide(union_raw_data(folders, "rk", shown={"B"})) == {("B",): [2.0]}


def _steps_table(scenario: str, steps: list[str]) -> pd.DataFrame:
    """Period p1 with *steps*; the value is the position of the step in the scenario."""
    index = pd.MultiIndex.from_tuples([("p1", t) for t in steps], names=["period", "time"])
    return pd.DataFrame({(scenario, "u"): [float(i) for i in range(len(steps))]}, index=index).rename_axis(
        columns=["scenario", "unit"])


def _write_steps(project: pathlib.Path, tables: dict[str, list[str]], key: str = "rk") -> dict[str, pathlib.Path]:
    for name, steps in tables.items():
        _write_per_scenario_raw(project, name, key, _steps_table(name, steps))
    return _folders(project, list(tables))


def _both_unions(tmp_path: pathlib.Path, tables: dict[str, list[str]]) -> list[tuple[list, dict]]:
    """``(rows, {scenario: values})`` of the union that is plotted and of the comparison's table of the scenarios *tables*
    (their steps)."""
    from flextool.scenario_comparison.db_reader import collect_parquet_files, combine_parquet_files

    plotted = union_raw_data(_write_steps(tmp_path, tables), "rk")
    files = collect_parquet_files({name: str(tmp_path) for name in tables})
    table = frame(combine_parquet_files(files)["rk"])
    return [(plotted.labels.rows.rows(), {s: v for (s, _), v in _wide(plotted).items()}),
            (list(table.index), {s: [None if v != v else v for v in table[s, "u"]] for s in tables})]


def test_steps_of_the_scenarios_are_merged(tmp_path: pathlib.Path, caplog):
    """A has t1, t3, t10 and B t1, t2, t10: t2 and t3 stand between t1 and t10, t3 first (seen first).  A cell of a step
    that a scenario does not have is empty, but it is a cell."""
    for rows, values in _both_unions(tmp_path, {"A": ["t1", "t3", "t10"], "B": ["t1", "t2", "t10"]}):
        assert rows == [("p1", t) for t in ("t1", "t3", "t2", "t10")]
        assert values == {"A": [0, 1, None, 2], "B": [0, None, 1, 2]}
    assert not caplog.records


def test_a_scenario_that_is_not_shown_keeps_its_steps(tmp_path: pathlib.Path):
    """The ticks of the result viewer hide a scenario, the timeline stays: A alone on the steps of A and B."""
    folders = _write_steps(tmp_path, {"A": ["t1", "t3"], "B": ["t1", "t2", "t3"]})
    out = union_raw_data(folders, "rk", shown={"A"})
    assert out.labels.rows.rows() == [("p1", t) for t in ("t1", "t2", "t3")]
    assert _wide(out) == {("A", "u"): [0, None, 1]}


def test_a_step_that_a_file_has_twice_is_one_row(tmp_path: pathlib.Path, caplog):
    """Overlapping solve windows: A has t1 = 0, t2 = 1, t1 = 2, so t1 is its last value 2 and stands after t2, as in the
    comparison's table; B (t2, t1) agrees.  An empty last value does not replace the one before it."""
    folders = _write_steps(tmp_path, {"A": ["t1", "t2", "t1"], "B": ["t2", "t1"]})
    out = union_raw_data(folders, "rk")
    assert out.labels.rows.rows() == [("p1", "t2"), ("p1", "t1")]
    assert _wide(out) == {("A", "u"): [1, 2], ("B", "u"): [0, 1]}
    assert "1 row labels occur more than once" in caplog.text
    table = _steps_table("A", ["t1", "t2", "t1"])
    table.iloc[2] = float("nan")
    _write_per_scenario_raw(tmp_path, "A", "rk", table)
    assert _wide(union_raw_data(folders, "rk"))["A", "u"] == [1, 0]


def test_scenarios_with_contradicting_steps_are_logged(tmp_path: pathlib.Path, caplog):
    for rows, _ in _both_unions(tmp_path, {"A": ["t1", "t2", "t3"], "B": ["t2", "t1", "t3"]}):
        assert rows == [("p1", t) for t in ("t1", "t2", "t3")]
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 2 and all("rk: the compared scenarios" in m and "p1 | t1, p1 | t2" in m for m in messages)


def test_tables_with_the_same_steps_are_merged_once(tmp_path: pathlib.Path, monkeypatch, caplog):
    """A comparison has many tables over the same steps: the order is worked out for the first of them, for the comparison's
    tables and the plots together, and a contradiction is logged once per table."""
    from flextool.scenario_comparison import plan_union
    from flextool.scenario_comparison.db_reader import collect_parquet_files, combine_parquet_files

    merged = []
    real = plan_union.merged_rows
    monkeypatch.setattr(plan_union, "merged_rows", lambda sequences: merged.append(1) or real(sequences))
    steps = {"A": ["t1", "t3"], "B": ["t3", "t2", "t1"]}
    for key in ("flow", "price"):
        folders = _write_steps(tmp_path, steps, key)
    merges = plan_union.RowMerges()             # as the result viewer and a comparison keep them
    for key in ("flow", "price"):
        assert len(union_raw_data(folders, key, merges).labels.rows) == 3
    assert len(merged) == 1
    _write_steps(tmp_path, {"A": ["t1", "t4"], "B": ["t1", "t2", "t4"]}, "other")
    assert union_raw_data(folders, "other", merges).labels.rows.rows() == [("p1", t) for t in ("t1", "t2", "t4")]
    assert len(merged) == 2

    files = collect_parquet_files({name: str(tmp_path) for name in steps})
    tables = combine_parquet_files(files, merges=merges)
    assert {key: table.rows.height for key, table in tables.items()} == {"flow": 3, "price": 3, "other": 3}
    assert len(merged) == 2
    assert [r.getMessage().split(":")[0] for r in caplog.records] == ["flow", "price"]


def test_a_merge_lives_as_long_as_its_comparison(tmp_path: pathlib.Path):
    """Nothing in the process keeps the row orders (tens of MB for long timelines) once a comparison is done."""
    import gc

    from flextool.scenario_comparison.plan_union import _Merge

    for rows, _ in _both_unions(tmp_path, {"A": ["t1", "t3"], "B": ["t1", "t2", "t3"]}):
        assert len(rows) == 3
    gc.collect()
    assert not [o for o in gc.get_objects() if isinstance(o, _Merge)]


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")])
def test_levels_with_another_name_are_the_same_level(tmp_path: pathlib.Path, order):
    """A (unit, period | parameter) and B (entity, period | param) name two levels differently and have other rows: the
    combined table and the plotted one have the names of the first scenario and the rows of both, by position."""
    from flextool.scenario_comparison.db_reader import collect_parquet_files, combine_parquet_files

    names = {"A": ("unit", "parameter"), "B": ("entity", "param")}
    for scenario, (row, column) in names.items():
        _write_per_scenario_raw(tmp_path, scenario, "cap", pd.DataFrame(
            {(scenario, "total"): [1.0, 2.0]}, index=pd.MultiIndex.from_tuples(
                [("coal", "p1"), (f"only_{scenario}", "p1")], names=[row, "period"])).rename_axis(columns=["scenario", column]))
    row, column = names[order[0]]
    a, b = order
    expected = {("coal", "p1"): (1.0, 1.0), (f"only_{a}", "p1"): (2.0, None), (f"only_{b}", "p1"): (None, 2.0)}
    rows: dict = {}
    table = frame(combine_parquet_files(collect_parquet_files({s: str(tmp_path) for s in order}), row_order=rows)["cap"])
    assert table.index.names == [row, "period"] and table.columns.names == ["scenario", column]
    assert {k: tuple(None if x != x else x for x in v) for k, v in zip(table.index, table.to_numpy())} == expected
    assert rows["cap"][b].columns == [row, "period"]
    plotted = union_raw_data(_folders(tmp_path, list(order)), "cap")
    assert plotted.row_levels == (row, "period") and plotted.column_levels == ("scenario", column)
    assert dict(zip(plotted.labels.rows.rows(), zip(*_wide(plotted).values()))) == expected


@pytest.mark.parametrize("order", [("old", "new"), ("new", "old")])
def test_a_level_without_a_name_in_an_older_file_is_the_same_level(tmp_path: pathlib.Path, order):
    """FlexTool 4.8.3 wrote the shortfall of the capacity margin without a name for the level of the groups: beside a new result both have
    their groups, whichever comes first, and alone the old file has them too."""
    key = "nodeGroup_slack_capacity_margin_d_g"
    for scenario, level, shortfall in (("old", None, 5.0), ("new", "group", 7.0)):
        _write_per_scenario_raw(tmp_path, scenario, key, pd.DataFrame(
            {(scenario, "north"): [shortfall], (scenario, "south"): [0.0]}, index=pd.Index(["p2030"], name="period")).rename_axis(columns=["scenario", level]))
    both = {("old", "north"): [5.0], ("old", "south"): [0.0], ("new", "north"): [7.0], ("new", "south"): [0.0]}
    assert _wide(union_raw_data(_folders(tmp_path, list(order)), key)) == both
    assert _wide(union_raw_data(_folders(tmp_path, ["old"]), key)) == {("old", "north"): [5.0], ("old", "south"): [0.0]}


def test_a_table_with_another_number_of_levels_is_left_out(tmp_path: pathlib.Path, capsys):
    """A has (unit, period) rows, B unit rows only (another version's table): A's table stays as it is, and it is said."""
    from flextool.scenario_comparison.db_reader import collect_parquet_files, combine_parquet_files

    folders = _write_steps(tmp_path, {"A": ["t1", "t2"]}, "cap")
    _write_per_scenario_raw(tmp_path, "B", "cap", _one_row("B", total=1.0))
    table = frame(combine_parquet_files(collect_parquet_files({s: str(tmp_path) for s in "AB"}))["cap"])
    assert list(table.columns) == [("A", "u")] and list(table.index) == [("p1", "t1"), ("p1", "t2")]
    assert "cap: left out B, whose table" in capsys.readouterr().out
    assert _wide(union_raw_data({**folders, **_folders(tmp_path, ["B"])}, "cap")) == {("A", "u"): [0, 1]}


@pytest.mark.parametrize("order", ["AB", "BA"])
def test_the_same_levels_in_another_order_are_matched_by_name(tmp_path: pathlib.Path, order):
    """A has (unit, period) rows and (node, param) columns, B the same the other way round: coal's 5 in p1 stands beside its 7,
    not beside a unit called p1."""
    from flextool.scenario_comparison.db_reader import collect_parquet_files, combine_parquet_files

    for scenario, value in (("A", 5.0), ("B", 7.0)):
        df = pd.DataFrame({(scenario, "west", "total"): [value]}, index=pd.MultiIndex.from_tuples(
            [("coal", "p1")], names=["unit", "period"])).rename_axis(columns=["scenario", "node", "param"])
        if scenario == "B":
            df = df.reorder_levels(["period", "unit"]).reorder_levels(["scenario", "param", "node"], axis=1)
        _write_per_scenario_raw(tmp_path, scenario, "cap", df)
    row, column = (("coal", "p1"), ("west", "total")) if order == "AB" else (("p1", "coal"), ("total", "west"))
    plotted = union_raw_data(_folders(tmp_path, list(order)), "cap")
    assert plotted.labels.rows.rows() == [row] and not plotted.left_out
    assert _wide(plotted) == {("A", *column): [5.0], ("B", *column): [7.0]}
    table = frame(combine_parquet_files(collect_parquet_files({s: str(tmp_path) for s in order}))["cap"])
    assert table.index.tolist() == [row] and table.loc[row].to_dict() == {("A", *column): 5.0, ("B", *column): 7.0}


def test_most_scenarios_say_which_levels_a_table_has(tmp_path: pathlib.Path, capsys):
    """B, given first, has the table without the steps; A, C and D have them, D in another order.  B is left out, whatever the
    order of the scenarios, and the plot says so in its title."""
    from flextool.scenario_comparison.db_reader import collect_parquet_files, combine_parquet_files
    from flextool.plot_outputs.plan import compute_live_plan

    folders = _write_steps(tmp_path, dict.fromkeys("ACD", ["t1", "t2"]), "cap")
    from tests._support.result_frames import read_lean_parquet
    swapped = read_lean_parquet(folders["D"] / "cap.parquet")
    _write_per_scenario_raw(tmp_path, "D", "cap", swapped.reorder_levels(swapped.index.names[::-1]))
    _write_per_scenario_raw(tmp_path, "B", "cap", _one_row("B", total=1.0))
    for order in ("BACD", "DBCA"):
        table = union_raw_data(_folders(tmp_path, list(order)), "cap")
        assert table.row_levels == ("period", "time")
        assert set(_wide(table)) == {(s, "u") for s in "ACD"} and all(v == [0, 1] for v in _wide(table).values())
        plan = compute_live_plan(table, PlotConfig(map_dimensions_for_plots=["dt_se", "tt_lu"]), "Capacity")
        assert plan.plot_name == "Capacity" and plan.left_out == [["other dimensions", ["B"]]]
        left_out: dict = {}
        combine_parquet_files(collect_parquet_files({s: str(tmp_path) for s in order}), left_out=left_out)
        assert left_out == {"cap": ["B"]} and "left out B" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["dt_se", "d_se"])
@pytest.mark.parametrize("area", [None, (9.0, 5.0)])
def test_the_scenarios_left_out_are_named_inside_the_picture(tmp_path: pathlib.Path, kind, area):
    """Five left-out scenarios with names of 38 characters, in a time chart and in bars: the title is the plot's own name; the
    line under it names as many as fit and counts the others, off the title and the subplots, and the figure stays in the
    plot area; also from a saved plan."""
    import dataclasses

    from flextool.plot_outputs.fit_area import page_to_area
    from flextool.plot_outputs.plan import build_figure_from_plan, compute_live_plan, load_plot_plan, save_plot_plan

    names = [f"scenario_with_a_rather_long_name_{i:05d}" for i in range(5)]
    assert {len(name) for name in names} == {38}
    folders = _write_steps(tmp_path, dict.fromkeys("ABCDEF", ["t1", "t2"]), "cap")
    for name in names:
        _write_per_scenario_raw(tmp_path, name, "cap", _one_row(name, total=1.0))
    table = union_raw_data({**folders, **_folders(tmp_path, names)}, "cap")
    assert table.left_out == (("other dimensions", tuple(names)),)
    rules = ["dt_se", "tt_lu"] if kind == "dt_se" else ["dt_se", "bm_gu"]
    plan = compute_live_plan(table, PlotConfig(map_dimensions_for_plots=rules), "Capacity")
    save_plot_plan(plan, tmp_path, "cap", "default")
    for shown in (plan, load_plot_plan(tmp_path, "cap", "default")):
        shown = page_to_area(shown, *area) if area else shown
        fig = build_figure_from_plan(shown, 0, None, area)
        fig.draw_without_rendering()
        title, note = fig._suptitle, fig.texts[-1]
        assert title.get_text().startswith("Capacity") and "scenario" not in title.get_text()
        assert note.get_text().startswith(f"without {names[0]}") and note.get_text().endswith(" more (other dimensions)")
        box = note.get_window_extent()
        assert box.x0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= title.get_window_extent().y0 + 1
        assert all(ax.title.get_window_extent().y1 <= box.y0 + 1 and ax.get_window_extent().y1 <= box.y0 for ax in fig.axes)
        assert area is None or fig.get_size_inches()[1] <= area[1] + 1e-6
    # Otherwise the figure is the one without the note.
    plain = build_figure_from_plan(dataclasses.replace(plan, left_out=[]))
    noted = build_figure_from_plan(plan)
    assert noted.get_size_inches()[1] == pytest.approx(plain.get_size_inches()[1] + 0.2)
    for a, b in zip(plain.axes, noted.axes, strict=True):
        assert (a.get_window_extent().bounds == pytest.approx(b.get_window_extent().bounds))


def test_a_note_that_fits_no_name_counts_the_scenarios():
    from flextool.plot_outputs.subplot_helpers import left_out_text

    left_out = [("other dimensions", ["S1", "S2"]), ("cannot be read", ["S3"])]
    assert left_out_text(left_out, 9.0) == "without S1, S2 (other dimensions); without S3 (cannot be read)"
    assert left_out_text([("other dimensions", ["S" * 60, "T"])], 3.0) == "without 2 scenarios (other dimensions)"


def test_only_the_last_merges_are_kept():
    from flextool.scenario_comparison.plan_union import RowMerges

    merges = RowMerges(keep=2)
    for n in range(4):
        a, b = (pl.DataFrame({"time": [f"t{n}", f"t{n}{end}"]}) for end in ("a", "b"))
        assert merges.merged([a, b], "rk")["time"].to_list() == [f"t{n}", f"t{n}a", f"t{n}b"]
    assert len(merges) == 2
