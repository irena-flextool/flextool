"""Regression tests for the folder-name vs in-data scenario-tag mismatch.

Output folders may carry a GUI run-index suffix (``S2_Dry_1``) while the
dispatch data inside is tagged with the model scenario name (``S2_Dry``).
The load boundary (``combine_parquet_files`` /
``combine_dispatch_mappings``) re-tags each scenario to its folder identity
so two folders holding the *same* model scenario stay distinct and all
downstream slicing keys off the folder name.  ``data_scenario_tags`` reads those
identities back.  See
specs/dispatch_scenario_identity_retag.md.
"""

import pandas as pd

from tests._support.result_frames import frame, members, write_lean_parquet
from flextool.scenario_comparison.data_models import DispatchMappings
from flextool.scenario_comparison.db_reader import combine_parquet_files
from flextool.scenario_comparison.dispatch_mappings import (
    combine_dispatch_mappings,
    data_scenario_tags,
)


def _multi_mappings(tags: list[str]) -> DispatchMappings:
    df = pd.DataFrame(
        {"scenario": tags, "group": ["elec"] * len(tags)}
    )
    return DispatchMappings(dispatch_groups=members(df))


def test_data_scenario_tags_preserves_folder_order_and_dedups():
    # Comparison: folders [base_1, S2_Dry_1, S2_Normal_1] hold tags
    # [base, S2_Dry, S2_Normal]; order (= folder concat order) is preserved.
    mappings = _multi_mappings(["base", "S2_Dry", "S2_Normal"])
    assert data_scenario_tags(mappings) == ["base", "S2_Dry", "S2_Normal"]


def test_data_scenario_tags_dedups_repeated_rows():
    # dispatch_groups may carry several rows per scenario (one per group);
    # tags collapse to first-seen order.
    mappings = _multi_mappings(["S2_Dry", "S2_Dry", "S3_Dry"])
    assert data_scenario_tags(mappings) == ["S2_Dry", "S3_Dry"]


def test_data_scenario_tags_empty_when_no_data():
    assert data_scenario_tags(DispatchMappings()) == []


# --- Load-boundary re-tag: two folders, same model scenario, stay distinct ---

def _ts_frame(tag: str) -> pd.DataFrame:
    """A time-series frame tagged *tag* on the column scenario level."""
    cols = pd.MultiIndex.from_tuples(
        [(tag, "unitA", "nodeA")], names=["scenario", "unit", "node"],
    )
    idx = pd.MultiIndex.from_tuples(
        [("p1", 0), ("p1", 1)], names=["period", "time"],
    )
    return pd.DataFrame([[1.0], [2.0]], index=idx, columns=cols)


def test_combine_parquet_files_retags_columns_to_folder(tmp_path):
    # Two folders A_1 and A_2 both hold data tagged with the model name 'A'.
    files = []
    for folder in ("A_1", "A_2"):
        d = tmp_path / folder
        d.mkdir()
        path = d / "unit_outputNode_dt_ee.parquet"
        write_lean_parquet(_ts_frame("A"), path)
        files.append((folder, path))

    combined = combine_parquet_files(
        {"unit_outputNode_dt_ee.parquet": files}, num_scenarios=2,
    )
    df = frame(combined["unit_outputNode_dt_ee"])
    # The two folders survive as DISTINCT scenario identities (not merged
    # under the shared model tag 'A'), keyed by folder name.
    assert set(df.columns.get_level_values("scenario")) == {"A_1", "A_2"}
    assert "A" not in df.columns.get_level_values("scenario")


def test_combine_parquet_files_noop_when_tag_equals_folder(tmp_path):
    # DB/CLI path: folder name already equals the in-data tag → re-tag is a
    # no-op and the scenario level is preserved verbatim.
    files = []
    for folder in ("A", "B"):
        d = tmp_path / folder
        d.mkdir()
        path = d / "unit_outputNode_dt_ee.parquet"
        write_lean_parquet(_ts_frame(folder), path)
        files.append((folder, path))
    combined = combine_parquet_files(
        {"unit_outputNode_dt_ee.parquet": files}, num_scenarios=2,
    )
    assert set(
        frame(combined["unit_outputNode_dt_ee"]).columns.get_level_values("scenario")
    ) == {"A", "B"}


def test_combine_dispatch_mappings_retags_rows_to_folder(tmp_path):
    # Two folders both tagged model scenario 'A'; nodeGroupDispatch carries
    # scenario as a row column.
    for folder in ("A_1", "A_2"):
        d = tmp_path / folder
        d.mkdir()
        df = pd.DataFrame({"scenario": ["A"], "group": ["elec"]})
        write_lean_parquet(df, d / "nodeGroupDispatch.parquet", index=False)

    scenario_folders = {"A_1": str(tmp_path), "A_2": str(tmp_path)}
    mappings = combine_dispatch_mappings(scenario_folders, "")

    # Both folders present as distinct identities; each slices independently.
    assert data_scenario_tags(mappings) == ["A_1", "A_2"]
    assert mappings.get_for_scenario("dispatch_groups", "A_1") is not None
    assert mappings.get_for_scenario("dispatch_groups", "A_2") is not None
    assert mappings.get_for_scenario("dispatch_groups", "A") is None


def test_damaged_files_of_a_scenario_are_left_out_and_named(tmp_path, capsys):
    """A damaged file, also one that polars panics on (its ``PanicException`` is no ``Exception``), is named on the console and the
    comparison goes on with the others."""
    files = []
    for folder in ("A", "B"):
        (tmp_path / folder).mkdir()
        files.append((folder, tmp_path / folder / "unit_outputNode_dt_ee.parquet"))
        write_lean_parquet(_ts_frame(folder), files[-1][1])
        for name in ("nodeGroupDispatch", "group_node"):
            write_lean_parquet(pd.DataFrame({"scenario": [folder], "group": ["elec"]}), tmp_path / folder / f"{name}.parquet", index=False)
    for name in ("unit_outputNode_dt_ee", "group_node"):
        (tmp_path / "B" / f"{name}.parquet").write_bytes(b"PAR1 no table PAR1")
    combined = combine_parquet_files({"unit_outputNode_dt_ee.parquet": files}, num_scenarios=2)
    assert set(frame(combined["unit_outputNode_dt_ee"]).columns.get_level_values("scenario")) == {"A"}
    mappings = combine_dispatch_mappings({"A": str(tmp_path), "B": str(tmp_path)}, "")
    assert data_scenario_tags(mappings) == ["A", "B"] and mappings.group_node["scenario"].to_list() == ["A"]
    said = capsys.readouterr().out
    assert "unit_outputNode_dt_ee.parquet for scenario B" in said and "group_node.parquet" in said


def test_a_panic_of_polars_leaves_a_file_out(tmp_path, capsys, monkeypatch):
    import polars as pl

    (tmp_path / "A").mkdir()
    path = tmp_path / "A" / "unit_outputNode_dt_ee.parquet"
    write_lean_parquet(_ts_frame("A"), path)

    def panic(*_args, **_kwargs):
        raise pl.exceptions.PanicException("index out of bounds")

    monkeypatch.setattr(pl, "read_parquet", panic)
    assert combine_parquet_files({path.name: [("A", path)]}, num_scenarios=1) == {}
    assert "is damaged: index out of bounds" in capsys.readouterr().out
