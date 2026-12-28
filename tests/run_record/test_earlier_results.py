"""Results of a format that this FlexTool no longer reads (before 4.8.0) are refused everywhere: the run record's rule,
the stamp every written result carries, and the two readers that read a folder without the GUI's list."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from flextool.update_flextool.install_info import flextool_version_label
from flextool.run_options import RunOptions
from flextool.run_record import (
    OLDEST_READABLE_FORMAT,
    RESULTS_FORMAT,
    EarlierResultsError,
    RunRecorder,
    later_version_warning,
    read_status_file,
    check_results_format,
    results_usable,
    unusable_code,
    unusable_reason,
    write_status_atomic,
)

REFUSAL = "FlexTool cannot plot results from an earlier FlexTool version"


def _record(version: str | None = "4.7.2", results_format: int | None = None) -> dict:
    """A succeeded run that wrote its parquet, as FlexTool *version* records it."""
    outputs: dict = {"parquet_state": "written", "written_at": "2026-10-01T10:00:00+02:00", "by": "run"}
    if results_format is not None:
        outputs["results_format"] = results_format
    status: dict = {"state": "succeeded", "outputs": outputs}
    if version is not None:
        status["versions"] = {"flextool": version}
    return status


def test_the_results_formats() -> None:
    """4.8.4 writes format 3 and reads format 2 too.  4.8.0-4.8.3 know format 2, so they warn of a folder of 4.8.4
    (``test_later_results``)."""
    assert (RESULTS_FORMAT, OLDEST_READABLE_FORMAT) == (3, 2)


def test_a_record_without_a_results_format_is_from_an_earlier_flextool() -> None:
    status = _record("4.7.2")
    assert results_usable(status) is False
    assert unusable_code(status) == "earlier_version"
    assert unusable_reason(status) == (f"{REFUSAL}: written by FlexTool 4.7.2, this is FlexTool {flextool_version_label()}; "
                                       "re-run the scenario")


def test_a_record_naming_no_version_gives_the_range_of_its_format() -> None:
    assert unusable_reason(_record(None)) == (f"{REFUSAL}: written by FlexTool before 4.8.0, this is FlexTool "
                                              f"{flextool_version_label()}; re-run the scenario")


def test_the_formats_from_4_8_0_on_are_usable_without_a_word() -> None:
    for status in (_record("4.8.0", results_format=2), _record("4.8.3", results_format=2), _record("4.8.4", results_format=3)):
        assert results_usable(status) is True and unusable_code(status) is None and unusable_reason(status) is None
        assert later_version_warning(status) is None


def test_a_failed_run_in_an_old_folder_keeps_its_own_code() -> None:
    status = {"state": "failed", "outputs": {"parquet_state": "previous_run"}, "versions": {"flextool": "4.7.2"}}
    assert unusable_code(status) == "failed"


def test_a_folder_without_a_record_is_still_offered() -> None:
    assert results_usable(None) is True


# ---------------------------------------------------------------------------------------------------------
# The stamp


def test_a_recorded_run_stamps_the_results_format(tmp_path: Path) -> None:
    folder = tmp_path / "output_parquet" / "base"
    run_options = RunOptions.from_env({})
    rec = RunRecorder.start(
        parquet_dir=folder, input={"db_url": "sqlite:///x.sqlite", "scenario": "base"},
        output={"location": str(tmp_path), "subdir": "base", "work_folder": "/work", "write_methods": ["parquet"]},
        options=[], argv=["cmd_run_flextool"], log_capture="python", launcher="direct", run_options=run_options)
    try:
        rec.outputs_cleared()
        rec.outputs_written()
        rec.finish("succeeded", exit_code=0, error=None)
    finally:
        rec.close()
    status = read_status_file(folder)
    assert status["outputs"]["results_format"] == 3
    assert results_usable(status) is True


def test_rewriting_the_outputs_of_an_old_folder_stamps_the_current_format(tmp_path: Path) -> None:
    """``flextool-write-outputs`` (no recorder) that writes new parquet into a folder with a 4.7 record."""
    from flextool.process_outputs.write_outputs import _note_parquet

    write_status_atomic(tmp_path, _record("4.7.2"))
    _note_parquet(str(tmp_path), written=False)
    _note_parquet(str(tmp_path), written=True)
    status = read_status_file(tmp_path)
    assert status["outputs"]["results_format"] == 3 and status["outputs"]["by"] == "write_outputs"
    assert results_usable(status) is True


# ---------------------------------------------------------------------------------------------------------
# The readers outside the GUI's list


def _old_results_folder(base: Path, name: str) -> Path:
    folder = base / "output_parquet" / name
    folder.mkdir(parents=True)
    capacity = pd.DataFrame([[100.0]], index=pd.Index(["p2020"], name="period"),
                            columns=pd.Index(["coal"], name="unit"))
    from tests._support.result_frames import write_lean_parquet

    write_lean_parquet(pd.concat({name: capacity}, axis=1, names=["scenario"]), folder / "unit_capacity_ed_p.parquet")
    write_status_atomic(folder, _record("4.7.2"))
    return folder


def test_check_results_format_names_the_folder(tmp_path: Path) -> None:
    folder = _old_results_folder(tmp_path, "base")
    with pytest.raises(EarlierResultsError) as info:
        check_results_format(folder)
    assert str(info.value).startswith(f"base: {REFUSAL}: written by FlexTool 4.7.2")
    write_status_atomic(folder, _record("4.8.0", results_format=2))
    assert check_results_format(folder) is None
    assert check_results_format(tmp_path / "no_record") is None


def test_replotting_an_old_folder_is_refused(tmp_path: Path, monkeypatch) -> None:
    import importlib

    wo = importlib.import_module("flextool.process_outputs.write_outputs")

    _old_results_folder(tmp_path, "base")
    read: list[str] = []
    monkeypatch.setattr(wo, "read_lean_parquet", lambda path: read.append(path))
    with pytest.raises(EarlierResultsError, match="written by FlexTool 4.7.2"):
        wo.write_outputs("base", output_location=str(tmp_path), subdir="base", read_parquet_dir=True,
                         write_methods=["plot"],
                         single_result=("unit_capacity_ed_p", "null", "null", "null", "null", "null"))
    assert read == []


def test_a_comparison_with_an_old_member_is_refused(tmp_path: Path) -> None:
    from flextool.scenario_comparison.db_reader import build_scenario_folders_from_dir
    from flextool.scenario_comparison.orchestrator import run

    _old_results_folder(tmp_path, "A")
    new = _old_results_folder(tmp_path, "B")
    write_status_atomic(new, _record("4.8.0", results_format=2))
    folders = build_scenario_folders_from_dir(tmp_path / "output_parquet", ["A", "B"])
    config = tmp_path / "plots.yaml"
    config.write_text("plots: {}\n", encoding="utf-8")
    with pytest.raises(EarlierResultsError, match=f"^A: {REFUSAL}"):
        run(db_url=None, parquet_subdir="", plot_dir=str(tmp_path / "plots"), output_config_path=str(config),
            active_configs=["default"], plot_rows=[0, 167], write_to_xlsx=False, write_dispatch_xlsx=False,
            dispatch_plots=False, scenario_folders=folders)
    assert not (tmp_path / "plots").exists()
