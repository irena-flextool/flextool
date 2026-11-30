"""Results written by a later FlexTool (a higher results format) are offered with a warning naming both versions:
the run record's rule, the two readers that read a folder they are given, and the GUI's once-per-folder notice."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from flextool.run_record import (
    check_results_format,
    later_version_warning,
    results_usable,
    unusable_code,
    write_status_atomic,
)


def _installed() -> str:
    from importlib.metadata import version

    return version("flextool")


def _record(version: str | None = "4.9.0", results_format: int = 3, state: str = "succeeded") -> dict:
    status: dict = {"state": state, "outputs": {"parquet_state": "written", "written_at": "2027-03-01T10:00:00+02:00",
                                                "by": "run", "results_format": results_format}}
    if version is not None:
        status["versions"] = {"flextool": version}
    return status


def _warning(writer: str) -> str:
    return (f"These results were written by a later FlexTool ({writer}; this is FlexTool {_installed()}, results "
            "format 2): FlexTool shows them as far as it can, and some plots or tables may be missing or wrong; "
            "update FlexTool to see them fully")


def test_a_later_format_is_usable_with_a_warning_naming_both_versions() -> None:
    status = _record()
    assert results_usable(status) is True and unusable_code(status) is None
    assert later_version_warning(status) == _warning("FlexTool 4.9.0, results format 3")


def test_a_later_record_naming_no_version_gives_its_format() -> None:
    assert later_version_warning(_record(None)) == _warning("results format 3")


def test_the_current_format_and_unfinished_runs_get_no_warning() -> None:
    assert later_version_warning(_record("4.8.0", 2)) is None
    assert later_version_warning(_record(state="failed")) is None
    assert later_version_warning(_record("4.7.2", 1)) is None
    assert later_version_warning(None) is None


def _later_results_folder(base: Path, name: str) -> Path:
    folder = base / "output_parquet" / name
    folder.mkdir(parents=True)
    capacity = pd.DataFrame([[100.0]], index=pd.Index(["p2020"], name="period"),
                            columns=pd.Index(["coal"], name="unit"))
    from flextool.lean_parquet import write_lean_parquet

    write_lean_parquet(pd.concat({name: capacity}, axis=1, names=["scenario"]), folder / "unit_capacity_ed_p.parquet")
    write_status_atomic(folder, _record())
    return folder


def test_check_results_format_returns_the_warning_naming_the_folder(tmp_path: Path) -> None:
    folder = _later_results_folder(tmp_path, "base")
    assert check_results_format(folder) == f"base: {_warning('FlexTool 4.9.0, results format 3')}"
    write_status_atomic(folder, _record("4.8.0", 2))
    assert check_results_format(folder) is None
    assert check_results_format(tmp_path / "no_record") is None


def test_replotting_a_later_folder_warns_and_reads_on(tmp_path: Path, monkeypatch, caplog) -> None:
    import importlib

    wo = importlib.import_module("flextool.process_outputs.write_outputs")

    _later_results_folder(tmp_path, "base")
    read: list[str] = []

    def stop_reading(path):
        read.append(path)
        raise RuntimeError("read")

    monkeypatch.setattr(wo, "read_lean_parquet", stop_reading)
    with caplog.at_level(logging.WARNING):
        try:
            wo.write_outputs("base", output_location=str(tmp_path), subdir="base", read_parquet_dir=True,
                             write_methods=["plot"],
                             single_result=("unit_capacity_ed_p", "null", "null", "null", "null", "null"))
        except RuntimeError:
            pass
    assert read, "the later folder's tables are read"
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "written by a later FlexTool" in r.message]
    assert len(warnings) == 1 and warnings[0].getMessage().startswith("base: These results")


def test_a_comparison_with_a_later_member_warns(tmp_path: Path, caplog) -> None:
    from flextool.scenario_comparison.db_reader import build_scenario_folders_from_dir
    from flextool.scenario_comparison.orchestrator import run

    _later_results_folder(tmp_path, "A")
    current = _later_results_folder(tmp_path, "B")
    write_status_atomic(current, _record("4.8.0", 2))
    folders = build_scenario_folders_from_dir(tmp_path / "output_parquet", ["A", "B"])
    config = tmp_path / "plots.yaml"
    config.write_text("plots: {}\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        run(db_url=None, parquet_subdir="", plot_dir=str(tmp_path / "plots"), output_config_path=str(config),
            active_configs=["default"], plot_rows=[0, 167], write_to_xlsx=False, write_dispatch_xlsx=False,
            write_to_ods=False, show_plots=False, dispatch_plots=False, scenario_folders=folders)
    texts = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert f"A: {_warning('FlexTool 4.9.0, results format 3')}" in texts
    assert not any(t.startswith("B: ") for t in texts)


def test_the_gui_warns_once_per_folder_per_session(tmp_path: Path) -> None:
    from flextool.gui import scenario_lists

    later = _later_results_folder(tmp_path, "later")
    current = _later_results_folder(tmp_path, "current")
    write_status_atomic(current, _record("4.8.0", 2))
    first = scenario_lists.later_results_warnings([later, current])
    assert first == [f"later: {_warning('FlexTool 4.9.0, results format 3')}"]
    assert scenario_lists.later_results_warnings([later, current]) == []
