"""Two input sources with one file name and same-named scenarios, through the FlexTool window.

The project: ``input_sources/model.sqlite`` (scenarios ``base``, ``high``) and the external ``../../ext/model.sqlite``
(scenario ``base``).  The window numbers them 1 and 2 (scan order: internal first), so the result folders are
``base_1``, ``high_1`` and ``base_2`` (``scenario_key.format_subdir``).  Expected values by hand from that rule:

* the input-source rows are the two paths; unticking the internal one leaves only ``2|base`` available;
* queueing ``base`` of 1, then ``base`` of 1 and of 2: the second ``base`` of 1 is refused, ``base`` of 2 queued;
* the success of ``base_2`` ticks the row (2, base) and writes its finish time there, not on (1, base);
* ▶ of (2, base) selects ``base_2`` in the viewer, ▶ of (1, base) ``base_1``; closing the viewer in comparison
  mode leaves the comparison record alone;
* the post-batch comparison of ``base_1`` and ``base_2`` records ``1|base``, ``2|base`` and its workbook;
* two workbooks ``book.xlsx`` (internal and external) queue two conversions, into two databases;
* Delete of the internal row deletes ``input_sources/model.sqlite`` and keeps the external reference.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_same_named_sources_window.py
--run-gui -n 1
"""
from __future__ import annotations

import gc
import tkinter as tk
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from flextool import project_paths
from flextool.gui import main_window as main_window_module
from flextool.gui.data_models import ScenarioInfo
from flextool.gui.execution_manager import ExecutionManager, JobStatus, JobType
from flextool.gui.main_window import CHECK_OFF, CHECK_ON
from flextool.run_record import write_status_atomic

pytestmark = pytest.mark.gui

INTERNAL = "input_sources/model.sqlite"
EXTERNAL = "../../ext/model.sqlite"
_STAMP = datetime(2026, 12, 22, 14, 2, 40).astimezone().isoformat(timespec="seconds")


def _database(path: Path, scenarios: list[str]) -> None:
    from spinedb_api import import_data

    from flextool._resources import package_data_path
    from flextool.update_flextool.db_handle import open_database_mapping
    from flextool.update_flextool.initialize_database import initialize_database

    initialize_database(str(package_data_path("schemas/spinedb_schema.json")), str(path), verbose=False)
    with open_database_mapping("sqlite:///" + path.as_posix()) as db:
        import_data(db, scenarios=[(s, True, "") for s in scenarios],
                    scenario_alternatives=[(s, "Base") for s in scenarios])
        db.commit_session("scenarios")


def _result_folder(project: Path, folder: str, scenario: str) -> None:
    """A finished run of *scenario* into ``output_parquet/<folder>/``, its record naming the scenario."""
    path = project_paths.parquet_dir(project) / folder
    path.mkdir(parents=True)
    (path / "unit_flow.parquet").write_bytes(b"PAR1")
    write_status_atomic(path, {
        "run_id": f"run-{folder}", "state": "succeeded", "started_at": _STAMP, "finished_at": _STAMP,
        "input": {"scenario": scenario}, "outputs": {"parquet_state": "written", "results_format": 2},
    })


@pytest.fixture
def window(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[main_window_module.MainWindow]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLEXTOOL_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(main_window_module.MainWindow, "_startup", lambda self: None)
    project = tmp_path / "projects" / "P"
    (project / "input_sources").mkdir(parents=True)
    (project / "output_parquet").mkdir()
    (tmp_path / "ext").mkdir()
    _database(project / "input_sources" / "model.sqlite", ["base", "high"])
    _database(tmp_path / "ext" / "model.sqlite", ["base"])
    (project / "settings.yaml").write_text(f"external_refs:\n  model.sqlite: {EXTERNAL}\n", encoding="utf-8")
    try:
        main = main_window_module.MainWindow()
    except tk.TclError:
        pytest.skip("No display available")
    try:
        main.update()
        main._switch_project("P")
        main.update()
        yield main
    finally:
        if main._result_viewer is not None and main._result_viewer.winfo_exists():
            main._result_viewer.destroy()
        main.destroy()
        gc.collect()


def _rows(tree) -> list[tuple]:
    return [tuple(str(v) for v in tree.item(iid, "values")) for iid in tree.get_children()]


def _executed_row(main, number: int, scenario: str) -> str:
    return next(iid for iid in main.executed_tree.get_children()
                if tuple(str(v) for v in main.executed_tree.item(iid, "values")[1:3]) == (str(number), scenario))


def test_two_same_named_sources_through_the_window(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    main = window
    project = tmp_path / "projects" / "P"
    tree = main.input_sources_tree

    # The rows are the sources' paths.
    assert list(tree.get_children()) == [INTERNAL, EXTERNAL]
    assert [r[2] for r in _rows(tree)] == ["1", "2"]

    # Ticking: only the external source -> only its scenario; the settings keep its path.
    tree.set(INTERNAL, "check", CHECK_OFF)
    main._on_input_sources_toggled([INTERNAL])
    assert [r[1:] for r in _rows(main.available_tree)] == [("2", "base")]
    assert main.project_settings.checked_input_sources == [EXTERNAL]
    tree.set(INTERNAL, "check", CHECK_ON)
    main._on_input_sources_toggled([INTERNAL])
    assert sorted(r[1:] for r in _rows(main.available_tree)) == [("1", "base"), ("1", "high"), ("2", "base")]

    # Queue: jobs stay pending (no engine); the execution window is not opened.
    monkeypatch.setattr(ExecutionManager, "start", lambda self: None)
    monkeypatch.setattr(main_window_module.MainWindow, "_open_or_raise_execution_window", lambda self: None)
    told: list[str] = []
    monkeypatch.setattr(main_window_module._execution.message_box, "tell",
                        lambda _parent, title, *text, **_kw: told.append(title))
    scenarios = {(s.source_number, s.name): s for s in main.avail_scenario_mgr.scenarios}
    main._add_scenarios_to_execution([scenarios[(1, "base")]])
    main._add_scenarios_to_execution([scenarios[(1, "base")], scenarios[(2, "base")]])
    jobs = [j for j in main.execution_mgr.get_jobs() if j.job_type == JobType.SCENARIO]
    assert [(j.source_number, j.scenario_name, j.output_subdir) for j in jobs] == [
        (1, "base", "base_1"), (2, "base", "base_2")]
    assert told == ["Some scenarios were skipped"]
    assert jobs[0].source_path == project / "input_sources" / "model.sqlite"
    assert jobs[1].source_path == (tmp_path / "ext" / "model.sqlite").resolve()

    # Run: both finish; the success of base_2 ticks (2, base) and writes its time there.
    _result_folder(project, "base_1", "base")
    _result_folder(project, "base_2", "base")
    job2 = jobs[1]
    job2.status, job2.finish_timestamp = JobStatus.SUCCESS, "22.12.26 15:00"
    main._apply_job_status_change(job2)
    row1, row2 = _executed_row(main, 1, "base"), _executed_row(main, 2, "base")
    assert main.executed_tree.set(row2, "check") == CHECK_ON
    assert main.executed_tree.set(row2, "timestamp") == "22.12.26 15:00"
    assert main.executed_tree.set(row1, "check") == CHECK_OFF
    assert main.executed_tree.set(row1, "timestamp") != "22.12.26 15:00"

    # ▶ opens the viewer on the row's own folder.
    main._open_executed_row(row2)
    viewer = main._result_viewer
    assert viewer is not None
    listbox = viewer._scenario_listbox
    assert [listbox.get(i) for i in listbox.curselection()] == ["base_2"]
    main._open_executed_row(row1)
    assert [listbox.get(i) for i in listbox.curselection()] == ["base_1"]

    # Closing the viewer in comparison mode leaves the comparison record alone.
    main.project_settings.comp_plots_scenarios = ["1|base", "2|base"]
    viewer._mode.set("comparison")
    viewer._on_mode_changed()
    viewer._on_close()
    assert main.project_settings.comp_plots_scenarios == ["1|base", "2|base"]

    # The post-batch comparison's record (on the Tk thread): the folders' keys and the workbook it wrote.
    main.project_settings.comp_plots_scenarios = []
    main._record_auto_comparison(project, ["base_1", "base_2"], True,
                                 "output_plot_comparisons/compare_2_scens.xlsx")
    assert main.project_settings.comp_plots_scenarios == ["1|base", "2|base"]
    assert main.project_settings.comp_excel_scenarios == ["1|base", "2|base"]
    assert main.project_settings.comp_excel_workbook == "output_plot_comparisons/compare_2_scens.xlsx"

    # Two workbooks of one name: two conversions, two databases.
    monkeypatch.setattr(main_window_module.MainWindow, "_xlsx_convert_next", lambda self: None)
    internal_book = project / "input_sources" / "book.xlsx"
    external_book = tmp_path / "ext" / "book.xlsx"
    main._start_xlsx_preconversion([ScenarioInfo("w", 3, "book.xlsx", internal_book),
                                    ScenarioInfo("w", 4, "book.xlsx", external_book)])
    assert main._xlsx_conversion_queue == [("book.xlsx", internal_book), ("book.xlsx", external_book)]
    assert main._xlsx_converting_sources == {internal_book, external_book}
    assert {project_paths.intermediate_db(project, p).name for p in (internal_book, external_book)} == {
        "book.sqlite", "book.external.sqlite"}
    main._xlsx_converting_sources.clear()
    main._xlsx_conversion_queue.clear()

    # Delete the internal row: its file goes, the external reference stays.
    monkeypatch.setattr(main_window_module._source_actions.message_box, "ask", lambda *_a, **_kw: "delete")
    tree.selection_set(INTERNAL)
    main._on_delete_source()
    assert not (project / "input_sources" / "model.sqlite").exists()
    assert main.project_settings.external_refs == {"model.sqlite": EXTERNAL}
    # Source 1's results stay, shown as a retired row of number 1.
    assert sorted(tree.get_children()) == [EXTERNAL, "ghost:1"]
    # Its jobs left the execution list; those of the external source stay.
    assert [j.output_subdir for j in main.execution_mgr.get_jobs() if j.job_type == JobType.SCENARIO] == ["base_2"]
