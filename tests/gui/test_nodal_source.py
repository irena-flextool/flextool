"""nodal-db files as input sources of the window, by the stored file ``tests/input_data/nodal_files/case.duckdb.xz``.

It has six scenarios and the two whole models of ``models.py``, and is at this FlexTool's data version.  The Spine source is
the database that it was converted from (``case.rows``).  Expected by hand: both list the same scenarios; a file that cannot be
run is red, lists none and says why in the words of the loader; a file that a program has open is ▶ until the 2-second check
reads it, without *Refresh*.

Run headless:  env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest tests/gui/test_nodal_source.py --run-gui -n 1
"""
from __future__ import annotations

import contextlib
import lzma
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool import project_package
from flextool.gui import input_facts
from flextool.gui.data_models import ProjectSettings
from flextool.gui.dialogs.add_dialog import AddDialog, _supported_or_tell
from flextool.gui.dialogs.calibrate_dialog import _not_written_to
from flextool.gui.dialogs.plot_settings_picker._discovery import _PickerDiscovery
from flextool.gui.dialogs.source_properties_dialog import source_properties
from flextool.gui.input_sources import InputSourceManager
from flextool.gui.main_window._source_tree import editing_tip
from flextool.gui.settings_io import save_project_settings
from flextool.input_data import nodal
from flextool.source_kinds import EXPERIMENTAL, NODAL, NOT_FOR_NODAL, SQLITE, kind_of_file
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from tests.db_utils import new_db
from tests.gui.window_kit import boxes, column, enabled, make_project, point_at, right_click
from tests.input_data._nodal import PROPERTY, WRITER, change, needs_nodal_db, read_by_flextool, stopped_writer
from tests.input_data.nodal_files.case import rows

needs_nodal_db()

SCENARIOS = ["up", "down", "low_only", "empty", "forecasts", "plan"]
NODAL_KEY, SPINE_KEY = "input_sources/case.duckdb", "input_sources/spine.sqlite"


@pytest.fixture(scope="module")
def stored() -> bytes:
    return lzma.decompress((Path(__file__).parents[1] / "input_data" / "nodal_files" / "case.duckdb.xz").read_bytes())


@pytest.fixture
def project(tmp_path: Path, stored: bytes) -> Path:
    project = make_project(tmp_path)
    (project / "input_sources" / "case.duckdb").write_bytes(stored)
    return project


@pytest.fixture
def file(project: Path) -> Path:
    return project / NODAL_KEY


def _manager(project: Path) -> InputSourceManager:
    return InputSourceManager(project, ProjectSettings())


def _read(project: Path):
    (source,) = _manager(project).refresh()
    return source


@pytest.fixture
def openings(monkeypatch) -> list[tuple[float, float | None]]:
    """``(wait, time limit)`` of each time that FlexTool opens a nodal-db file from now on.  Only a read has a time limit: a look
    whether the file is free has none."""
    seen, opened = [], nodal._open

    def noted(path: Path, wait: float, time_limit: float | None = None):
        seen.append((wait, time_limit))
        return opened(path, wait, time_limit)

    monkeypatch.setattr(nodal, "_open", noted)
    return seen


@contextlib.contextmanager
def _open_in_a_program(file: Path) -> Iterator[None]:
    with subprocess.Popen([sys.executable, "-c", WRITER, str(file)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf-8") as writer:
        assert writer.stdout is not None and writer.stdout.readline() == "open\n"
        yield
        writer.communicate("\n")


# -- the kind, and what a row knows ------------------------------------------------------------------------------


def test_the_content_tells_the_kind(tmp_path, stored):
    (tmp_path / "a.sqlite").write_bytes(stored)
    (tmp_path / "b.duckdb").write_text("no database")
    (tmp_path / "c.db").write_bytes(stored)
    assert kind_of_file(tmp_path / "a.sqlite") is NODAL
    assert kind_of_file(tmp_path / "b.duckdb") is NODAL         # listed, and its row says what is wrong
    assert not kind_of_file(tmp_path / "c.db").listed
    assert kind_of_file(tmp_path / "gone.sqlite") is SQLITE


def test_a_file_that_runs(project, file):
    source = _read(project)
    assert (source.status, source.scenarios, source.data_version, source.reason) == ("ok", SCENARIOS, FLEXTOOL_DB_VERSION, "")
    assert source.version_mark == ""
    change(file)                                                # (nothing holds it open)


def test_a_file_that_was_replaced_is_read_again(project, file, tmp_path, stored):
    manager = _manager(project)
    manager.refresh()
    (tmp_path / "new.duckdb").write_bytes(stored)
    change(tmp_path / "new.duckdb", "update scenario set name = 'renamed' where name = 'up'")
    os.replace(tmp_path / "new.duckdb", file)
    (source,) = manager.refresh()
    assert source.scenarios == ["renamed", *SCENARIOS[1:]]


@pytest.mark.parametrize("version, status", [(FLEXTOOL_DB_VERSION - 1, "old"), (999, "newer")])
def test_a_file_at_another_data_version(project, file, version, status):
    change(file, PROPERTY.format(version, "template_version"))
    source = _read(project)
    assert (source.status, source.scenarios, source.version_mark) == (status, [], f" (v{version})")
    assert str(version) in source.reason and ("convert the Spine database again" in source.reason) == (status == "old")


def test_files_that_cannot_be_read(project, file):
    change(file, PROPERTY.format(14, "schema_version"))
    source = _read(project)
    assert (source.status, source.scenarios) == ("error", []) and "version 14 of nodal-db's schema" in source.reason
    file.write_bytes(file.read_bytes()[:5000])
    assert "is damaged or not complete" in _read(project).reason
    file.write_text("no database")
    source = _read(project)
    assert (source.status, source.reason) == ("error", "case.duckdb is not a nodal-db file, or it is damaged.")


def test_without_nodal_db_the_row_says_how_to_install_it(project, monkeypatch):
    monkeypatch.setitem(sys.modules, "nodal_db", None)
    source = _read(project)
    assert source.status == "error" and 'pip install "flextool[nodal]"' in source.reason


def test_an_open_file_is_read_when_it_is_free(project, file):
    manager = _manager(project)
    with _open_in_a_program(file):
        (source,) = manager.refresh()
        assert (source.status, source.scenarios) == ("editing", [])
        assert not manager.read_again(source)
    assert manager.read_again(source)
    assert (source.status, source.scenarios) == ("ok", SCENARIOS)


def test_a_file_that_flextool_reads_elsewhere_is_not_said_to_be_open_in_another_program(project, file, tmp_path, monkeypatch, openings):
    """The AI assistant reads it, say, for longer than each of the others waits."""
    from flextool.assistant.errors import ToolError
    from flextool.assistant.inputs import _db

    monkeypatch.setattr(_db, "SQLITE_TIMEOUT_S", 0.2)
    save_project_settings(project, ProjectSettings())
    manager = _manager(project)
    with read_by_flextool(file):
        (source,) = manager.refresh()
        assert (source.status, source.scenarios, manager.locked) == ("editing", [], set())
        assert editing_tip(source) == ("FlexTool is still reading case.duckdb for something else. Its scenarios are listed when that "
                                       "is done; their ticks are kept.")
        openings.clear()
        assert not manager.read_again(source) and openings == [(0, None)]  # (the window does not wait at each look)
        with pytest.raises(input_facts.DatabaseBusy, match=r"^FlexTool is still reading case\.duckdb for something else\. Try again"):
            input_facts.scenarios(file)
        with pytest.raises(project_package.PackageError, match=r"^FlexTool is still reading case\.duckdb for something else\. Export"):
            project_package.export_project(project, tmp_path / "p.zip")
        with pytest.raises(ToolError, match=r'^FlexTool is still reading the input database "case\.duckdb" for something else\.'):
            _db.load_uncached(file)
    assert manager.read_again(source) and (source.status, source.scenarios, source.reason) == ("ok", SCENARIOS, "")


def test_a_link_to_a_file_elsewhere(project, file, tmp_path):
    """Its row, its package and the AI assistant, also of the changes beside the file behind the link."""
    from flextool.assistant.inputs._db import load_uncached

    save_project_settings(project, ProjectSettings())
    elsewhere = tmp_path / "data" / "m.duckdb"
    elsewhere.parent.mkdir()
    file.rename(elsewhere)
    try:
        file.symlink_to(elsewhere)
    except OSError:
        pytest.skip("this system lets the user make no symbolic links")
    assert (_read(project).status, _read(project).scenarios) == ("ok", SCENARIOS)
    assert list(load_uncached(file).data.whole.scenarios) == SCENARIOS
    assert project_package.export_project(project, tmp_path / "p.zip").db_versions == {NODAL_KEY: FLEXTOOL_DB_VERSION}
    stopped_writer(elsewhere)
    assert _read(project).scenarios == [*SCENARIOS[:-1], "plan_b"]
    with pytest.raises(project_package.PackageError) as refused:
        project_package.export_project(project, tmp_path / "q.zip")
    assert f"m.duckdb.wal, beside {elsewhere}, to which case.duckdb is a link, has changes" in str(refused.value)


def test_an_external_file(tmp_path, stored):
    project = make_project(tmp_path)
    (tmp_path / "outside.duckdb").write_bytes(stored)
    manager = InputSourceManager(project, ProjectSettings())
    manager.add_external_ref(tmp_path / "outside.duckdb")
    (source,) = manager.refresh()
    assert (source.kind, source.status, source.scenarios) == (NODAL, "ok", SCENARIOS)
    assert manager.copy_external_to_project("outside.duckdb")[1] is None
    (source,) = manager.refresh()
    assert (source.external_rel_path, source.scenarios) == (None, SCENARIOS)


def test_the_network_graph_has_the_names_of_the_spine_database(file, tmp_path):
    new_db(tmp_path / "spine.sqlite", **rows())
    found, expected = input_facts.network(file), input_facts.network(tmp_path / "spine.sqlite")
    assert sorted(found.nodes) == sorted(expected.nodes) and found.located == expected.located


# -- beside the list -------------------------------------------------------------------------------------------------


def test_the_plot_settings_find_every_source_of_the_project(project, tmp_path, stored):
    """The external Spine file too, which no search of the two folders of the project finds."""
    new_db(tmp_path / "outside.sqlite", entities=[("node", ("n",))])
    settings = ProjectSettings(external_refs={"outside.sqlite": "../../outside.sqlite"})
    save_project_settings(project, settings)
    found = _PickerDiscovery._discover_input_dbs(SimpleNamespace(_settings_path=project / "plot_settings.yaml"))
    assert [path.name for path in found] == ["case.duckdb", "outside.sqlite"]
    names = [input_facts.plot_names(path) for path in found]
    assert names[1].entities["node"] == ("n",) and len(names[0].entities["node"]) > 1


def test_properties(project, file):
    manager = _manager(project)
    (source,) = manager.refresh()
    shown = dict(source_properties(source, manager))
    assert (shown["Type"], shown["Data version"], shown["Scenarios"]) == ("nodal-db file", f"{FLEXTOOL_DB_VERSION} (current)", "6")
    assert shown["Use"] == EXPERIMENTAL
    change(file, PROPERTY.format(FLEXTOOL_DB_VERSION - 1, "template_version"))
    (source,) = manager.refresh()
    shown = dict(source_properties(source, manager))
    assert shown["Data version"].startswith(str(FLEXTOOL_DB_VERSION - 1)) and shown["Problem"] == source.reason


def test_a_package_carries_the_file(project, file, tmp_path):
    save_project_settings(project, ProjectSettings())
    manifest = project_package.export_project(project, tmp_path / "p.zip")
    assert manifest.db_versions == {NODAL_KEY: FLEXTOOL_DB_VERSION}
    project_package.import_project(tmp_path / "p.zip", project.parent, "Unpacked")
    assert (project.parent / "Unpacked" / NODAL_KEY).read_bytes() == file.read_bytes()
    assert _read(project.parent / "Unpacked").scenarios == SCENARIOS
    manifest.db_versions[NODAL_KEY] = FLEXTOOL_DB_VERSION - 1
    assert "its scenarios do not run" in project_package.version_messages(manifest)[1][0]
    with _open_in_a_program(file), pytest.raises(project_package.PackageError, match="open in another program"):
        project_package.export_project(project, tmp_path / "q.zip")
    Path(f"{file}.wal").write_bytes(b"")
    with pytest.raises(project_package.PackageError, match="puts all of them into the file. Then export again"):
        project_package.export_project(project, tmp_path / "q.zip")


def test_the_changes_beside_the_file_are_seen(project, file):
    assert _read(project).scenarios == SCENARIOS
    before = file.stat()
    stopped_writer(file)
    os.utime(file, ns=(before.st_atime_ns, before.st_mtime_ns))  # (only the second file tells of the change)
    assert _read(project).scenarios == [*SCENARIOS[:-1], "plan_b"]


def test_the_assistant_sees_the_changes_beside_the_file(file):
    from flextool.assistant.inputs._db import source_key

    before = source_key(file)
    file.with_name("case.duckdb.wal").write_bytes(b"x")
    assert source_key(file) != before


def test_a_file_that_is_gone(project, file, tmp_path):
    manager = _manager(project)
    (source,) = manager.refresh()
    file.rename(tmp_path / "away.duckdb")
    manager._read_source(source)
    assert (source.status, source.reason) == ("error", "case.duckdb is not there any more.")


def test_a_file_that_takes_too_long_to_read(project, file, monkeypatch, openings):
    monkeypatch.setattr(input_facts, "READ_LIMIT_S", 0.5)
    monkeypatch.setattr(nodal, "_check_version", lambda *_: time.sleep(0.8))
    source = _read(project)
    assert source.status == "error" and "was not read within 0.5 seconds" in source.reason
    again = _read(project)
    assert (again.status, again.reason) == ("error", source.reason)
    assert [limit for _, limit in openings if limit is not None] == [0.5]  # (read once: the second look gives the kept error)


# -- the window --------------------------------------------------------------------------------------------------------


def _tip(window, key: str) -> str:
    point_at(window.input_sources_tree, key, "name")
    window.update()
    tip = window._input_status_tip
    return tip.winfo_children()[0].cget("text") if tip is not None else ""


@pytest.mark.gui
def test_the_rows_and_what_is_offered(project, file, open_window):
    new_db(project / SPINE_KEY, **rows())
    window = open_window("P")
    sources = window.input_sources_tree
    assert [sources.set(key, "status") for key in (NODAL_KEY, SPINE_KEY)] == ["✓", "✓"]
    listed = list(zip(column(window.available_tree, "scenario_name"), column(window.available_tree, "source_num")))
    assert sorted(listed) == sorted((name, number) for name in SCENARIOS for number in ("1", "2"))
    assert _tip(window, NODAL_KEY) == f"nodal-db file, FlexTool data version {FLEXTOOL_DB_VERSION}. {EXPERIMENTAL}"

    sources.selection_set(NODAL_KEY)
    window.update()
    assert (enabled(window.edit_source_btn), enabled(window.convert_source_btn), enabled(window.delete_source_btn)) == (
        False, True, True)
    assert window._edit_tip.text == f"{NOT_FOR_NODAL}."
    menu = right_click(sources, NODAL_KEY, "name")
    states = {menu.entrycget(i, "label"): str(menu.entrycget(i, "state")) for i in range(menu.index("end") + 1)
              if menu.type(i) == "command"}
    menu.unpost()
    off = ["Edit", "Upgrade", "Database extensions…", "Freeze database…", f"({NOT_FOR_NODAL})"]
    assert [label for label, state in states.items() if state == "disabled"] == off
    with boxes(window, "close") as said:
        window._on_edit_source()
    assert "cannot change it" in said[0]

    sources.selection_set(SPINE_KEY)
    window.update()
    assert enabled(window.edit_source_btn) and window._edit_tip.text == ""


@pytest.mark.gui
def test_scenarios_of_a_file_that_was_replaced_by_an_older_one_do_not_run(project, file, open_window):
    window = open_window("P")
    scenarios = window.input_source_mgr.get_all_scenarios()
    assert window._migrate_sources_before_run(scenarios) == scenarios
    change(file, PROPERTY.format(FLEXTOOL_DB_VERSION - 1, "template_version"))
    with boxes(window, "close") as said:
        assert window._migrate_sources_before_run(scenarios) == []
    assert "These nodal-db files cannot be run" in said[0] and "convert the Spine database again" in said[0]
    assert window.input_sources_tree.set(NODAL_KEY, "status") == "✗"
    assert "convert the Spine database again" in _tip(window, NODAL_KEY)


@pytest.mark.gui
def test_an_open_file_in_the_window(project, file, open_window):
    with _open_in_a_program(file):
        window = open_window("P")
        assert window.input_sources_tree.set(NODAL_KEY, "status") == "▶"
        assert column(window.available_tree, "scenario_name") == []
    window._check_lock_files()
    assert window.input_sources_tree.set(NODAL_KEY, "status") == "✓"
    assert sorted(column(window.available_tree, "scenario_name")) == sorted(SCENARIOS)


@pytest.mark.gui
def test_a_run_is_not_refused_because_flextool_reads_the_file(project, file, open_window):
    window = open_window("P")
    scenarios = window.input_source_mgr.get_all_scenarios()
    os.utime(file)  # (so that what the window knows of it is read again)
    with read_by_flextool(file):
        assert window._sqlite_sources_not_current(scenarios) == {}


@pytest.mark.gui
def test_a_file_without_a_listed_suffix_is_not_added(open_window, tmp_path, stored):
    window = open_window()
    (tmp_path / "model.db").write_bytes(stored)
    with boxes(window, "close") as said:
        assert not _supported_or_tell(window, tmp_path / "model.db")
    assert ".duckdb" in said[0]


def test_the_calibration_window_leaves_the_file_alone():
    assert _not_written_to(SimpleNamespace(is_xlsx=False, only_read=True))
    assert not _not_written_to(SimpleNamespace(is_xlsx=False, only_read=False))


def test_a_copy_of_the_project_folder_has_the_file(project, tmp_path):
    shutil.copytree(project, tmp_path / "copy")
    assert _read(tmp_path / "copy").scenarios == SCENARIOS


@pytest.mark.gui
def test_a_copy_is_made_of_a_complete_file_only(project, file, open_window, tmp_path, stored, monkeypatch):
    window = open_window("P")
    monkeypatch.setattr(window, "wait_window", lambda *_: None)  # (the dialog waits for its own end)
    dialog = AddDialog(window, project)
    (tmp_path / "new").mkdir()
    new = tmp_path / "new" / "other.duckdb"
    new.write_bytes(stored)
    there = project / "input_sources" / "other.duckdb"
    with _open_in_a_program(new), boxes(window, "close") as said:
        assert dialog._copy_files([new]) == []
    assert "other.duckdb is open in another program" in said[0]
    wal = stopped_writer(new)
    with boxes(window, "close") as said:
        assert dialog._copy_files([new]) == []
    assert "other.duckdb is not complete: other.duckdb.wal, beside it, has changes" in said[0] and not there.exists()
    change(new, "checkpoint")  # (what nodal-db does when it saves; to open and close the file is not enough)
    assert not wal.exists()
    there.with_name("other.duckdb.wal").write_bytes(b"of a file that is gone")
    assert dialog._copy_files([new]) == ["other.duckdb"]
    assert list(input_facts.scenarios(there)) == [*SCENARIOS[:-1], "plan_b"]
    assert not there.with_name("other.duckdb.wal").exists()
    dialog.destroy()


@pytest.mark.gui
def test_the_second_file_goes_with_the_first(project, file, open_window):
    wal = stopped_writer(file)
    window = open_window("P")
    window._move_to_converted(file, project / "converted")
    assert sorted(path.name for path in (project / "converted").iterdir()) == [file.name, wal.name]
    assert not file.exists() and not wal.exists()
    (project / "converted" / file.name).rename(file)
    (project / "converted" / wal.name).rename(wal)
    window._refresh_input_sources()
    window.input_sources_tree.selection_set(NODAL_KEY)
    window.update()
    with boxes(window, "delete"):
        window.delete_source_btn.invoke()
    assert not file.exists() and not wal.exists()


@pytest.mark.gui
def test_a_run_of_a_file_that_is_gone_names_it(project, file, open_window, tmp_path):
    window = open_window("P")
    scenarios = window.input_source_mgr.get_all_scenarios()
    file.rename(tmp_path / "away.duckdb")
    with boxes(window, "close") as said:
        assert window._migrate_sources_before_run(scenarios) == []
    assert "case.duckdb is not there any more." in said[0] and "Errno" not in said[0]
