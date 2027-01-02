"""A source in ``input_sources/`` that is a symbolic link to a file that others use too.  Replacing, deleting, moving and keeping it as
a backup act on the link: the file behind it, and what a program keeps beside that file, have every byte afterwards.

Expected by hand: the shared folder is the same before and after, whatever the window does with the project's own folder."""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool import project_package
from flextool.gui import source_copy
from flextool.gui.data_models import ProjectSettings
from flextool.gui.dialogs import add_dialog, migration_consent_dialog
from flextool.gui.input_sources import FrozenMigration, InputSourceManager
from flextool.gui.main_window import _conversion, _source_actions
from flextool.gui.settings_io import save_project_settings
from flextool.update_flextool import FLEXTOOL_DB_VERSION
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.frozen import migrate_copy, read_db_version_ro
from tests.db_utils import json_to_db
from tests.gui.window_kit import make_project

#: A file name and the one that a program keeps beside it.
KINDS = [("m.sqlite", "m.sqlite-journal"), ("m.sqlite", "m.sqlite-wal"), ("m.duckdb", "m.duckdb.wal")]
#: The first bytes of a DuckDB file, which tell a nodal-db file, and a text to tell one file from another.
NODAL = b"checksumDUCK"
SEED = Path(__file__).parents[1] / "update_flextool" / "data" / "v75_seed_stoch_two_period.json"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "shared").mkdir()
    return make_project(tmp_path)


@pytest.fixture(params=KINDS, ids=[side for _, side in KINDS])
def names(request) -> tuple[str, str]:
    return request.param


def _link(link: Path, to: Path) -> Path:
    try:
        link.symlink_to(to)
    except OSError:
        pytest.skip("this system lets the user make no symbolic links")
    return link


@pytest.fixture
def link(project: Path, names, tmp_path: Path) -> Path:
    """The source, a link to the file of the same name in ``shared``; each of the two has a second file beside it."""
    name, side = names
    (tmp_path / "shared" / name).write_bytes(NODAL + b" shared")
    (tmp_path / "shared" / side).write_bytes(b"changes of another program")
    (project / "input_sources" / side).write_bytes(b"left here")
    return _link(project / "input_sources" / name, tmp_path / "shared" / name)


def _bytes(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def _contents(folder: Path) -> dict[str, object]:
    """What is in the folder by name: the target of a link, the bytes of a file."""
    return {path.name: Path(os.readlink(path).removeprefix("\\\\?\\")) if path.is_symlink() else path.read_bytes() for path in folder.iterdir()}


# -- replacing it by another file: the Add dialog


@pytest.fixture
def add(project: Path, monkeypatch):
    """``AddDialog._copy_files`` of the project, without the window; the user answers "Replace".  ``asked`` has the questions."""
    monkeypatch.setattr(source_copy, "_why_not_whole", lambda *_: "")       # (the files are made up)
    host = SimpleNamespace(_input_dir=project / "input_sources", files_to_convert=[], files_to_update_xlsx=[], asked=[], told=[])
    monkeypatch.setattr(add_dialog.message_box, "ask", lambda _parent, _title, *text, **_: host.asked.append(" ".join(text)) or "replace")
    monkeypatch.setattr(add_dialog.message_box, "tell", lambda _parent, *text, **_: host.told.append(" ".join(text)))
    host.copy = lambda path: add_dialog.AddDialog._copy_files(host, [path])
    return host


@pytest.fixture
def new(names, tmp_path: Path) -> Path:
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / names[0]).write_bytes(NODAL + b" new")
    return tmp_path / "new" / names[0]


def test_replace_takes_the_link_away(project, names, link, add, new, tmp_path):
    before = _bytes(tmp_path / "shared")
    assert add.copy(new) == [names[0]]
    assert _contents(project / "input_sources") == {names[0]: NODAL + b" new"}
    assert _bytes(tmp_path / "shared") == before
    assert len(add.asked) == 1 and f"a link to {os.path.realpath(tmp_path / 'shared' / names[0])}, which stays as it is" in add.asked[0]


def test_replace_of_a_link_that_leads_nowhere(project, names, link, add, new, tmp_path):
    (tmp_path / "shared" / names[0]).unlink()
    before = _bytes(tmp_path / "shared")
    assert add.copy(new) == [names[0]]
    assert len(add.asked) == 1
    assert _contents(project / "input_sources") == {names[0]: NODAL + b" new"} and _bytes(tmp_path / "shared") == before


@pytest.mark.parametrize("chosen", ["the link", "the file behind it"])
def test_a_link_is_replaced_by_a_copy_of_its_own_file(project, names, link, add, tmp_path, chosen):
    before = _bytes(tmp_path / "shared")
    assert add.copy(link if chosen == "the link" else tmp_path / "shared" / names[0]) == [names[0]]
    assert _contents(project / "input_sources") == {names[0]: NODAL + b" shared"} and _bytes(tmp_path / "shared") == before


def test_a_copy_that_fails_leaves_the_link(project, names, link, add, new, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")

    before = _contents(project / "input_sources")
    monkeypatch.setattr("shutil.copy2", full)
    assert add.copy(new) == [] and "No space left" in add.told[0]
    assert _contents(project / "input_sources") == before


def test_a_file_that_is_no_link_loses_what_was_beside_the_old_one(project, names, add, new):
    """SQLite takes the journal of the old file for one of the new file, and damages it."""
    for name in names:
        (project / "input_sources" / name).write_bytes(NODAL + b" old")
    assert add.copy(new) == [names[0]]
    assert _contents(project / "input_sources") == {names[0]: NODAL + b" new"} and "link" not in add.asked[0]


def test_a_new_file_does_not_take_the_name_of_a_link_that_leads_nowhere(project, names, link, add, tmp_path):
    (tmp_path / "shared" / names[0]).unlink()
    assert not add_dialog._check_new_name(None, "m", link)
    assert "is already in this project's input sources" in add.told[0]


# -- deleting it


@pytest.mark.parametrize("away", [False, True], ids=["", "the file behind it is away"])
def test_delete_takes_the_link_away(project, names, link, tmp_path, monkeypatch, away):
    manager = InputSourceManager(project, ProjectSettings())
    source, = manager.scan_input_sources()
    if away:
        (tmp_path / "shared" / names[0]).unlink()
    before = _bytes(tmp_path / "shared")
    monkeypatch.setattr(_source_actions, "get_projects_dir", lambda: project.parent)
    monkeypatch.setattr(_source_actions.message_box, "ask", lambda *_, **__: "delete")
    host = SimpleNamespace(input_source_mgr=manager, current_project=project.name, project_settings=ProjectSettings(), execution_mgr=None,
                           _get_selected_sources=lambda: [(source, None)], _refresh_input_sources=lambda: None,
                           _prune_dangling_scenario_state=lambda: False)
    _source_actions.SourceActionsMixin._on_delete_source(host)
    assert _contents(project / "input_sources") == {} and _bytes(tmp_path / "shared") == before


# -- moving it, and keeping it as a backup: the conversions


@pytest.fixture
def converter(project: Path, monkeypatch):
    """The conversions of the window on the project; ``answer`` is the user's to a name that is taken."""
    monkeypatch.setattr(_conversion, "get_projects_dir", lambda: project.parent)
    host = SimpleNamespace(current_project=project.name, answer="rename", _refresh_input_sources=lambda: None,
                           _backup_with_hash=_conversion.ConversionMixin._backup_with_hash)
    host._ask_file_conflict = lambda _path: host.answer
    for name in ("_resolve_file_conflict", "_move_to_converted", "_conversion_finished"):
        setattr(host, name, getattr(_conversion.ConversionMixin, name).__get__(host))
    return host


@pytest.mark.parametrize("away", [False, True], ids=["", "the file behind it is away"])
def test_the_backup_of_a_link_is_the_link(project, names, link, converter, tmp_path, away):
    name, side = names
    if away:
        (tmp_path / "shared" / name).unlink()
    before = _bytes(tmp_path / "shared")
    assert converter._resolve_file_conflict(link)
    backup, = (path for path in (project / "input_sources").iterdir() if path.is_symlink())
    assert backup.name.startswith("m.") and backup.name.endswith(f".backup{link.suffix}")
    assert _contents(project / "input_sources") == {backup.name: tmp_path / "shared" / name,
                                                    backup.name + side.removeprefix(name): b"left here"}
    assert _bytes(tmp_path / "shared") == before


@pytest.mark.parametrize("there", ["nothing", "a link", "a link that leads nowhere"])
def test_a_converted_link_is_moved_as_a_link(project, names, link, converter, tmp_path, there):
    name, side = names
    converter.answer = "overwrite"
    (project / "converted").mkdir()
    if there != "nothing":
        (tmp_path / "shared" / "earlier").mkdir()
        earlier = tmp_path / "shared" / "earlier" / name
        if there == "a link":
            earlier.write_bytes(b"of an earlier conversion")
        _link(project / "converted" / name, earlier)
        earlier.with_name(side).write_bytes(b"changes to that")
        before_earlier = _bytes(earlier.parent)
    before = {name: (tmp_path / "shared" / name).read_bytes() for name in names}
    converter._conversion_finished(True, link, project / "input_sources" / "m.xlsx")
    assert _contents(project / "converted") == {name: tmp_path / "shared" / name, side: b"left here"}
    assert _contents(project / "input_sources") == {}
    assert {name: (tmp_path / "shared" / name).read_bytes() for name in names} == before
    assert there == "nothing" or _bytes(earlier.parent) == before_earlier


@pytest.mark.parametrize("answer", ["overwrite", "rename"])
@pytest.mark.parametrize("leads", ["to the file", "to the file by another link", "to a link"])
def test_a_link_to_the_file_of_its_name_in_converted(project, converter, tmp_path, answer, leads):
    """There is nothing to move: the file is in the folder already, and the link goes."""
    converter.answer = answer
    there = project / "converted" / "m.xlsx"
    there.parent.mkdir()
    if leads == "to a link":
        (tmp_path / "shared" / "real.xlsx").write_bytes(b"the only one")
        _link(there, tmp_path / "shared" / "real.xlsx")
    else:
        there.write_bytes(b"the only one")
    target = there
    if leads == "to the file by another link":
        target = _link(tmp_path / "shared" / "current.xlsx", there)
    source = _link(project / "input_sources" / "m.xlsx", Path(os.path.relpath(target, project / "input_sources")))
    before = _contents(project / "converted"), _contents(tmp_path / "shared")
    assert converter._move_to_converted(source, there.parent)
    assert (_contents(project / "converted"), _contents(tmp_path / "shared")) == before
    assert there.read_bytes() == b"the only one" and _contents(project / "input_sources") == {}


@pytest.mark.parametrize("answer", ["overwrite", "rename"])
def test_the_link_in_converted_that_leads_to_the_source(project, converter, answer):
    """The file takes the place of the link to it."""
    converter.answer = answer
    source, there = project / "input_sources" / "m.xlsx", project / "converted" / "m.xlsx"
    source.write_bytes(b"the only one")
    there.parent.mkdir()
    _link(there, Path("../input_sources/m.xlsx"))
    assert converter._move_to_converted(source, there.parent)
    assert _contents(project / "converted") == {"m.xlsx": b"the only one"} and _contents(project / "input_sources") == {}


@pytest.mark.parametrize("target", ["real.xlsx", "../../../shared/real.xlsx"], ids=["a neighbour", "outside the project"])
def test_a_relative_link_leads_to_its_file_after_the_move(project, converter, tmp_path, target):
    source = project / "input_sources" / "m.xlsx"
    real = Path(os.path.normpath(source.parent / target))
    real.write_bytes(b"the file")
    _link(source, Path(target))
    assert source.read_bytes() == b"the file"
    assert converter._move_to_converted(source, project / "converted")
    moved = project / "converted" / "m.xlsx"
    assert moved.is_symlink() and os.path.samefile(moved, real) and not os.path.lexists(source)
    assert not os.path.isabs(os.readlink(moved))  # (so it goes along when the project folder is moved)


# -- other places that write a file with a name in input_sources/


def test_an_external_file_is_not_copied_through_a_link_that_leads_nowhere(project, names, link, tmp_path):
    for name in names:
        (tmp_path / "shared" / name).unlink()
    (tmp_path / names[0]).write_bytes(b"external")
    manager = InputSourceManager(project, ProjectSettings(external_refs={names[0]: f"../../{names[0]}"}))
    assert manager.project_path.joinpath(f"../../{names[0]}").resolve() == (tmp_path / names[0]).resolve()
    assert "already exists in input_sources" in str(manager.copy_external_to_project(names[0])[1])
    assert _bytes(tmp_path / "shared") == {} and link.is_symlink()


def test_a_migrated_copy_is_not_written_through_a_link_that_leads_nowhere(project, tmp_path):
    taken = _link(project / "input_sources" / "m_v91.sqlite", tmp_path / "shared" / "m_v91.sqlite")
    entry = FrozenMigration(source_name="m.sqlite", path=project / "input_sources" / "m.sqlite", label="m", frozen_version=90, current_version=90,
                            target_version=91, external=False)
    assert InputSourceManager(project, ProjectSettings()).frozen_copy_path(entry).name == "m_v91_2.sqlite"
    (tmp_path / "frozen.sqlite").write_bytes(b"")
    with pytest.raises(FileExistsError):
        migrate_copy(tmp_path / "frozen.sqlite", taken)
    assert _bytes(tmp_path / "shared") == {}


def test_a_package_has_the_changes_beside_the_database_behind_a_link(project, tmp_path):
    """Those of a program that is writing: SQLite keeps them in ``m.sqlite-wal`` beside the file itself."""
    save_project_settings(project, ProjectSettings())
    shared = tmp_path / "shared" / "m.sqlite"
    _link(project / "input_sources" / "m.sqlite", shared)
    with closing(sqlite3.connect(shared, isolation_level=None)) as writer:
        writer.execute("pragma journal_mode = wal")
        writer.execute("create table of_the_program(a)")
        assert shared.with_name("m.sqlite-wal").stat().st_size
        project_package.export_project(project, tmp_path / "p.zip")
    project_package.import_project(tmp_path / "p.zip", project.parent, "Unpacked")
    with closing(sqlite3.connect(project.parent / "Unpacked" / "input_sources" / "m.sqlite")) as unpacked:
        assert unpacked.execute("select name from sqlite_master").fetchall() == [("of_the_program",)]


# -- upgrading it: the question before, the row in the list


@pytest.fixture
def old_database(tmp_path: Path) -> Path:
    """A database one data version behind, in ``shared``."""
    path = tmp_path / "shared" / "shared.sqlite"
    path.parent.mkdir(exist_ok=True)
    migrate_database(json_to_db(SEED, path), up_to=FLEXTOOL_DB_VERSION - 1, backup=False)
    return path


def _plan(project: Path, **settings) -> tuple[InputSourceManager, list, list]:
    manager = InputSourceManager(project, ProjectSettings(**settings))
    internal, external, _frozen, notes = manager.plan_db_migrations()
    assert notes == []
    return manager, internal, external


def test_the_upgrade_of_a_linked_file_outside_the_project_is_asked_about(project, old_database, monkeypatch):
    link = _link(project / "input_sources" / "m.sqlite", old_database)
    _manager, internal, external = _plan(project)
    assert internal == [] and external == [("m.sqlite", link, FLEXTOOL_DB_VERSION - 1, FLEXTOOL_DB_VERSION)]
    shown: list[str] = []
    monkeypatch.setattr(migration_consent_dialog.message_box, "ask", lambda _parent, _title, *text, **_: shown.append("\n".join(text)))
    assert migration_consent_dialog.ask_external_migration_consent(None, external) == "cancel"
    assert str(old_database.resolve()) in shown[0] and str(link) not in shown[0]


def test_the_upgrade_of_a_linked_file_inside_the_project_is_not_asked_about(project, old_database):
    (project / "own").mkdir()
    own = old_database.rename(project / "own" / "m.sqlite")
    link = _link(project / "input_sources" / "m.sqlite", own)
    assert _plan(project)[1:] == ([("m.sqlite", link)], [])


def test_a_linked_file_is_copied_into_the_project_in_place_of_the_link(project, old_database, tmp_path):
    """An external source of the same name stays one.  The copy of a read-only file can be written."""
    other = tmp_path / "m.sqlite"
    other.write_bytes(old_database.read_bytes())
    link = _link(project / "input_sources" / "m.sqlite", old_database)
    old_database.chmod(0o444)
    before = _bytes(tmp_path / "shared")
    manager, _internal, external = _plan(project, external_refs={"m.sqlite": "../../m.sqlite"})
    assert [path for _name, path, *_ in external] == [link, other.resolve()]
    assert manager.copy_external_to_project("m.sqlite", link) == (link, None)
    assert _contents(project / "input_sources") == {"m.sqlite": before["shared.sqlite"]} and _bytes(tmp_path / "shared") == before
    assert os.access(link, os.W_OK) and manager.settings.external_refs == {"m.sqlite": "../../m.sqlite"}


def test_a_link_to_a_file_that_is_away_is_listed_with_where_it_leads(project, tmp_path):
    away = tmp_path / "shared" / "away.sqlite"
    link = _link(project / "input_sources" / "m.sqlite", away)
    manager, internal, external = _plan(project)
    source, = manager.refresh()
    assert internal == external == [] and source.status == "error"
    assert source.reason == f"{link} is a link to {away.resolve()}, which is not there."


@pytest.mark.parametrize("mode", ["delete", "wal"])
def test_a_linked_database_that_a_program_writes_is_being_edited(project, old_database, mode):
    _link(project / "input_sources" / "m.sqlite", old_database)
    with closing(sqlite3.connect(old_database, isolation_level=None)) as writer:
        writer.execute(f"pragma journal_mode = {mode}")
        writer.execute("begin immediate")
        writer.execute("create table of_the_program(a)")
        manager = InputSourceManager(project, ProjectSettings())
        assert manager._check_lock(project / "input_sources" / "m.sqlite")
        writer.execute("rollback")
        writer.execute("pragma journal_mode = delete")
    assert not manager._check_lock(project / "input_sources" / "m.sqlite")


def test_an_unfinished_commit_beside_a_linked_file_is_taken_back(project, old_database):
    """What a killed program left: the journal stands beside the file behind the link."""
    before = old_database.read_bytes()
    with closing(sqlite3.connect(old_database, isolation_level=None)) as writer:
        writer.execute("pragma cache_size = 1")
        writer.execute("begin")
        writer.execute("create table of_the_program(a)")
        writer.execute("insert into of_the_program select randomblob(4000) from (select 1 from entity limit 20), (select 1 union select 2)")
        half, journal = old_database.read_bytes(), old_database.with_name("shared.sqlite-journal").read_bytes()
        writer.execute("rollback")
    assert half != before
    old_database.write_bytes(half)
    old_database.with_name("shared.sqlite-journal").write_bytes(journal)
    _link(project / "input_sources" / "m.sqlite", old_database)
    assert len(_plan(project)[2]) == 1 and old_database.read_bytes() == before


@pytest.mark.gui
@pytest.mark.parametrize("answer", ["in_place", "copy_to_project", "cancel"])
def test_the_answer_decides_which_file_the_window_upgrades(project, old_database, tmp_path, open_window, monkeypatch, answer):
    save_project_settings(project, ProjectSettings())
    link = _link(project / "input_sources" / "m.sqlite", old_database)
    before = _contents(tmp_path / "shared")
    asked: list[list] = []
    monkeypatch.setattr(_source_actions, "ask_external_migration_consent", lambda _window, files: asked.append(files) or answer)
    main = open_window(project.name)
    assert [name for name, *_ in asked[0]] == ["m.sqlite"]
    source, = main.input_source_mgr.scan_input_sources()
    assert source.key in main.input_sources_tree.get_children()
    assert read_db_version_ro(link) == FLEXTOOL_DB_VERSION - (answer == "cancel")
    assert link.is_symlink() == (answer != "copy_to_project")
    assert (_contents(tmp_path / "shared") == before) == (answer != "in_place")
