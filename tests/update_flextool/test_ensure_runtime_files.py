"""`ensure_runtime_files` idempotently materializes the per-installation
runtime files that FlexTool needs but does not track in git.

It is the single create-if-missing seeder shared by `update_flextool`
(CLI / Spine Toolbox) and the GUI startup path, so a fresh install — or
an update that adds a new template — gets everything in place without the
user having to run "Update FlexTool…" first.

The function operates relative to the current working directory, so these
tests chdir into a throwaway workspace.  Building one from nothing takes
seconds: a test about a later call starts from a copy of one build (``seeded``).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from flextool.update_flextool import ensure_runtime_files

# Lightweight, dependency-free artifacts we assert on directly.  (The
# function also materializes the heavier example/settings SQLites; those
# are exercised by running the real function below, but we keep the
# assertions focused on the user-editable runtime files.)
SOLVERS = ("highs", "gurobi", "cplex", "xpress", "copt")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A workspace that ``ensure_runtime_files`` made from nothing.  Read-only: :func:`seeded` is a copy."""
    folder = tmp_path_factory.mktemp("built_workspace")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(folder)
        ensure_runtime_files()
    return folder


@pytest.fixture
def seeded(built, tmp_path, monkeypatch):
    """A copy of :func:`built`, file times included, as the current folder."""
    folder = tmp_path / "workspace"
    shutil.copytree(built, folder)
    monkeypatch.chdir(folder)
    return folder


def test_seeds_full_scope_from_scratch(built):
    # Live solver options — HiGHS + the four commercial solvers.
    for s in SOLVERS:
        assert (built / "solver_config" / f"{s}.opt").is_file(), s
    # Project-folder guide + the root user DBs + results DB.
    assert (built / "templates" / "project_folder.txt").is_file()
    for db in (
        "input_data.sqlite", "output_settings.sqlite", "output_info.sqlite",
        "comparison_settings.sqlite", "results.sqlite",
    ):
        assert (built / db).is_file(), db


def test_opt_matches_bundled_template(built):
    from flextool._resources import package_data_path

    for s in SOLVERS:
        seeded = (built / "solver_config" / f"{s}.opt").read_text()
        template = package_data_path(
            f"solver_config/{s}.opt.template"
        ).read_text()
        assert seeded == template, s


def test_idempotent_preserves_user_edits(seeded):
    gurobi = seeded / "solver_config" / "gurobi.opt"
    gurobi.write_text(gurobi.read_text() + "MyEdit 9\n")
    folder_txt = seeded / "templates" / "project_folder.txt"
    mtime_before = folder_txt.stat().st_mtime

    ensure_runtime_files()  # second run must not overwrite anything

    assert "MyEdit 9" in gurobi.read_text()
    assert folder_txt.stat().st_mtime == mtime_before


def test_missing_opt_is_reseeded_but_others_left_alone(seeded):
    # Models the "update added / user deleted one file" case: only the
    # absent file is recreated; an edited sibling is untouched.
    (seeded / "solver_config" / "copt.opt").unlink()
    highs = seeded / "solver_config" / "highs.opt"
    highs.write_text("custom\n")

    ensure_runtime_files()

    assert (seeded / "solver_config" / "copt.opt").is_file()
    assert highs.read_text() == "custom\n"


def test_resilient_when_a_step_cannot_write(seeded, monkeypatch):
    # A failure in one group (here: solver_config seeding) must be logged
    # and swallowed, leaving the rest of the seeding to complete.  self_update
    # calls ``shutil.copyfile`` by module attribute, so patching it here
    # reaches that call site.
    for path in (*(seeded / "solver_config").glob("*.opt"), seeded / "templates" / "project_folder.txt"):
        path.unlink()
    real_copyfile = shutil.copyfile

    def _flaky_copyfile(src, dst, *a, **k):
        if str(dst).endswith(".opt"):
            raise OSError("simulated read-only solver_config")
        return real_copyfile(src, dst, *a, **k)

    monkeypatch.setattr(shutil, "copyfile", _flaky_copyfile)
    # Should not raise despite the .opt copies failing.
    ensure_runtime_files()
    assert not list((seeded / "solver_config").glob("*.opt"))
    # The independent project-folder guide still got written.
    assert (seeded / "templates" / "project_folder.txt").is_file()


# ---------------------------------------------------------------------------
# Item 233: an unedited copy of an EARLIER shipped template is replaced by the current one; an edited file never.
# The "earlier template" is a literal whose hash the test computes itself and puts in the shipped-hash list.
# ---------------------------------------------------------------------------

_OLD = b"# old header\nThreads 0\n"


def _template_bytes(solver: str) -> bytes:
    from flextool._resources import package_data_path

    return package_data_path(f"solver_config/{solver}.opt.template").read_bytes()


@pytest.fixture
def old_gurobi_known(monkeypatch):
    import hashlib

    from flextool import _solver_config_source as scs

    known = dict(scs.SHIPPED_TEMPLATE_SHA256)
    known["gurobi"] = frozenset({hashlib.sha256(_OLD).hexdigest()})
    monkeypatch.setattr(scs, "SHIPPED_TEMPLATE_SHA256", known)


def _refresh(workspace, **kwargs):
    from pathlib import Path

    from flextool.update_flextool.self_update import _refresh_solver_config

    (workspace / "solver_config").mkdir(exist_ok=True)
    _refresh_solver_config(Path("solver_config"), **kwargs)


def test_unedited_earlier_default_is_replaced_at_gui_start(seeded, old_gurobi_known):
    """Through ``ensure_runtime_files`` (what the FlexTool window runs at start)."""
    (seeded / "solver_config" / "gurobi.opt").write_bytes(_OLD)
    ensure_runtime_files()
    assert (seeded / "solver_config" / "gurobi.opt").read_bytes() == _template_bytes("gurobi")
    assert not list((seeded / "solver_config").glob("*.tmp-*"))


def test_crlf_copy_of_an_earlier_default_is_replaced(workspace, old_gurobi_known):
    (workspace / "solver_config").mkdir()
    path = workspace / "solver_config" / "gurobi.opt"
    path.write_bytes(_OLD.replace(b"\n", b"\r\n"))
    path.chmod(0o600)
    _refresh(workspace)
    assert path.read_bytes() == _template_bytes("gurobi")
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o777 == 0o600  # a private file stays private


def test_edited_file_is_kept_byte_for_byte(workspace, old_gurobi_known):
    edited = b"# old header\nThreads 4\n"
    (workspace / "solver_config").mkdir()
    (workspace / "solver_config" / "gurobi.opt").write_bytes(edited)
    _refresh(workspace)
    assert (workspace / "solver_config" / "gurobi.opt").read_bytes() == edited


def test_copy_of_the_current_default_is_not_rewritten(workspace):
    import os

    (workspace / "solver_config").mkdir()
    path = workspace / "solver_config" / "highs.opt"
    path.write_bytes(_template_bytes("highs"))
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    _refresh(workspace)
    assert path.stat().st_mtime_ns == 1_000_000_000


def test_failed_replace_keeps_the_file_and_goes_on(workspace, old_gurobi_known, monkeypatch, caplog):
    import logging
    import os

    from flextool.update_flextool import self_update

    (workspace / "solver_config").mkdir()
    (workspace / "solver_config" / "gurobi.opt").write_bytes(_OLD)

    def _locked(src, dst):
        raise PermissionError("file in use")

    monkeypatch.setattr(self_update.os, "replace", _locked)
    with caplog.at_level(logging.INFO):
        _refresh(workspace, warn=True)
    assert (workspace / "solver_config" / "gurobi.opt").read_bytes() == _OLD
    assert not list((workspace / "solver_config").glob("*.tmp-*"))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "gurobi.opt" in warnings[0].getMessage()
    # The other solvers were still seeded.
    for s in ("highs", "cplex", "xpress", "copt"):
        assert (workspace / "solver_config" / f"{s}.opt").is_file(), s
    # At the window start (no warn) the same failure is an INFO line only.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        _refresh(workspace)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert os.path.exists("solver_config/gurobi.opt")


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need a privilege on Windows")
def test_symlinked_earlier_default_is_left_alone(workspace, old_gurobi_known, tmp_path_factory):
    """A linked option file (shared by a team) stays a link, and its target is not touched."""
    shared = tmp_path_factory.mktemp("shared") / "gurobi.opt"
    shared.write_bytes(_OLD)
    (workspace / "solver_config").mkdir()
    link = workspace / "solver_config" / "gurobi.opt"
    link.symlink_to(shared)
    _refresh(workspace)
    assert link.is_symlink() and link.resolve() == shared.resolve()
    assert shared.read_bytes() == _OLD


def test_seeded_file_is_writable_when_the_template_is_read_only(workspace, monkeypatch, tmp_path_factory):
    import stat

    from flextool.update_flextool import self_update

    src = tmp_path_factory.mktemp("pkg") / "solver_config"
    src.mkdir()
    for s in SOLVERS:
        (src / f"{s}.opt.template").write_bytes(_template_bytes(s))
        (src / f"{s}.opt.template").chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    monkeypatch.setattr(self_update, "package_data_path", lambda rel: src.parent / rel)
    _refresh(workspace)
    seeded = workspace / "solver_config" / "gurobi.opt"
    assert seeded.read_bytes() == _template_bytes("gurobi")
    assert seeded.stat().st_mode & stat.S_IWUSR


def test_template_workbook_older_than_its_sqlite_is_rebuilt(seeded):
    """A project folder from an earlier FlexTool: materialize rebuilds ``templates/examples.sqlite`` (an older data
    version), so the workbook made from it must follow; a workbook newer than its sqlite is left alone."""
    import os
    import zipfile

    xlsx = seeded / "templates" / "example_input_template.xlsx"
    sqlite = seeded / "templates" / "examples.sqlite"
    xlsx.write_bytes(b"a workbook of an earlier FlexTool")
    older = sqlite.stat().st_mtime - 100
    os.utime(xlsx, (older, older))

    ensure_runtime_files()
    with zipfile.ZipFile(xlsx) as book:
        assert "storage_c" in book.read("xl/workbook.xml").decode("utf-8")

    newer = sqlite.stat().st_mtime + 100
    os.utime(xlsx, (newer, newer))
    ensure_runtime_files()
    assert xlsx.stat().st_mtime == newer


# ---------------------------------------------------------------------------
# templates/input_data_template.sqlite is FlexTool's own: one left by an earlier FlexTool (an older data version) is
# rebuilt from the master JSON, its old file kept as a .bak, and the empty Excel template made from it follows.
# ---------------------------------------------------------------------------


def _input_template(folder):
    return folder / "templates" / "input_data_template.sqlite", folder / "templates" / "empty_input_template.xlsx"


def test_input_template_of_an_older_version_is_rebuilt_and_its_workbook_follows(seeded):
    import os
    import zipfile

    from flextool.update_flextool import FLEXTOOL_DB_VERSION
    from flextool.update_flextool import frozen as fz
    from tests.update_flextool.test_frozen_guard import OLD, _set_version

    sqlite, xlsx = _input_template(seeded)
    _set_version(sqlite, OLD)
    old_digest = fz.sha256_of(sqlite)
    # A workbook newer than the old template (both in the past): only a rebuilt template makes it older, so only then
    # is it remade.
    xlsx.write_bytes(b"a workbook of an earlier FlexTool")
    past = sqlite.stat().st_mtime - 1000
    os.utime(sqlite, (past, past))
    os.utime(xlsx, (past + 10, past + 10))
    user_db = seeded / "input_data.sqlite"
    user_digest = fz.sha256_of(user_db)

    ensure_runtime_files()

    assert fz.read_db_version_ro(sqlite) == FLEXTOOL_DB_VERSION
    backup = sqlite.with_name(f"input_data_template.sqlite.v{OLD}.bak")
    assert fz.sha256_of(backup) == old_digest
    with zipfile.ZipFile(xlsx) as book:
        assert "storage_c" in book.read("xl/workbook.xml").decode("utf-8")
    assert fz.sha256_of(user_db) == user_digest  # the user's own input database is not touched


def test_current_input_template_is_left_untouched(seeded):
    from flextool.update_flextool import frozen as fz

    sqlite, xlsx = _input_template(seeded)
    digest, mtime, xlsx_mtime = fz.sha256_of(sqlite), sqlite.stat().st_mtime_ns, xlsx.stat().st_mtime_ns

    ensure_runtime_files()

    assert (fz.sha256_of(sqlite), sqlite.stat().st_mtime_ns, xlsx.stat().st_mtime_ns) == (digest, mtime, xlsx_mtime)
    assert not list(sqlite.parent.glob("input_data_template.sqlite.v*.bak"))


def test_frozen_input_template_of_an_older_version_is_not_replaced(seeded):
    from flextool.update_flextool import frozen as fz
    from tests.update_flextool.test_frozen_guard import OLD, _mark_frozen, _set_version

    sqlite, _ = _input_template(seeded)
    _set_version(sqlite, OLD)
    _mark_frozen(sqlite)
    digest = fz.sha256_of(sqlite)

    ensure_runtime_files()

    assert fz.sha256_of(sqlite) == digest
    assert not list(sqlite.parent.glob("input_data_template.sqlite.v*.bak"))


# ---------------------------------------------------------------------------
# The FlexTool window's start (``verbose`` off) seeds an empty workspace without printing; ``flextool-update``
# (``verbose`` on) still reports each database and workbook it makes.
# ---------------------------------------------------------------------------


def test_first_start_into_an_empty_workspace_prints_nothing(workspace, capfd):
    ensure_runtime_files()
    out, err = capfd.readouterr()
    assert (out, err) == ("", "")
    assert (workspace / "templates" / "example_input_template.xlsx").is_file()


def test_first_start_with_verbose_reports_what_it_builds(workspace, capfd):
    ensure_runtime_files(verbose=True)
    out, _ = capfd.readouterr()
    for line in (
        "Seeding input_data.sqlite",
        "Initialized input_data.sqlite",
        "imports made",
        "Export complete: templates/example_input_template.xlsx",
        "Export complete: templates/empty_input_template.xlsx",
        "Result database initialized",
        # The solver file is reported by its path, so the separator is the platform's.
        f"Seeding {Path('solver_config') / 'highs.opt'}",
    ):
        assert line in out, line


def test_rebuilt_template_is_a_warning_when_quiet(seeded, capfd, caplog):
    import logging

    from tests.update_flextool.test_frozen_guard import OLD, _set_version

    sqlite, _ = _input_template(seeded)
    _set_version(sqlite, OLD)
    capfd.readouterr()

    with caplog.at_level(logging.WARNING):
        ensure_runtime_files()

    assert capfd.readouterr().out == ""
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and f"input_data_template.sqlite.v{OLD}.bak" in warnings[0]


# ---------------------------------------------------------------------------
# Item 1058: one build per JSON (the second database of a pair is a copy), the solver files first, a progress line
# per group.  The database builders are stubs that write the JSON's name, so these run in milliseconds.
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_builders(monkeypatch):
    from flextool.update_flextool import canonical_databases, self_update

    built: list[str] = []

    def _build(json_src, target, verbose=False):
        built.append(target)
        Path(target).write_text(f"built from {Path(json_src).name}", encoding="utf-8")

    monkeypatch.setattr(self_update, "initialize_database", _build)
    monkeypatch.setattr(self_update, "initialize_result_database",
                        lambda target, _json, verbose=False: Path(target).write_text("results", encoding="utf-8"))
    monkeypatch.setattr(canonical_databases, "rebuild_if_stale", lambda *a, **k: None)
    monkeypatch.setattr(canonical_databases, "materialize", lambda *a, **k: None)
    return built


def test_each_json_is_built_once_and_its_second_database_copied(workspace, stub_builders):
    """8 missing databases from 4 JSONs: 4 builds (the root ones), 4 byte-equal copies in templates/."""
    ensure_runtime_files()
    assert stub_builders == ["input_data.sqlite", "output_settings.sqlite", "output_info.sqlite",
                             "comparison_settings.sqlite"]
    for name in ("input_data", "output_settings", "output_info", "comparison_settings"):
        template = "input_data_template" if name == "input_data" else name
        assert (workspace / "templates" / f"{template}.sqlite").read_bytes() == \
            (workspace / f"{name}.sqlite").read_bytes()
    assert not list(workspace.rglob("*.tmp-*"))


def test_an_existing_database_is_never_copied(workspace, stub_builders):
    """The user's input_data.sqlite exists: its template is built from the JSON, not copied from the user's file."""
    (workspace / "input_data.sqlite").write_text("the user's data", encoding="utf-8")
    ensure_runtime_files()
    assert "templates/input_data_template.sqlite" in stub_builders
    assert (workspace / "templates" / "input_data_template.sqlite").read_text(encoding="utf-8") == \
        "built from spinedb_schema.json"
    assert (workspace / "input_data.sqlite").read_text(encoding="utf-8") == "the user's data"


def test_progress_names_each_group_with_the_solver_files_first(workspace, stub_builders):
    seen: list[str] = []
    seeded_before_databases: list[bool] = []

    def progress(text):
        seen.append(text)
        if text == "input and settings databases":
            seeded_before_databases.append((workspace / "solver_config" / "highs.opt").is_file())

    ensure_runtime_files(progress=progress)
    assert seen == ["solver option files", "input and settings databases", "example databases and Excel templates",
                    "results database"]
    assert seeded_before_databases == [True]
