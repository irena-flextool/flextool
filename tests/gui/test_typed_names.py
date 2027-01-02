"""Names typed in the FlexTool window become folder and file names: a project name (Create, both renames) and an
input-source file name (a new database or workbook, the "New name" of a copy) that is not one plain, visible file
name is refused, saying why, before anything moves (``safe_names.typed_name_problem``).  Tk-free: the dialogs'
handlers on stand-ins, the message boxes recorded.

By hand: rename ``alpha`` → ``../escaped`` would move the project out of ``projects/``, ``Beta/X`` into project
``Beta``, ``.X`` out of the project list; ``../escaped.sqlite`` would land in the project folder.  Each is refused
and ``projects/alpha`` stays where it is.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from flextool.gui import project_utils
from flextool.safe_names import UnsafeNameError


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "projects" / "alpha").mkdir(parents=True)
    (tmp_path / "projects" / "Beta").mkdir()
    return tmp_path


@pytest.mark.parametrize("new_name", ["../escaped", "Beta/X", ".X", "CON", "a:b"])
def test_rename_to_a_name_that_is_not_one_visible_folder_is_refused(workspace: Path, new_name: str):
    with pytest.raises(UnsafeNameError):
        project_utils.rename_project("alpha", new_name)
    assert (workspace / "projects" / "alpha").is_dir()
    assert project_utils.list_projects() == ["Beta", "alpha"]
    assert not (workspace / "escaped").exists()


@pytest.mark.parametrize("name", [".hidden", "../outside", "x/y"])
def test_create_with_such_a_name_is_refused(workspace: Path, name: str):
    with pytest.raises(UnsafeNameError):
        project_utils.create_project(name)
    assert sorted(p.name for p in (workspace / "projects").iterdir()) == ["Beta", "alpha"]
    assert not (workspace / "outside").exists()


def test_rename_to_a_plain_name_still_works(workspace: Path):
    project_utils.rename_project("alpha", "Gamma 2030")
    assert project_utils.list_projects() == ["Beta", "Gamma 2030"]


def test_new_input_source_names_are_checked(workspace: Path, monkeypatch: pytest.MonkeyPatch):
    """``../escaped`` as the name of a new database: refused with the reason, nothing created; ``model`` passes."""
    from flextool.gui.dialogs import add_dialog

    told: list[tuple[str, tuple[str, ...]]] = []
    monkeypatch.setattr(add_dialog.message_box, "tell", lambda _p, title, *text, **_k: told.append((title, text)))
    input_dir = workspace / "projects" / "alpha" / "input_sources"
    input_dir.mkdir()
    assert not add_dialog._check_new_name(None, "../escaped", input_dir / "../escaped.sqlite")
    assert told == [("Choose another file name", ("The file name '../escaped.sqlite' holds '/' or '\\'.",))]
    assert add_dialog._check_new_name(None, "model", input_dir / "model.sqlite")


def test_a_picked_file_of_another_kind_is_refused(monkeypatch: pytest.MonkeyPatch):
    """A ``.xlsm`` (not a FlexTool 2 file) would be copied and never listed: refused, naming the kinds read."""
    from flextool.gui.dialogs import add_dialog

    told: list[str] = []
    monkeypatch.setattr(add_dialog.message_box, "tell", lambda _p, _t, *text, **_k: told.append(" ".join(text)))
    assert not add_dialog._supported_or_tell(None, Path("/x/model.xlsm"))
    assert "FlexTool reads .xlsx, .ods, .sqlite and .duckdb files" in told[0]
    assert all(add_dialog._supported_or_tell(None, Path(f"/x/m{ext}")) for ext in (".xlsx", ".ods", ".sqlite", ".duckdb"))
