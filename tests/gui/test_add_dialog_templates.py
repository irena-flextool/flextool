"""Add dialog, "Add outside input file to the project (reference only, not copied)": a file in the workspace's
``templates`` folder is copied into the project instead, so that editing the source cannot change the shipped file;
every other file is referenced.  Tk-free: the handlers run on a dialog that is never built, the message boxes and the
dialog's status line (as ``("line", text)``) recorded.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from flextool.gui.data_models import ProjectSettings
from flextool.gui.dialogs import add_dialog
from flextool.gui.input_sources import InputSourceManager

_NOTICE = ("line", "'shipped.sqlite' is copied into the project's input sources, not referenced, so that your edits do "
                   "not change FlexTool's own template.")
_REFERENCED = ("line", "'model.sqlite' is now in the input sources as an external reference; the file stays where it is.")


class _Dialog:
    """A workspace with ``templates/shipped.sqlite``, project ``P`` and the Add dialog's reference route."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.template = root / "templates" / "shipped.sqlite"
        self.template.parent.mkdir()
        self.template.write_bytes(b"template")
        self.input_dir = root / "projects" / "P" / "input_sources"
        self.input_dir.mkdir(parents=True)
        self.settings = ProjectSettings()
        self.told: list[tuple] = []
        self.asked: list[str] = []
        self.answer: str | None = None
        self._monkeypatch = monkeypatch
        monkeypatch.setattr(add_dialog.message_box, "tell",
                            lambda _parent, title, *text, **_k: self.told.append((title, text)))
        monkeypatch.setattr(add_dialog.message_box, "ask", self._ask)

    def _ask(self, _parent, title, *_text, **_k) -> str | None:
        self.asked.append(title)
        return self.answer

    def reference(self, *paths: Path) -> bool:
        """Choose *paths* in the reference route; returns the dialog's ``result``."""
        self._monkeypatch.setattr(add_dialog, "FilePickerDialog", lambda *a, **k: SimpleNamespace(result=list(paths)))
        dialog = object.__new__(add_dialog.AddDialog)
        dialog._flextool_root = self.root
        dialog._input_dir = self.input_dir
        dialog._input_source_mgr = InputSourceManager(self.input_dir.parent, self.settings)
        dialog.result = False
        dialog.files_to_convert = []
        dialog.files_to_update_xlsx = []
        dialog._say = lambda text: self.told.append(("line", text))
        dialog._on_choose_external()
        return dialog.result

    def copies(self) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in self.input_dir.iterdir()}


@pytest.fixture
def dialog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Dialog:
    return _Dialog(tmp_path, monkeypatch)


def _link(link: Path, target: Path) -> Path:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("this account may not make symbolic links (Windows)")
    return link


def test_a_template_chosen_as_reference_is_copied(dialog: _Dialog):
    assert dialog.reference(dialog.template) is True
    assert dialog.copies() == {"shipped.sqlite": b"template"}
    assert dialog.settings.external_refs == {}
    assert dialog.told == [_NOTICE]
    assert dialog.asked == []


def test_a_new_workbook_has_the_groups_that_the_user_chooses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The picker gets FlexTool's parameter groups with their order and color; the workbook has the chosen ones."""
    from openpyxl import load_workbook

    from flextool.gui.dialogs import extensions_dialog, group_picker

    shown: list[dict] = []
    monkeypatch.setattr(extensions_dialog, "ask_new_database_extensions", lambda *_a: [])
    monkeypatch.setattr(group_picker, "GroupPickerDialog",
                        lambda _parent, groups, _required: shown.extend(groups) or SimpleNamespace(result=["basics"]))
    said: list[str] = []
    dialog = object.__new__(add_dialog.AddDialog)
    dialog._input_dir = tmp_path
    dialog._xlsx_name_var = SimpleNamespace(get=lambda: "new")
    dialog._say = said.append
    dialog._on_add_xlsx()

    assert said == ["'new.xlsx' is now in the input sources."] and dialog.result is True
    by_name = {group["name"]: group for group in shown}
    assert {"basics", "model", "timeline", "solve_basics"} <= set(by_name)
    assert all(isinstance(group["priority"], int) and group["color"] for group in shown)
    book = load_workbook(tmp_path / "new.xlsx", read_only=True)
    try:
        assert book.sheetnames[0] == "navigate" and "node_c" in book.sheetnames
    finally:
        book.close()


def test_several_templates_get_one_notice(dialog: _Dialog):
    second = dialog.template.with_name("second.sqlite")
    second.write_bytes(b"time")
    dialog.reference(dialog.template, second)
    assert dialog.copies() == {"shipped.sqlite": b"template", "second.sqlite": b"time"}
    assert dialog.settings.external_refs == {}
    assert dialog.told == [("line", "These files are copied into the project's input sources, not referenced, so that "
                                    "your edits do not change FlexTool's own templates: shipped.sqlite, second.sqlite")]


@pytest.mark.parametrize(("answer", "content", "told"), [("replace", b"template", [_NOTICE]), (None, b"mine", [])])
def test_a_name_that_exists_is_replaced_only_after_asking(dialog: _Dialog, answer, content, told):
    """The copy route's own question; Cancel leaves the project as it was, without falling back to a reference."""
    (dialog.input_dir / "shipped.sqlite").write_bytes(b"mine")
    dialog.answer = answer
    assert dialog.reference(dialog.template) is (answer == "replace")
    assert dialog.asked == ["Replace the existing file?"]
    assert dialog.copies() == {"shipped.sqlite": content}
    assert dialog.settings.external_refs == {}
    assert dialog.told == told


@pytest.mark.parametrize("folder", ["data", "other/templates", "templates_old"])
def test_a_file_elsewhere_is_referenced(dialog: _Dialog, folder: str):
    """Also in a folder that is only called ``templates``, or whose name starts so."""
    outside = dialog.root / folder / "model.sqlite"
    outside.parent.mkdir(parents=True)
    outside.write_bytes(b"db")
    assert dialog.reference(outside) is True
    assert dialog.copies() == {}
    assert dialog.settings.external_refs == {"model.sqlite": f"../../{folder}/model.sqlite"}
    assert dialog.told == [_REFERENCED]


def test_a_template_and_a_file_elsewhere_are_both_on_the_status_line(dialog: _Dialog):
    """One choice of both kinds: the template is copied, the other file referenced, and the one status line says both."""
    outside = dialog.root / "data" / "model.sqlite"
    outside.parent.mkdir()
    outside.write_bytes(b"db")
    assert dialog.reference(dialog.template, outside) is True
    assert dialog.copies() == {"shipped.sqlite": b"template"}
    assert dialog.settings.external_refs == {"model.sqlite": "../../data/model.sqlite"}
    assert dialog.told == [("line", f"{_NOTICE[1]}\n{_REFERENCED[1]}")]


@pytest.mark.parametrize("relative", ["templates/shipped.sqlite", "projects/P/../../templates/shipped.sqlite"])
def test_a_relative_path_into_templates_is_copied(dialog: _Dialog, monkeypatch: pytest.MonkeyPatch, relative: str):
    monkeypatch.chdir(dialog.root)
    dialog.reference(Path(relative))
    assert dialog.copies() == {"shipped.sqlite": b"template"}
    assert dialog.settings.external_refs == {}


def test_a_link_to_a_template_is_copied(dialog: _Dialog):
    """The copy is a file of its own, not a link to the template."""
    dialog.reference(_link(dialog.root / "shipped.sqlite", dialog.template))
    assert dialog.copies() == {"shipped.sqlite": b"template"}
    assert not (dialog.input_dir / "shipped.sqlite").is_symlink()
    assert dialog.settings.external_refs == {}


def test_a_link_to_the_templates_folder_is_followed(dialog: _Dialog):
    dialog.reference(_link(dialog.root / "shortcut", dialog.template.parent) / "shipped.sqlite")
    assert dialog.copies() == {"shipped.sqlite": b"template"}
    assert dialog.settings.external_refs == {}
