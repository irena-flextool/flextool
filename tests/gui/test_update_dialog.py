"""The add-ons in the Update FlexTool dialog, and what the window does with the choice (``dialogs/update_dialog.py``,
``main_window/_startup.py``).  The add-ons' states, the packages of a removal and pip are made up: nothing is
installed or removed, and PyPI is not asked."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from flextool.gui.dialogs import message_box, update_dialog
from flextool.gui.dialogs.update_dialog import UpdateDialog
from flextool.gui.main_window import MainWindow
from flextool.update_flextool import addons, environment_packages, install_info
from flextool.update_flextool.addons import AddonState, Changes
from flextool.update_flextool.environment_packages import Package, RemovalPlan

TOOLBOX, EDITOR = addons.ADDONS
ABSENT = [AddonState(TOOLBOX, None), AddonState(EDITOR, None, EDITOR.unavailable)]
PRESENT = [AddonState(TOOLBOX, "0.10.3"), AddonState(EDITOR, None, EDITOR.unavailable)]
PLAN = RemovalPlan(Package("spinetoolbox", "0.10.3", 9_000_000), [],
                   [Package("qtconsole", "5.6", 1_000_000), Package("PySide6", "6.9", 600_000_000)], ["jill"])


@pytest.fixture
def dialog(sv_ttk_root, monkeypatch):
    """``dialog(states, blockers=[…], newest={…})`` → the dialog; the threads' answers are applied by ``settle``."""
    monkeypatch.setattr(addons, "plan_removal", lambda _item: PLAN)
    opened = []

    def open_(states, blockers=(), newest=None) -> UpdateDialog:
        window = UpdateDialog(
            sv_ttk_root, version="4.10.0", install_description="PyPI install", is_git=False, check_on_startup=False,
            update_available=False, check_fn=lambda: False, post_to_main=lambda *_a: None, blockers_fn=lambda: list(blockers),
            newest=newest, newest_fn=dict, states_fn=lambda: states)
        opened.append(window)
        sv_ttk_root.update()
        return window

    yield open_
    for window in opened:
        window.destroy()


def _row(window: UpdateDialog, key: str = "toolbox") -> tuple[str, bool, str]:
    row = window.rows[key]
    return row.text.cget("text"), row.wanted.get(), str(row.box.cget("state"))


def _apply(window: UpdateDialog) -> str:
    return str(window._apply_btn.cget("state"))


def _answer(monkeypatch, answer: str | None, option: bool = True) -> list[dict]:
    """Answer the question; returns what was asked."""
    asked: list[dict] = []

    def with_option(_parent, title, *text, option: str, **kw):
        asked.append({"text": "\n".join(text), "option": option, "set": kw["option_set"]})
        return answer, keep

    def plain(_parent, title, *text, **_kw):
        asked.append({"text": "\n".join(text), "option": None})
        return answer

    keep = option
    monkeypatch.setattr(message_box, "ask_with_option", with_option)
    monkeypatch.setattr(message_box, "ask", plain)
    return asked


@pytest.mark.gui
def test_a_missing_addon_is_installed_after_a_question(dialog, monkeypatch):
    """The box is clear; set it: the row says so and Apply is on; Cancel changes nothing, Apply hands the choice over."""
    window = dialog(ABSENT, newest={"toolbox": "0.10.7"})
    assert _row(window) == ("not installed (0.10.7 available)", False, "normal")
    assert _row(window, "nodal-editor") == ("not available for installation yet", False, "disabled")
    assert _apply(window) == "disabled"
    window.rows["toolbox"].box.invoke()
    assert _row(window)[0] == "will be installed (0.10.7)" and _apply(window) == "normal"
    asked = _answer(monkeypatch, None)
    window._apply_btn.invoke()
    assert "Install: Spine Toolbox 0.10.7" in asked[0]["text"]
    assert window.winfo_exists() and window.action is None
    _answer(monkeypatch, "apply")
    window._apply_btn.invoke()
    assert not window.winfo_exists()
    assert (window.action, window.changes) == ("addons", Changes(add=("toolbox",)))


@pytest.mark.gui
@pytest.mark.parametrize("remove_packages", [True, False])
def test_a_removal_lists_the_packages_and_one_box_keeps_them(dialog, monkeypatch, remove_packages):
    window = dialog(PRESENT)
    assert _row(window) == ("0.10.3 installed", True, "normal")
    window.rows["toolbox"].box.invoke()
    assert _row(window)[0] == "0.10.3 installed, will be removed"
    asked = _answer(monkeypatch, "apply", option=remove_packages)
    window._apply_btn.invoke()
    assert asked[0]["text"].startswith("Remove: Spine Toolbox 0.10.3 (9.0 MB). Edit cannot open .sqlite input sources")
    assert asked[0]["option"] == "Remove also the 2 packages that only Spine Toolbox needed (601.0 MB)" and asked[0]["set"]
    assert "PySide6 6.9 (600.0 MB)\nqtconsole 5.6 (1.0 MB)" in asked[0]["text"].replace("\n  ", "\n")
    assert "installed by name: jill" in asked[0]["text"]
    assert window.changes == Changes(remove=("toolbox",), keep_packages=not remove_packages)


@pytest.mark.gui
def test_an_update_of_an_addon_has_its_own_box(dialog):
    """Only for a version that is newer than the installed one; clearing the add-on's box takes it away."""
    assert not dialog(PRESENT, newest={"toolbox": "0.10.3"}).rows["toolbox"].update_box.winfo_manager()
    window = dialog(PRESENT, newest={"toolbox": "0.10.7"})
    row = window.rows["toolbox"]
    assert row.update_box.winfo_manager() and row.update_box.cget("text") == "update to 0.10.7"
    row.update_box.invoke()
    assert _row(window)[0] == "0.10.3 installed, will be updated to 0.10.7"
    assert window.chosen() == Changes(add=("toolbox",))
    row.box.invoke()
    assert not row.update_box.winfo_manager() and window.chosen() == Changes(remove=("toolbox",))


@pytest.mark.gui
def test_what_is_open_greys_out_apply_and_update(dialog):
    """Named in the dialog; when it is closed the buttons come back.  Apply looks again when it is pressed."""
    window = dialog(PRESENT)
    window.can_update = True
    window.rows["toolbox"].box.invoke()
    window._apply_blockers(["the Spine DB Editor (a.sqlite)"])
    assert "Close these first" in window._blocked_label.cget("text")
    assert "the Spine DB Editor (a.sqlite)" in window._blocked_label.cget("text")
    assert (_apply(window), str(window._update_btn.cget("state"))) == ("disabled", "disabled")
    window._apply_blockers([])
    assert (_apply(window), str(window._update_btn.cget("state"))) == ("normal", "normal")
    window._blockers_fn = lambda: ["Spine Toolbox"]
    window._apply_btn.invoke()
    assert window.winfo_exists() and window.action is None and _apply(window) == "disabled"


@pytest.mark.gui
def test_the_bundles_toolbox_has_a_fixed_box(dialog):
    window = dialog([AddonState(TOOLBOX, None, addons.IN_BUNDLE), ABSENT[1]])
    assert _row(window) == ("part of the bundle", True, "disabled")
    assert not window.chosen() and _apply(window) == "disabled"


@pytest.mark.gui
def test_a_removal_that_cannot_be_planned_says_so(dialog, monkeypatch):
    said = []
    monkeypatch.setattr(message_box, "tell", lambda _p, title, *text, **_kw: said.append((title, " ".join(text))))
    monkeypatch.setattr(addons, "plan_removal", lambda _item: RemovalPlan(PLAN.package, blocked_by=["plugin"]))
    window = dialog(PRESENT)
    window.rows["toolbox"].box.invoke()
    window._apply_btn.invoke()

    def unreadable(_item):
        raise environment_packages.PlanError("the requirements of x cannot be read")

    monkeypatch.setattr(addons, "plan_removal", unreadable)
    window._apply_btn.invoke()
    assert [title for title, _ in said] == ["The add-on cannot be removed"] * 2
    assert "plugin" in said[0][1] and "Nothing was removed." in said[1][1]
    assert window.action is None


# ── The window ──────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.gui
def test_the_window_runs_the_choice_as_a_job(open_window, monkeypatch):
    """The job is the command line's own command, so both do the same."""
    main = open_window()
    jobs = []
    monkeypatch.setattr(main, "_run_cli_job", lambda steps, **kw: jobs.append((steps, kw["description"])))

    def choose(action, changes):
        def dialog(_parent, **_kw):
            return SimpleNamespace(action=action, changes=changes, newest={"toolbox": "0.10.7"}, update_available=None,
                                   check_on_startup=main.global_settings.check_updates_on_startup)
        monkeypatch.setattr(update_dialog, "UpdateDialog", dialog)
        monkeypatch.setattr(main, "wait_window", lambda _dialog: None)
        main._on_update_flextool()

    choose(None, Changes())
    assert jobs == [] and main._newest_addons == {"toolbox": "0.10.7"}
    choose("addons", Changes(remove=("toolbox",), keep_packages=True))
    (steps, description), = jobs
    assert steps[0][1:] == ["-P", "-m", "flextool.cli.cmd_update_flextool", "--yes", "--keep-packages", "--remove", "toolbox"]
    assert description == "Change FlexTool's add-ons"


def test_running_jobs_of_this_window_are_named(monkeypatch):
    monkeypatch.setattr(addons, "open_now", lambda: ["Spine Toolbox"])
    for busy, expected in ((True, ["the scenarios or other jobs that run or wait in the Execution window", "Spine Toolbox"]),
                           (False, ["Spine Toolbox"])):
        window = SimpleNamespace(execution_mgr=SimpleNamespace(has_pending_or_running=lambda busy=busy: busy))
        assert MainWindow._pip_blockers(window) == expected


@pytest.fixture
def told(monkeypatch):
    boxes = []
    monkeypatch.setattr(message_box, "tell", lambda _p, title, *text, **_kw: boxes.append((title, "\n".join(text))))
    return boxes


def _now(monkeypatch, versions: dict[str, str]) -> None:
    monkeypatch.setattr(environment_packages, "installed_versions", lambda: versions)


def test_the_window_says_what_the_addons_job_did(monkeypatch, told):
    """By the versions before and after: installed without a restart; with one when a package of FlexTool changed; a
    failed install has the command."""
    add = Changes(add=("toolbox",))
    _now(monkeypatch, {"numpy": "2.0", "spinetoolbox": "0.10.7"})
    MainWindow._addons_finished(None, True, add, {"numpy": "2.0"})
    assert told.pop() == ("The add-ons are changed", "Spine Toolbox 0.10.7 was installed.\nFlexTool does not need a restart.")
    MainWindow._addons_finished(None, True, add, {"numpy": "1.9"})
    assert "close FlexTool and start it again" in told.pop()[1]
    _now(monkeypatch, {"numpy": "2.0"})
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: None)
    monkeypatch.setattr(install_info, "flextool_version", lambda: "4.10.0")
    monkeypatch.setattr(addons, "states", lambda: ABSENT)
    monkeypatch.setattr(addons, "state_of", lambda _item: ABSENT[0])
    MainWindow._addons_finished(None, False, add, {"numpy": "2.0"})
    title, text = told.pop()
    assert title == "The add-ons were not changed as asked"
    assert "Spine Toolbox was not installed." in text and "flextool[toolbox]==4.10.0" in text


@pytest.mark.parametrize(("code", "versions", "title", "words"), [
    (("4.10.0", "abc"), {"numpy": "2.0"}, "FlexTool is up to date", "nothing was changed"),
    (("4.9.0", "abc"), {"numpy": "2.0"}, "Restart FlexTool to finish the update", "this window runs the old version"),
    (("4.10.0", "ab0"), {"numpy": "2.0"}, "Restart FlexTool to finish the update", "this window runs the old version"),
    (("4.10.0", "abc"), {"numpy": "1.9"}, "Restart FlexTool to finish the update", "packages that it uses were updated"),
    (("4.10.0", "abc"), {"numpy": "2.0", "spinetoolbox": "0.10.3"}, "FlexTool is up to date",
     "Spine Toolbox was updated from 0.10.3 to 0.10.7."),
])
def test_the_result_of_an_update_is_read_from_the_versions(monkeypatch, told, code, versions, title, words):
    """*code* and *versions* are those before the update; after it FlexTool is 4.10.0 at commit abc, with numpy 2.0."""
    monkeypatch.setattr(install_info, "code_identity", lambda: ("4.10.0", "abc"))
    _now(monkeypatch, {"numpy": "2.0", **({"spinetoolbox": "0.10.7"} if "spinetoolbox" in versions else {})})
    window = SimpleNamespace(_apply_update_indicator=lambda _available: None)
    MainWindow._update_finished(window, True, code, versions)
    (said_title, text), = told
    assert said_title == title and words in text


@pytest.mark.parametrize("bundled", [False, True])
def test_edit_without_toolbox_says_where_to_install_it(monkeypatch, bundled):
    """In the bundle there is nothing to install: it names the program to use."""
    state = AddonState(TOOLBOX, None, addons.IN_BUNDLE if bundled else None)
    monkeypatch.setattr(addons, "state_of", lambda _item: state)
    asked = []
    monkeypatch.setattr(message_box, "ask", lambda _p, title, *text, buttons, **_kw: asked.append((" ".join(text), buttons)))
    MainWindow._ask_install_toolbox(None, "Install Spine Toolbox to edit databases", "The Spine DB Editor, which edits files")
    (text, buttons), = asked
    assert "Spine Toolbox is not installed in FlexTool's Python environment" in text
    assert ("spinetoolbox.exe" in text) is bundled
    assert ("tick Spine Toolbox and press Apply" in text and "--add toolbox" in text) is not bundled
    assert [answer for _label, answer in buttons] == ([] if bundled else ["update"]) + ["other", None]
