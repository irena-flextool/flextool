"""``flextool-update``'s pull of a FlexTool git checkout, on temporary git repositories.

A "FlexTool" upstream repository ships ``.spinetoolbox/project.json``, a tool specification
``.spinetoolbox/specifications/Tool/flextool3.json`` and a code file ``flextool/code.py``; the checkout is a clone of
it.  Expected behaviour (``self_update._pull_checkout``):

- Spine Toolbox rewrote the specification and the project file, and the next FlexTool changes the specification: both
  are put back to the shipped files and the pull brings the new specification (the project file's settings are merged
  back later, by ``migrate_project``).  An update run from another folder (no copy of the project file) still puts the
  specification back, but leaves the rewritten project file, which upstream did not change, as it was.
- The user edited ``flextool/code.py`` and the next FlexTool changes it too: git refuses the pull and names the file;
  the update fails and the edit is kept.
- The checkout's branch follows a branch of an unrelated history (FlexTool 3.x's ``master``, while FlexTool 4 began
  a new history on ``main``): the update fails saying to run ``git switch main``.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from flextool.update_flextool import self_update as su

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

SPEC = ".spinetoolbox/specifications/Tool/flextool3.json"
PROJECT = ".spinetoolbox/project.json"
CODE = "flextool/code.py"

_IDENTITY = ["-c", "user.name=FlexTool test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]


def _git(cwd: Path, *args: str) -> str:
    completed = subprocess.run(["git", *_IDENTITY, *args], cwd=cwd, capture_output=True, text=True,
                               encoding="utf-8", check=True)
    return completed.stdout


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _read(root: Path, name: str) -> str:
    return (root / name).read_text(encoding="utf-8")


def _commit(repo: Path, files: dict[str, str], message: str) -> None:
    for name, text in files.items():
        _write(repo, name, text)
    _git(repo, "add", "--", *files)
    _git(repo, "commit", "-q", "-m", message)


@pytest.fixture()
def upstream_and_clone(tmp_path: Path) -> tuple[Path, Path]:
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "main")
    _git(upstream, "config", "core.autocrlf", "false")
    _commit(upstream, {PROJECT: '{"items": {}}\n', SPEC: '{"name": "FlexTool", "version": 1}\n',
                       CODE: "VERSION = 1\n"}, "FlexTool 4.0")
    clone = tmp_path / "clone"
    _git(tmp_path, "-c", "core.autocrlf=false", "clone", "-q", str(upstream), str(clone))
    _git(clone, "config", "core.autocrlf", "false")
    return upstream, clone


def test_rewritten_toolbox_files_are_put_back_and_the_new_specification_pulled(upstream_and_clone):
    upstream, clone = upstream_and_clone
    _commit(upstream, {SPEC: '{"name": "FlexTool", "version": 2}\n'}, "FlexTool 4.1: new tool specification")
    _write(clone, SPEC, '{"name": "FlexTool", "version": 1, "rewritten by": "Spine Toolbox"}\n')
    _write(clone, PROJECT, '{"items": {"user": "settings"}}\n')
    assert su._pull_checkout(clone, project_kept=True)
    assert _read(clone, SPEC) == '{"name": "FlexTool", "version": 2}\n'
    assert _read(clone, PROJECT) == '{"items": {}}\n'
    assert _git(clone, "status", "--porcelain") == ""


def test_from_another_folder_only_the_specification_is_put_back(upstream_and_clone):
    upstream, clone = upstream_and_clone
    _commit(upstream, {SPEC: '{"name": "FlexTool", "version": 2}\n'}, "FlexTool 4.1: new tool specification")
    _write(clone, SPEC, '{"name": "FlexTool", "version": 1, "rewritten by": "Spine Toolbox"}\n')
    _write(clone, PROJECT, '{"items": {"user": "settings"}}\n')
    assert su._pull_checkout(clone, project_kept=False)
    assert _read(clone, SPEC) == '{"name": "FlexTool", "version": 2}\n'
    assert _read(clone, PROJECT) == '{"items": {"user": "settings"}}\n'


def test_an_edited_code_file_that_upstream_changed_stops_the_pull(upstream_and_clone, capfd):
    upstream, clone = upstream_and_clone
    _commit(upstream, {CODE: "VERSION = 2\n"}, "FlexTool 4.1: code change")
    _write(clone, CODE, "VERSION = 1  # my local fix\n")
    assert not su._pull_checkout(clone, project_kept=True)
    err = capfd.readouterr().err
    assert "flextool/code.py" in err                                   # git's message names the file
    assert "Failed to get the new version (git pull --ff-only, see its message above)" in err
    assert _read(clone, CODE) == "VERSION = 1  # my local fix\n"
    assert _git(clone, "rev-list", "--count", "HEAD") == "1\n"          # not pulled


def test_a_branch_that_follows_an_unrelated_history_says_to_switch_to_main(tmp_path: Path, capfd):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "-q", "-b", "master")
    _commit(upstream, {CODE: "VERSION = 3\n"}, "FlexTool 3.x")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(upstream), str(clone))
    # Upstream: the FlexTool 4 history starts anew on main, and the clone's branch 'master' gets to that tree
    # (as a reset to main would) while it still follows origin/master.
    _git(upstream, "checkout", "-q", "--orphan", "main")
    _commit(upstream, {CODE: "VERSION = 4\n"}, "FlexTool 4.0")
    _git(clone, "fetch", "-q", "origin")
    _git(clone, "reset", "-q", "--hard", "origin/main")
    _git(upstream, "checkout", "-q", "master")
    _commit(upstream, {CODE: "VERSION = 3.1\n"}, "FlexTool 3.x: deprecation note")
    assert not su._pull_checkout(clone, project_kept=False)
    err = capfd.readouterr().err
    assert "this checkout follows origin/master, which shares no history with it" in err
    assert "run 'git switch main'" in err
    assert "Failed to get the new version" not in err
    assert _read(clone, CODE) == "VERSION = 4\n"
