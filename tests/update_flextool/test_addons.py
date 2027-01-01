"""FlexTool's add-ons (``flextool-update --list / --add / --remove``, the Update FlexTool dialog): what a removal takes
along, the commands for each kind of install, the newest version that FlexTool's limits allow, and a whole round with
pip and made-up packages in a virtual environment of its own.  No network, and no change of the environment that runs
the tests: the made-up packages are written by the tests.
"""
from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

from flextool._child_python import command_line
from flextool.cli import cmd_update_flextool
from flextool.update_flextool import addons, environment_packages, install_info, open_programs
from flextool.update_flextool.addons import Changes
from flextool.update_flextool.environment_packages import PlanError

ROOT = Path(__file__).resolve().parents[2]
TOOLBOX = addons.addon("toolbox")


# ── A made-up environment: folders with the metadata of packages ────────────────────────────────────────────────────


class MadeUp:
    """Package metadata in ``<prefix>/site``, which the code under test takes for the environment."""

    def __init__(self, prefix: Path) -> None:
        self.site = prefix / "site"
        self.site.mkdir(parents=True)

    def add(self, name: str, *requires: str, version: str = "1.0", extras: tuple[str, ...] = (), asked: bool = False,
            installer: str = "pip", size: int = 1000, origin: str | None = None) -> None:
        stem = f"{name.replace('-', '_')}-{version}"
        info = self.site / f"{stem}.dist-info"
        info.mkdir()
        lines = [f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}", *(f"Requires-Dist: {r}" for r in requires),
                 *(f"Provides-Extra: {e}" for e in extras)]
        (info / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (info / "INSTALLER").write_text(installer + "\n", encoding="utf-8")
        (self.site / f"{stem}.data").write_bytes(b"x" * size)
        (info / "RECORD").write_text(f"{stem}.data,,\n", encoding="utf-8")
        if asked:
            (info / "REQUESTED").write_bytes(b"")
        if origin:
            (info / "direct_url.json").write_text(f'{{"url": "{origin}"}}', encoding="utf-8")


def _take_for_the_environment(monkeypatch: pytest.MonkeyPatch, prefix: Path, site: Path) -> None:
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(environment_packages, "_distributions", lambda: importlib.metadata.distributions(path=[str(site)]))


@pytest.fixture
def made_up(tmp_path, monkeypatch) -> MadeUp:
    environment = MadeUp(tmp_path / "env")
    _take_for_the_environment(monkeypatch, tmp_path / "env", environment.site)
    monkeypatch.setattr(addons, "open_programs", lambda _programs: [])
    return environment


def _plan():
    return addons.plan_removal(TOOLBOX)


def _names(packages) -> set[str]:
    return {p.name for p in packages}


FLEXTOOL = ("b", "spinedb-api", 'spinetoolbox; extra == "toolbox"', 'graph; extra == "viewer"', 'sampler; extra == "viewer"')


def test_a_removal_takes_only_what_nothing_else_needs(made_up):
    """Toolbox needs a, b, c, f, spinedb-api; a needs d; c and e need each other.  FlexTool needs b, another package
    needs d, f was installed by name.  So a, c and e go; the spelling of a name does not matter."""
    made_up.add("flextool", *FLEXTOOL, extras=("toolbox", "viewer"), asked=True)
    made_up.add("spinetoolbox", "A_pkg", "b>=0.5", "c", "f", "spinedb_api>=0.1")
    made_up.add("a.pkg", "d", size=2_000_000)
    made_up.add("c", "e")
    made_up.add("e", "C")
    for name in ("b", "d", "spinedb-api"):
        made_up.add(name)
    made_up.add("f", asked=True)
    made_up.add("other", "D>=0.1")
    plan = _plan()
    assert _names(plan.only_needed_by_it) == {"a.pkg", "c", "e"}
    assert plan.kept_as_asked == ["f"] and plan.blocked_by == [] and plan.dependents == []
    assert {p.name: p.size for p in plan.only_needed_by_it}["a.pkg"] == 2_000_000
    assert [p.name for p in plan.removed(keep_packages=True)] == ["spinetoolbox"]
    assert plan.removed(keep_packages=False)[0].name == "spinetoolbox"


@pytest.mark.parametrize(("viewer_complete", "stays"), [(True, True), (False, False)])
def test_an_installed_extra_of_flextool_keeps_its_packages(made_up, viewer_complete, stays):
    """Toolbox needs graph, and so does FlexTool's extra viewer with sampler: graph stays when both are there."""
    made_up.add("flextool", *FLEXTOOL, extras=("toolbox", "viewer"))
    made_up.add("spinetoolbox", "graph")
    made_up.add("graph")
    made_up.add("spinedb-api")
    made_up.add("b")
    if viewer_complete:
        made_up.add("sampler")
    assert ("graph" not in _names(_plan().only_needed_by_it)) is stays


def test_markers_and_extras_of_requirements_count(made_up):
    """A requirement for another platform is none.  ``other[fast]`` brings speed, which therefore stays."""
    made_up.add("flextool", 'spinetoolbox; extra == "toolbox"', extras=("toolbox",))
    made_up.add("spinetoolbox", "speed", "elsewhere")
    made_up.add("speed")
    made_up.add("elsewhere")
    made_up.add("top", "other[fast]", 'elsewhere; sys_platform == "no-such-system"')
    made_up.add("other", 'speed; extra == "fast"', extras=("fast",))
    assert _names(_plan().only_needed_by_it) == {"elsewhere"}


def test_what_pip_did_not_install_stays(made_up):
    made_up.add("flextool", 'spinetoolbox; extra == "toolbox"', extras=("toolbox",))
    made_up.add("spinetoolbox", "from-conda", "setuptools", "plain")
    made_up.add("from-conda", "needed-by-it", installer="conda")
    for name in ("needed-by-it", "setuptools", "plain"):
        made_up.add(name)
    assert _names(_plan().only_needed_by_it) == {"plain"}


def test_a_package_that_needs_the_addon_goes_with_it_or_stops_the_removal(made_up):
    """items is there for Toolbox and needs it: it goes, also when the other packages stay.  plugin was installed by
    the user and needs it: then Toolbox stays, and the plugin is named."""
    made_up.add("flextool", 'spinetoolbox; extra == "toolbox"', extras=("toolbox",))
    made_up.add("spinetoolbox", "items", "a")
    made_up.add("items", "spinetoolbox")
    made_up.add("a")
    plan = _plan()
    assert [p.name for p in plan.removed(keep_packages=True)] == ["spinetoolbox", "items"]
    assert _names(plan.only_needed_by_it) == {"a"}
    made_up.add("plugin", "spinetoolbox")
    assert _plan().blocked_by == ["plugin"]


@pytest.mark.parametrize("damage", ["requirement", "no metadata"])
def test_nothing_is_removed_when_the_list_cannot_be_made(made_up, damage, capsys, monkeypatch):
    made_up.add("flextool", 'spinetoolbox; extra == "toolbox"', extras=("toolbox",))
    made_up.add("spinetoolbox", "a")
    if damage == "requirement":
        made_up.add("a", "not a requirement !!")
    else:
        made_up.add("a")
        (made_up.site / "broken-1.0.dist-info").mkdir()
    with pytest.raises(PlanError):
        _plan()
    monkeypatch.setattr(addons, "_pip", lambda _argv: pytest.fail("pip ran"))
    monkeypatch.setattr(addons, "_pip_problems", set)
    assert addons.run(Changes(remove=("toolbox",))) == 1
    assert "Nothing was removed: FlexTool cannot tell which packages go with Spine Toolbox" in capsys.readouterr().out


# ── The table, the states and the commands ──────────────────────────────────────────────────────────────────────────


def test_each_addon_that_can_be_installed_has_its_extra_in_pyproject():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    for item in addons.ADDONS:
        if item.unavailable is None:
            assert any(r.startswith(item.distribution) for r in extras[item.extra]), item.key


def test_the_commands_of_a_clone_and_of_a_wheel(made_up, monkeypatch, tmp_path):
    """Never the bare name: a new install is FlexTool's extra alone; an update names the package beside the extra.  A
    wheel is held at its version, so an add-on does not change FlexTool.  A development copy is not replaced."""
    pip = [sys.executable, "-P", "-m", "pip", "install"]
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: tmp_path)
    assert addons.install_command(TOOLBOX) == [*pip, "-e", f"{tmp_path}[toolbox]"]
    assert addons.update_steps()[0][1] == [*pip, "--upgrade", "-e", "."]
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: None)
    monkeypatch.setattr(install_info, "flextool_version", lambda: "4.10.0")
    assert addons.install_command(TOOLBOX) == [*pip, "flextool[toolbox]==4.10.0"]
    made_up.add("spinetoolbox", version="0.10.3")
    assert addons.install_command(TOOLBOX) == [*pip, "--upgrade", "flextool[toolbox]==4.10.0", "spinetoolbox"]
    assert addons.update_steps() == ([[*pip, "--upgrade", "flextool[toolbox]", "spinetoolbox"]], None)
    assert addons.repair_command() == [*pip, "flextool[toolbox]==4.10.0"]


def test_a_command_to_copy_runs_in_powershell_and_in_a_posix_shell():
    """A quoted program needs PowerShell's call operator ``&``."""
    argv = ["C:/Program Files/py/python.exe", "-m", "pip", "install", "flextool[toolbox]==4.10.0"]
    assert command_line(argv, "powershell") == (
        "& 'C:/Program Files/py/python.exe' -m pip install 'flextool[toolbox]==4.10.0'")
    assert command_line(["/env/bin/python", "-m", "pip"], "posix") == "/env/bin/python -m pip"


def test_a_development_copy_is_kept_as_it_is(made_up, monkeypatch):
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: None)
    made_up.add("spinetoolbox", version="0.10.3", origin="file:///home/me/Spine-Toolbox")
    state = addons.state_of(TOOLBOX)
    assert (state.version, state.source) == ("0.10.3", "file:///home/me/Spine-Toolbox")
    assert not addons.newer(state, "0.10.9")
    assert addons.update_steps()[0] == [[sys.executable, "-P", "-m", "pip", "install", "--upgrade", "flextool[toolbox]"]]


def test_in_the_bundle_toolbox_is_fixed_and_the_update_keeps_the_bundle_movable(made_up, monkeypatch, tmp_path, capsys):
    """No pip for Toolbox there, and Edit points to spinetoolbox.exe.  The window's update ends with the repair of the
    relative path that flextool-update makes."""
    monkeypatch.setattr(install_info, "in_bundle", lambda: True)
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: tmp_path)
    state = addons.state_of(TOOLBOX)
    assert state.bundled and state.fixed == "part of the bundle"
    sentence, command = addons.toolbox_missing()
    assert "spinetoolbox.exe" in sentence and command == ""
    monkeypatch.setattr(addons, "_pip", lambda _argv: pytest.fail("pip ran"))
    assert addons.run(Changes(add=("toolbox",))) == 1
    assert "Spine Toolbox: part of the bundle." in capsys.readouterr().out
    steps, cwd = addons.update_steps()
    assert cwd == tmp_path and steps[-1][-2:] == ["-m", "flextool.update_flextool.bundle_install"] and len(steps) == 3


def test_the_nodal_editor_cannot_be_installed_yet(made_up, capsys):
    assert addons.state_of(addons.addon("nodal-editor")).fixed == "not available for installation yet"
    assert cmd_update_flextool.main(["--add", "nodal-editor"]) == 1
    assert "nodal-editor: not available for installation yet." in capsys.readouterr().out


# ── The newest version that FlexTool allows ─────────────────────────────────────────────────────────────────────────


def _pypi(monkeypatch, releases: dict[str, dict[str, list[str]]]) -> list[tuple]:
    """PyPI as *releases* ``{package: {version: requirements}}``; returns the list of what was asked."""
    asked: list[tuple] = []

    def data(package, version=None, timeout=5.0):
        asked.append((package, version))
        if package not in releases:
            return None
        if version is None:
            return {"releases": {v: [{"yanked": v == "0.10.9", "requires_python": ">=99" if v == "0.10.8" else ">=3.9"}]
                                 for v in releases[package]}}
        return {"info": {"requires_dist": releases[package][version]}}

    monkeypatch.setattr(install_info, "pypi_data", data)
    monkeypatch.setattr(install_info, "flextool_requirements", lambda: ["spinedb-api>=0.36.5,<0.37", "numpy"])
    return asked


def test_the_newest_version_fits_flextools_limits(made_up, monkeypatch):
    """0.11.0 needs spinedb-api 0.37, which FlexTool does not take; 0.10.9 is withdrawn, 0.10.8 is for another Python
    and 0.12.0rc1 is a test release.  So 0.10.7, newer than the installed 0.10.3."""
    made_up.add("spinetoolbox", version="0.10.3")
    made_up.add("spinedb-api", version="0.36.5")
    fits = ["spinedb_api>=0.36.0", "numpy>=1.20"]
    _pypi(monkeypatch, {
        "spinetoolbox": {"0.10.3": fits, "0.10.7": fits, "0.10.8": fits, "0.10.9": fits, "0.11.0": ["spinedb_api>=0.37.0"],
                         "0.12.0rc1": fits},
        "spinedb-api": {"0.36.5": [], "0.36.6": [], "0.37.0": []}})
    assert addons.newest() == {"toolbox": "0.10.7"}
    assert addons.newer(addons.state_of(TOOLBOX), "0.10.7") and not addons.newer(addons.state_of(TOOLBOX), "0.10.3")


def test_without_an_answer_no_version_is_told(made_up, monkeypatch, capsys):
    _pypi(monkeypatch, {})
    assert addons.newest() == {}
    assert cmd_update_flextool.main(["--list"]) == 0
    assert "Spine Toolbox: not installed, the available version is not known" in capsys.readouterr().out


# ── What is open ────────────────────────────────────────────────────────────────────────────────────────────────────


class _Process:
    def __init__(self, pid: int, name: str, cmdline: list[str], exe: str = "", parents: tuple = ()) -> None:
        self.pid, self.info, self._cmdline, self._exe, self._parents = pid, {"name": name}, cmdline, exe, parents

    def cmdline(self):
        return self._cmdline

    def exe(self):
        return self._exe

    def parents(self):
        return self._parents

    def environ(self):
        return {"PATH": self._exe}


def test_open_programs_of_this_environment_are_named(monkeypatch, tmp_path):
    """Found: an editor with its database, Toolbox, a second FlexTool window, a run from a terminal.  Not found: this
    process and the window that started it, a run of this process, programs of another environment (also those started
    by name), a pip that only names spinetoolbox."""
    here, there = tmp_path / "env", tmp_path / "other"
    monkeypatch.setattr(sys, "prefix", str(here))
    python, other = str(here / "bin" / "python3"), str(there / "bin" / "python3")
    me = _Process(1, "python3", [python, "-P", "-m", "flextool.gui"])
    window = _Process(2, "flextool-gui", [python, str(here / "bin" / "flextool-gui")])
    me._parents = (window,)
    processes = [
        me, window,
        _Process(3, "python3", [python, "-P", "-m", open_programs.SPINE_DB_EDITOR_MODULE, "--", "sqlite:////data/a.sqlite"]),
        _Process(4, "spinetoolbox", [python, str(here / "bin" / "spinetoolbox")]),
        _Process(5, "python3", [python, "-X", "utf8", "-m", "flextool.gui"]),
        _Process(6, "flextool-run", [python, str(here / "bin" / "flextool-run"), "sqlite:///x"]),
        _Process(7, "flextool-run", [python, str(here / "bin" / "flextool-run"), "sqlite:///x"], parents=(me,)),
        _Process(8, "spinetoolbox", [other, str(there / "bin" / "spinetoolbox")]),
        _Process(9, "python3", [python, "-m", "pip", "install", "spinetoolbox"]),
        _Process(10, "bash", ["bash", "-c", "spinetoolbox"]),
        # Started by name from an activated environment: the PATH of the process tells which.
        _Process(11, "python3", ["python3", "-m", "nodal-editor"], exe=str(here / "bin")),
        _Process(12, "python3", ["python3", "-m", "flextool.cli.cmd_run_flextool"], exe=str(there / "bin")),
    ]
    for folder in (here, there):
        (folder / "bin").mkdir(parents=True)
        for name in ("python3", "python3.exe"):
            (folder / "bin" / name).write_bytes(b"")
            (folder / "bin" / name).chmod(0o755)
    monkeypatch.setattr(open_programs.psutil, "Process", lambda: me)
    monkeypatch.setattr(open_programs.psutil, "process_iter", lambda _attrs: iter(processes))
    assert addons.open_now() == ["the Spine DB Editor (a.sqlite)", "Spine Toolbox", "another FlexTool window",
                                 "a FlexTool run that was started elsewhere", "nodal-editor"]


def test_nothing_is_changed_while_an_editor_is_open(made_up, monkeypatch, capsys):
    made_up.add("spinetoolbox")
    monkeypatch.setattr(addons, "open_programs", lambda _programs: ["the Spine DB Editor (a.sqlite)"])
    monkeypatch.setattr(addons, "_pip", lambda _argv: pytest.fail("pip ran"))
    assert cmd_update_flextool.main(["--remove", "toolbox", "--yes"]) == 1
    assert "Close these first, then try again: the Spine DB Editor (a.sqlite)." in capsys.readouterr().out


# ── A whole round with pip ──────────────────────────────────────────────────────────────────────────────────────────


def _wheel(folder: Path, name: str, version: str, *requires: str, extras: tuple[str, ...] = ()) -> None:
    module = name.replace("-", "_")
    info = f"{module}-{version}.dist-info"
    metadata = [f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}", *(f"Requires-Dist: {r}" for r in requires),
                *(f"Provides-Extra: {e}" for e in extras)]
    files = {f"{module}/__init__.py": "", f"{info}/METADATA": "\n".join(metadata) + "\n",
             f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    files[f"{info}/RECORD"] = "".join(f"{f},,\n" for f in (*files, f"{info}/RECORD"))
    with zipfile.ZipFile(folder / f"{module}-{version}-py3-none-any.whl", "w") as archive:
        for path, text in files.items():
            archive.writestr(path, text)


def test_install_update_remove_and_a_failed_install_with_pip(tmp_path, monkeypatch, capfd):
    """In a virtual environment with a made-up FlexTool that takes spinedb-api below 0.37: Toolbox comes at 0.10.7 (not
    0.11.0), goes again with helper but without shared (FlexTool's), and an install that finds no package leaves all as
    it was and names the command."""
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _wheel(wheels, "flextool", "4.10.0", "spinedb-api<0.37", "shared", 'spinetoolbox; extra == "toolbox"', extras=("toolbox",))
    for version in ("0.36.5", "0.37.0"):
        _wheel(wheels, "spinedb-api", version)
    _wheel(wheels, "shared", "1.0")
    _wheel(wheels, "helper", "1.0")
    _wheel(wheels, "spinetoolbox", "0.10.3", "spinedb-api>=0.36", "shared", "helper")
    _wheel(wheels, "spinetoolbox", "0.10.7", "spinedb-api>=0.36", "shared", "helper")
    _wheel(wheels, "spinetoolbox", "0.11.0", "spinedb-api>=0.37", "shared", "helper")
    monkeypatch.setenv("PIP_NO_INDEX", "1")
    monkeypatch.setenv("PIP_FIND_LINKS", str(wheels))
    monkeypatch.setenv("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = tmp_path / "env"
    subprocess.run([sys.executable, "-m", "venv", str(env)], check=True, timeout=300)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(python), "-m", "pip", "install", "-q", "flextool", "spinetoolbox==0.10.3"], check=True, timeout=300)

    _take_for_the_environment(monkeypatch, env, next(env.rglob("site-packages")))
    monkeypatch.setattr(sys, "executable", str(python))
    monkeypatch.setattr(addons, "open_programs", lambda _programs: [])
    monkeypatch.setattr(install_info, "git_checkout_root", lambda: None)
    monkeypatch.setattr(install_info, "flextool_version", lambda: "4.10.0")
    versions = environment_packages.installed_versions

    assert cmd_update_flextool.main(["--add", "toolbox"]) == 0
    assert "Spine Toolbox was updated from 0.10.3 to 0.10.7." in capfd.readouterr().out
    assert versions()["spinedb-api"] == "0.36.5"
    assert cmd_update_flextool.main(["--remove", "toolbox", "--yes"]) == 0
    out = capfd.readouterr().out
    assert "  helper 1.0" in out and "  shared 1.0" not in out
    assert "Spine Toolbox was removed, with 1 other package." in out
    bare = {"flextool": "4.10.0", "spinedb-api": "0.36.5", "shared": "1.0"}
    assert {k: v for k, v in versions().items() if k != "pip" and k != "setuptools"} == bare
    assert cmd_update_flextool.main(["--add", "toolbox"]) == 0
    assert "Spine Toolbox 0.10.7 was installed." in capfd.readouterr().out
    assert cmd_update_flextool.main(["--remove", "toolbox", "--yes", "--keep-packages"]) == 0
    assert "helper" in versions() and "spinetoolbox" not in versions()

    monkeypatch.setenv("PIP_FIND_LINKS", str(tmp_path / "no-wheels"))
    before = versions()
    assert cmd_update_flextool.main(["--add", "toolbox"]) == 1
    out = capfd.readouterr().out
    assert "Spine Toolbox was not installed." in out and "To repair it, run:" in out and "flextool[toolbox]==4.10.0" in out
    assert versions() == before


def test_a_removal_asks_and_no_is_no(made_up, monkeypatch, capsys):
    made_up.add("flextool", 'spinetoolbox; extra == "toolbox"', extras=("toolbox",))
    made_up.add("spinetoolbox")
    monkeypatch.setattr(addons, "_pip", lambda _argv: pytest.fail("pip ran"))
    monkeypatch.setattr(addons, "_pip_problems", set)
    monkeypatch.setattr("builtins.input", lambda _question: "n")
    assert cmd_update_flextool.main(["--remove", "toolbox"]) == 1
    assert "version 1.0 is still installed" in capsys.readouterr().out
