"""The weekly canary's cap lifter (.github/scripts/dependency_caps.py).

The script is not part of the package, so it is loaded by path; its folder is importable, as when it runs.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / ".github" / "scripts" / "dependency_caps.py"


@pytest.fixture(scope="module")
def caps_module():
    spec = importlib.util.spec_from_file_location("dependency_caps", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(_SCRIPT.parent))
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(_SCRIPT.parent))
        sys.modules.pop(spec.name, None)


_PYPROJECT = """\
[project]
name = "demo"
dependencies = [
    "polar-high>=3.16.1,<3.17",
    "highspy>=1.15.1,<1.16",
    # a comment mentioning polars<3 is left alone
    "polars>=1.40,<3",
    "numpy>=1.26",
]

[project.optional-dependencies]
viewer = ["networkx>=3.0"]
compat = ["polars[rtcompat]>=1.40,<3"]
dev = ["pytest>=8.0"]
"""


def test_lift_drops_caps_in_core_and_in_extras(tmp_path, caps_module):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(_PYPROJECT, encoding="utf-8")
    caps_out = tmp_path / "caps.json"

    caps = caps_module.lift(pyproject, caps_out)

    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["dependencies"] == [
        "polar-high>=3.16.1", "highspy>=1.15.1", "polars>=1.40", "numpy>=1.26"]
    extras = data["project"]["optional-dependencies"]
    assert extras["compat"] == ["polars[rtcompat]>=1.40"]
    assert extras["viewer"] == ["networkx>=3.0"]
    assert extras["dev"] == ["pytest>=8.0"]
    assert "# a comment mentioning polars<3 is left alone" in pyproject.read_text(encoding="utf-8")
    # One entry per package: polars is recorded once, from the core list.
    assert caps == {"polar-high": ">=3.16.1,<3.17", "highspy": ">=1.15.1,<1.16", "polars": ">=1.40,<3"}
    assert json.loads(caps_out.read_text(encoding="utf-8")) == caps


def test_lift_records_an_extra_only_package_under_its_name(tmp_path, caps_module):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\ndependencies = ["numpy>=1.26"]\n\n'
        '[project.optional-dependencies]\ncompat = ["polars[rtcompat]==1.40.1"]\n',
        encoding="utf-8",
    )
    caps = caps_module.lift(pyproject, tmp_path / "caps.json")
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["optional-dependencies"]["compat"] == ["polars[rtcompat]>=1.40.1"]
    assert caps == {"polars": "==1.40.1"}


def test_lift_refuses_a_requirement_it_cannot_locate(tmp_path, caps_module):
    # The same requirement string also appears quoted outside the lists: the
    # rewrite would touch it, so the lift stops instead.
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        '[project]\nname = "demo"\ndependencies = ["polars>=1.40,<3"]\n\n'
        '[tool.other]\nnote = "polars>=1.40,<3"\n',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="found dependency 'polars>=1.40,<3' 2 times"):
        caps_module.lift(pyproject, tmp_path / "caps.json")


def test_lift_of_the_repository_pyproject_keeps_compat_in_step_with_core(tmp_path, caps_module):
    # What the canary does to the real file: no upper cap survives anywhere,
    # and the compat extra still carries the core polars requirement.
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text((_REPO / "pyproject.toml").read_text(encoding="utf-8"), encoding="utf-8")
    caps_module.lift(pyproject, tmp_path / "caps.json")

    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    raws = list(project["dependencies"])
    for group in project["optional-dependencies"].values():
        raws.extend(group)
    for raw in raws:
        assert not caps_module._is_capped(caps_module.Requirement(raw)), raw
    (core,) = [r for r in project["dependencies"] if r.startswith("polars")]
    (compat,) = project["optional-dependencies"]["compat"]
    assert compat == "polars[rtcompat]" + core[len("polars"):]


def test_the_canary_reports_a_new_minor_version_past_the_limit(tmp_path, caps_module, monkeypatch, capsys):
    """With a green run, so that the limit is raised: the issue names the package.  A fix release is no news."""
    caps = {"polar-high": ">=3.16.1,<3.17"}
    log = tmp_path / "pytest.log"
    log.write_text("= 9 passed in 1.00s =\n", encoding="utf-8")
    for version, past in (("3.16.9", False), ("3.17.0", True)):
        monkeypatch.setattr(caps_module, "_installed", {"polar-high": version}.get)
        assert caps_module.drift_rows(caps) == [("polar-high", ">=3.16.1,<3.17", version, past)]
        caps_module.issue(caps, True, True, log, "https://example.test/run", dry_run=True)
        out = capsys.readouterr().out
        assert ("Newer releases than FlexTool allows are available for: `polar-high`" in out) is past


@pytest.mark.parametrize(("tests_ok", "expected"), [(True, "close"), (False, "FAILED tests/a.py::t - assert 0")])
def test_the_canary_issue_says_what_failed(tmp_path, caps_module, capsys, tests_ok, expected):
    log = tmp_path / "pytest.log"
    log.write_text("FAILED tests/a.py::t - assert 0\n= 1 failed in 1.00s =\n", encoding="utf-8")
    caps_module.issue({}, True, tests_ok, log, "https://example.test/run", dry_run=True)
    out = capsys.readouterr().out
    assert "'canary: dependency drift'" in out and expected in out
