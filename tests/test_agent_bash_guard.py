"""tools/agent_bash_guard.py (the PreToolUse hook on Bash) and tools/agent_gate.py (the Stop hook).

The guard refuses a pytest run above 8 workers or over the whole suite, in every form a shell gives it; the gate
lints and guards the working tree the agent runs in.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_{name}_for_tests", REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GUARD = _load("agent_bash_guard")

#: The forms that ran above 8 workers or over the whole suite before (each one refused now).
REFUSED = [
    # Workers: the addopts default is -n auto (16 here); auto and logical are above 8 on this machine.
    "pytest tests/test_x.py",
    "pytest -n auto tests/test_x.py",
    "pytest -n logical tests/test_x.py",
    "pytest --numprocesses 16 tests/test_x.py",
    "pytest --numprocesses=16 tests/test_x.py",
    "pytest -n=9 tests/test_x.py",
    # The whole suite: an option's value is no test path; a glob over folders; a second line; a shell or subshell;
    # another launcher; py.test; a command that cannot be parsed.
    "pytest -n 8 --ignore tests/gui",
    "pytest -n 8 --deselect tests/x.py::t",
    "pytest -n 8 tests/*",
    "pytest -n 8 tests/*/",
    "cd /x\npytest -n 8 tests/",
    "bash -c 'pytest -n 8 tests/'",
    "( pytest -n 8 tests/ )",
    "uv run pytest -n 8 tests/",
    "py.test -n 8 tests/",
    "pytest -n 8 tests/ -k 'foo",
    # After a here-document the shell reads commands again.
    "cat <<EOF > notes.txt\ntext\nEOF\npytest -n 8 tests/",
]

ALLOWED = [
    "pytest -n 8 tests/test_x.py",
    "pytest -n0 tests/test_x.py::test_a",
    "~/venv-spi/bin/python -m pytest -n 4 -q tests/engine/test_coarse_*.py",
    "env -u DISPLAY xvfb-run -a ~/venv-spi/bin/python -m pytest -n 0 tests/gui/test_x.py",
    "pytest -m smoke -n 8",
    "pytest -o addopts='' tests/test_x.py",
    "pytest -p no:xdist tests/test_x.py",
    "cd /x && pytest -n 2 tests/test_x.py 2>&1 | tail -5",
    "FLEXTOOL_FULL_SUITE=1 pytest tests/",
    'git commit -m "pytest tests/ ran\nin CI"',
    "echo pytest tests/",
    # A here-document's body is text: quotes in it do not have to balance, and a pytest line in it runs nothing.
    "python - <<'EOF'\nprint(\"it's a pytest tests/ sweep\")\npytest tests/\nEOF\necho done",
    'git commit -q -m "$(cat <<\'EOF\'\nfix: the pytest run\'s\nEOF\n)"',
]


@pytest.mark.parametrize("command", REFUSED)
def test_the_guard_refuses(command: str) -> None:
    assert GUARD.problems(command, cwd=REPO), command


@pytest.mark.parametrize("command", ALLOWED)
def test_the_guard_allows(command: str) -> None:
    assert GUARD.problems(command, cwd=REPO) == [], command


def test_the_guard_hook_reads_the_event_and_exits_2_on_a_refusal() -> None:
    def run(command: str) -> subprocess.CompletedProcess:
        event = {"tool_input": {"command": command}, "cwd": str(REPO)}
        return subprocess.run([GUARD.sys.executable, str(REPO / "tools" / "agent_bash_guard.py")],
                              input=json.dumps(event), capture_output=True, text=True, encoding="utf-8")
    refused = run("pytest -n auto tests/test_x.py")
    assert refused.returncode == 2 and "-n auto" in refused.stderr
    assert run("pytest -n 8 tests/test_x.py").returncode == 0


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=str(cwd),
                   check=True, capture_output=True, encoding="utf-8")


def test_the_gate_inspects_the_tree_the_agent_runs_in(tmp_path: Path) -> None:
    """The event's ``cwd`` (a subfolder of another checkout) names the tree: its changed files, not the ones of the
    checkout the hook script sits in.  A change to the schema alone is a change too (it selects the registry
    guard)."""
    gate = _load("agent_gate")
    tree = tmp_path / "tree"
    (tree / "flextool" / "schemas").mkdir(parents=True)
    (tree / "docs").mkdir()
    (tree / "docs" / "d.md").write_text("doc\n", encoding="utf-8")
    _git(tree, "init", "-q")
    _git(tree, "add", ".")
    _git(tree, "commit", "-q", "-m", "init")
    assert gate.tree_of({"cwd": str(tree / "docs")}) == tree.resolve()
    assert gate.changed_files(tree) == []
    (tree / "flextool" / "schemas" / "spinedb_schema.json").write_text("{}\n", encoding="utf-8")
    assert gate.changed_files(tree) == ["flextool/schemas/spinedb_schema.json"]
    assert "tests/engine/autoscale/test_registry_coverage.py" in gate.guards_for(["flextool/schemas/spinedb_schema.json"])
    assert gate.tree_of({}) == gate.REPO
