"""What CI runs, and when: the workflow files against the agreed shape, and the shape against the tests that exist.

A push cannot be tried locally, so the workflow files are read here.  :data:`SHAPE` is the agreed shape
(``docs/dev/testing.md`` "What CI runs, and when"), written by hand; the first tests derive the same table from the
files.  The later ones collect the suite once and check that the runs of the files hold every test.
"""
from __future__ import annotations

import itertools
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO / ".github" / "workflows"
SHARDS_WORKFLOW = "./.github/workflows/test-shards.yml"

#: Groups that no sharded run takes, and where they run instead.
OPT_IN = {
    "release_only": "by hand at a minor release",
    "csv_reload": "by hand (a shelved feature)",
    "commercial_shim": "by hand (needs the solvers' packages)",
    "axis_enums": "the nightly enum-mode job of ci.yml",
}


class Cell(NamedTuple):
    """One OS / Python cell of a sharded run."""

    os: str
    python: str
    shards: int
    markers: frozenset[str]
    options: str = ""


def _markers(*terms: str) -> frozenset[str]:
    return frozenset(terms) | {f"not {name}" for name in OPT_IN}


ALL = _markers()
PULL_REQUEST = _markers("not nightly_heavy")
OTHER_CELLS = _markers("not nightly_heavy", "not dev_tools")
NIGHTLY_TIER = _markers("nightly_heavy")

LINUX = Cell("ubuntu-latest", "3.14", 6, PULL_REQUEST)
PLATFORMS = {
    Cell("windows-latest", "3.14", 3, OTHER_CELLS, "--platform-set"),
    Cell("macos-15", "3.14", 2, OTHER_CELLS, "--platform-set"),
}

#: ``(workflow file, event, manual inputs)`` -> its cells.
SHAPE = {
    ("tests.yml", "pull_request", ()): {LINUX, *PLATFORMS},
    ("tests.yml", "workflow_dispatch", ()): {LINUX, *PLATFORMS},
    ("tests.yml", "workflow_dispatch", ("only",)): set(),
    ("tests.yml", "push", ()): {LINUX},
    ("tests-nightly.yml", "schedule", ()): {
        LINUX._replace(markers=ALL), Cell("ubuntu-latest", "3.13", 4, OTHER_CELLS), *PLATFORMS},
    ("tests-nightly.yml", "workflow_dispatch", ("tier_only",)): {LINUX._replace(shards=1, markers=NIGHTLY_TIER)},
    ("tests-weekly.yml", "schedule", ()): {
        Cell("windows-latest", "3.14", 4, OTHER_CELLS), Cell("macos-15", "3.14", 4, OTHER_CELLS)},
    ("tests-old-python.yml", "schedule", ()): {
        Cell("ubuntu-latest", "3.11", 4, OTHER_CELLS), Cell("ubuntu-latest", "3.12", 4, OTHER_CELLS)},
}


# --- reading the workflow files -------------------------------------------------------------------------------


def _workflow(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    data["on"] = data.pop(True)     # YAML 1.1 reads the key `on` as a boolean
    return data


_TOKEN = re.compile(r"'[^']*'|[A-Za-z_][\w.-]*(?:\(\))?|&&|\|\||!=|!")
_OPERATORS = {"&&": " and ", "||": " or ", "!=": "!=", "!": " not "}


def _holds(condition: str, event: str, inputs: tuple[str, ...] = (), **other: object) -> bool:
    """A job's ``if`` for *event* on ``main``, with the manual *inputs* set; a name it does not know is a KeyError."""
    known = {"github.event_name": event, "github.ref": "refs/heads/main", "needs.gate.outputs.run": "true",
             "needs.changes.outputs.only_changelog": "", "always()": True, "cancelled()": False, "true": True,
             "inputs.only": "", "inputs.tier_only": False,
             **{f"inputs.{name}": True for name in inputs}, **other}

    def python(match: re.Match) -> str:
        token = match[0]
        return token if token[0] == "'" else _OPERATORS.get(token) or repr(known[token])

    text = condition.strip().removeprefix("${{").removesuffix("}}").strip()
    return bool(eval(_TOKEN.sub(python, text), {"__builtins__": {}}))


def _cells(name: str, event: str, inputs: tuple[str, ...] = ()) -> list[Cell]:
    """The cells that the workflow file *name* runs for *event*."""
    workflow = _workflow(name)
    assert event in workflow["on"], f"{name} does not run for {event}"
    out = []
    for job in workflow["jobs"].values():
        if job.get("uses") != SHARDS_WORKFLOW or not _holds(job.get("if", "true"), event, inputs):
            continue
        matrix = job.get("strategy", {}).get("matrix", {})
        for values in itertools.product(*matrix.values()):
            given = {key: str(value) for key, value in job["with"].items()}
            for axis, value in zip(matrix, values, strict=True):
                given = {k: v.replace("${{ matrix.%s }}" % axis, value) for k, v in given.items()}
            shards = json.loads(given["shards"])
            assert shards == list(range(1, len(shards) + 1)), f"{name}: shards {shards} are not 1..N"
            out.append(Cell(given["os"], given["python"], len(shards), frozenset(given["markers"].split(" and ")),
                            given.get("options", "")))
    return out


def _run_steps(workflow: dict) -> list[str]:
    return [step["run"] for job in workflow["jobs"].values() for step in job.get("steps", ()) if "run" in step]


# --- the shape ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "event", "inputs"), SHAPE, ids=lambda v: v if isinstance(v, str) else "-".join(v))
def test_each_event_runs_the_agreed_cells(name, event, inputs):
    cells = _cells(name, event, inputs)
    assert len(cells) == len(set(cells))
    assert set(cells) == SHAPE[name, event, inputs]


def test_a_manual_nightly_run_is_the_scheduled_one():
    assert set(_cells("tests-nightly.yml", "workflow_dispatch")) == SHAPE["tests-nightly.yml", "schedule", ()]


def test_an_event_fits_the_job_limits_of_the_free_plan():
    """At most 20 jobs at once, 5 of them on macOS; a pull request also has the four jobs of tests.yml and ci.yml."""
    for (name, event, inputs), cells in SHAPE.items():
        assert sum(c.shards for c in cells) <= 16, (name, event, inputs)
        assert sum(c.shards for c in cells if c.os.startswith("macos")) <= 5, (name, event, inputs)


def test_a_sharded_run_takes_the_whole_folder_and_only_the_given_filters():
    workflow = _workflow("test-shards.yml")
    [job] = workflow["jobs"].values()
    assert job["runs-on"] == "${{ inputs.os }}"
    assert job["strategy"]["matrix"] == {"shard": "${{ fromJSON(inputs.shards) }}"}
    [setup] = [s for s in job["steps"] if s.get("uses", "").startswith("actions/setup-python")]
    assert setup["with"]["python-version"] == "${{ inputs.python }}"
    [command] = [run for run in _run_steps(workflow) if "pytest" in run and "pip" not in run]
    assert command.split() == [
        "python", ".github/scripts/peak_mem.py", "pytest", "tests/", "-v", "--tb=short", "-n", "logical",
        "--shard", *"${{ matrix.shard }}/${{ strategy.job-total }}".split(),
        "-m", *'"${{ inputs.markers }}"'.split(), *"${{ inputs.options }}".split()]


def test_only_the_shards_and_the_canary_run_the_whole_suite():
    whole = {path.name for path in WORKFLOWS.glob("*.yml")
             if any(re.search(r"pytest tests/? ", run) for run in _run_steps(_workflow(path.name)))}
    assert whole == {"test-shards.yml", "canary.yml"}


def test_when_the_scheduled_runs_start():
    """The nightly every day, the weekly on one weekday."""
    [nightly] = _workflow("tests-nightly.yml")["on"]["schedule"]
    [weekly] = _workflow("tests-weekly.yml")["on"]["schedule"]
    assert nightly["cron"].split()[2:] == ["*", "*", "*"]
    assert re.fullmatch(r"\d+ \d+ \* \* [0-6]", weekly["cron"])


def test_pull_requests_and_merges_to_main_run_the_tests():
    on = _workflow("tests.yml")["on"]
    for event in ("pull_request", "push"):
        assert on[event] == {"branches": ["main"], "paths-ignore": ["**.md"]}


def _required_job() -> tuple[str, dict]:
    [(name, job)] = [
        (path.name, job) for path in WORKFLOWS.glob("*.yml") for job in _workflow(path.name)["jobs"].values()
        if job.get("name") == "Smoke (per-commit gate)"]
    return name, job


def test_the_required_check_reports_on_every_pull_request():
    """``main`` requires the check of this name.  When a filter keeps the whole workflow from starting, the check stays
    pending, and the pull request cannot be merged."""
    name, job = _required_job()
    assert _workflow(name)["on"]["pull_request"] == {"branches": ["main"]}
    assert not {"strategy", "continue-on-error"} & set(job)
    assert any("pytest -m smoke" in step.get("run", "") for step in job["steps"])


ONLY_CHANGELOG = "needs.changes.outputs.only_changelog"


def test_the_required_check_is_skipped_only_when_the_changelog_alone_changed():
    """GitHub takes a job that its condition skips as passed.  ``always()`` keeps the check from being skipped, and so
    passed, when the job it needs has failed or the run was cancelled."""
    _, job = _required_job()
    assert job["needs"] == "changes"
    names = {token for token in _TOKEN.findall(job["if"].removeprefix("${{")) if token[0].isalpha()}
    assert names == {"always()", ONLY_CHANGELOG}
    for answer in ("false", ""):        # "": the job failed or did not run
        assert _holds(job["if"], "pull_request", **{ONLY_CHANGELOG: answer, "cancelled()": True})
    assert not _holds(job["if"], "pull_request", **{ONLY_CHANGELOG: "true"})


def test_a_pull_request_that_changes_the_changelog_alone_starts_no_other_job():
    jobs = _workflow("ci.yml")["jobs"]
    for answer, running in {"true": {"changes"}, "false": {"changes", "smoke", "docs-check", "gui-tests"},
                            "": {"changes", "smoke", "docs-check", "gui-tests"}}.items():
        assert {key for key, job in jobs.items()
                if _holds(job.get("if", "true"), "pull_request", **{ONLY_CHANGELOG: answer})} == running
    for event, running in {"push": {"smoke", "docs-check", "gui-tests"},        # `changes` is skipped there
                           "schedule": {"smoke", "docs-check", "enum-mode"}}.items():
        assert {key for key, job in jobs.items() if _holds(job.get("if", "true"), event)} == running
    for key in ("docs-check", "gui-tests"):     # without a status function, a failed `changes` would skip them
        assert jobs[key]["needs"] == "changes" and "!cancelled()" in jobs[key]["if"]
    assert "CHANGELOG.md" in _workflow("ci.yml")["on"]["push"]["paths-ignore"]
    [run] = [step["run"] for step in jobs["changes"]["steps"] if "run" in step]
    assert run == "bash .github/scripts/only_changelog.sh"
    assert jobs["changes"]["outputs"] == {"only_changelog": "${{ steps.compare.outputs.only_changelog }}"}


@pytest.mark.parametrize("name", ["tests-nightly.yml", "tests-weekly.yml"])
def test_a_failed_scheduled_run_reaches_an_issue(name):
    jobs = _workflow(name)["jobs"]
    issue = jobs["issue"]
    scheduled = {key for key, job in jobs.items() if key != "issue" and _holds(job.get("if", "true"), "schedule")}
    assert set(issue["needs"]) == scheduled
    assert issue["permissions"]["issues"] == "write"
    [run] = [step["run"] for step in issue["steps"] if "run" in step]
    assert "ci_issue.py" in run and "join(needs.*.result, ' ')" in run

    assert _holds(issue["if"], "schedule")
    assert _holds(issue["if"], "schedule", **{"needs.gate.outputs.run": ""})            # the gate itself failed
    assert not _holds(issue["if"], "schedule", **{"needs.gate.outputs.run": "false"})   # nothing new: no run
    assert not _holds(issue["if"], "schedule", **{"cancelled()": True})
    assert not _holds(issue["if"], "workflow_dispatch", **{"github.ref": "refs/heads/some-branch"})


def test_a_run_of_the_nightly_tier_alone_leaves_the_issue_alone():
    assert not _holds(_workflow("tests-nightly.yml")["jobs"]["issue"]["if"], "workflow_dispatch", ("tier_only",))


# --- the tests in the runs ------------------------------------------------------------------------------------


def _collect(target: Path, *args: str) -> dict[str, frozenset[str]]:
    """Node id -> marker names of what ``pytest <args>`` collects."""
    done = subprocess.run(
        [sys.executable, "-m", "pytest", *args, "--collect-only", "-qq", "-n", "0", "-p", "no:cacheprovider",
         "-p", "tests._support.marker_dump", "--marker-dump", str(target)],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert done.returncode == 0, f"exit {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    return {k: frozenset(v) for k, v in json.loads(target.read_text(encoding="utf-8")).items()}


@pytest.fixture(scope="module")
def suite(tmp_path_factory) -> dict[str, frozenset[str]]:
    """Every test of ``tests/`` with its markers, the opt-in groups included."""
    return _collect(tmp_path_factory.mktemp("suite") / "markers.json", "tests/", "-m", "")


def _in_engine_or_model(nodeid: str) -> bool:
    return nodeid.startswith(("tests/engine/", "tests/model/"))


def _selected(tests: dict[str, frozenset[str]], cell: Cell) -> set[str]:
    """The tests that the shards of *cell* hold together."""
    assert cell.options in ("", "--platform-set")
    out = set()
    for nodeid, markers in tests.items():
        if all((term.removeprefix("not ") in markers) != term.startswith("not ") for term in cell.markers):
            if not cell.options or "platform" in markers or not _in_engine_or_model(nodeid):
                out.add(nodeid)
    return out


def _in_no_run(tests: dict[str, frozenset[str]], pull_request: list[Cell], nightly: list[Cell]) -> list[str]:
    """The tests that neither the pull request's Linux 3.14 nor, for the nightly tier, the nightly one runs."""
    latest = [set().union(*(_selected(tests, c) for c in cells if (c.os, c.python) == ("ubuntu-latest", "3.14")))
              for cells in (pull_request, nightly)]
    return [nodeid for nodeid, markers in tests.items()
            if not markers & set(OPT_IN) and nodeid not in latest["nightly_heavy" in markers]]


def test_every_test_is_in_a_run_of_the_latest_linux(suite):
    assert len(suite) > 10_000
    pull_request, nightly = _cells("tests.yml", "pull_request"), _cells("tests-nightly.yml", "schedule")
    assert _in_no_run(suite, pull_request, nightly) == []


def test_a_folder_left_out_of_the_linux_run_is_named(suite):
    """The check above can fail: with the platform set on Linux too, it names the rest of engine and model."""
    nightly = _cells("tests-nightly.yml", "schedule")
    left_out = _in_no_run(suite, [LINUX._replace(options="--platform-set")], nightly)
    assert {nodeid.split("/")[1] for nodeid in left_out} == {"engine", "model"}
    assert "tests/engine/test_flex_coal.py" in {nodeid.split("::")[0] for nodeid in left_out}


def test_the_tier_run_holds_the_nightly_tier(suite):
    [tier] = _cells("tests-nightly.yml", "workflow_dispatch", ("tier_only",))
    assert _selected(suite, tier) == {n for n, m in suite.items() if "nightly_heavy" in m and not m & set(OPT_IN)}


def test_the_tk_tests_are_where_the_gui_job_looks(suite):
    """The shards skip the tests that open a window; the ``gui-tests`` job runs those of ``tests/gui``."""
    assert any("pytest tests/gui --run-gui --gui-only" in run for run in _run_steps(_workflow("ci.yml")))
    assert {n for n, m in suite.items() if "gui" in m and not n.startswith("tests/gui/")} == set()


def test_windows_and_macos_run_the_platform_set(suite):
    cells = [c for c in _cells("tests.yml", "pull_request") if c.os != "ubuntu-latest"]
    windows, macos = (_selected(suite, c) for c in cells)
    assert windows == macos
    elsewhere = {*OPT_IN, "nightly_heavy", "dev_tools"}
    outside = {n for n, m in suite.items() if not _in_engine_or_model(n) and not m & elsewhere}
    listed = {n for n, m in suite.items() if "platform" in m}
    assert windows == outside | listed
    # A solver process, a command line, a rolling solve, an integer solve, and a single marked test of a module.
    assert {"test_subprocess_solver_cli", "test_cli_smoke", "test_rolling_storage_anchor", "test_minload_per_unit",
            "test_write_spinedb"} <= {n.split("::")[0].rsplit("/", 1)[1].removesuffix(".py") for n in listed}


def test_the_platform_marker_is_only_for_engine_and_model(suite):
    """Elsewhere it would say nothing: Windows and macOS run every other folder.  A listed test runs on a pull request."""
    listed = {n: m for n, m in suite.items() if "platform" in m}
    assert [n for n in listed if not _in_engine_or_model(n)] == []
    assert [n for n, m in listed.items() if m & {*OPT_IN, "nightly_heavy", "dev_tools"}] == []


def test_pytest_selects_what_the_checks_above_compute(tmp_path):
    """The option and the expression on real modules: listed as a whole, in one test, not at all, a developer tool, an
    ordinary one and the nightly tier."""
    modules = ["tests/engine/test_cli_smoke.py", "tests/engine/test_write_spinedb.py", "tests/engine/test_flex_coal.py",
               "tests/test_ci_shard.py", "tests/test_blocks.py", "tests/calibrate/test_sizing.py"]
    everything = _collect(tmp_path / "all.json", *modules, "-m", "")
    [windows] = [c for c in _cells("tests.yml", "pull_request") if c.os == "windows-latest"]
    kept = _collect(tmp_path / "kept.json", *modules, windows.options, "-m", " and ".join(sorted(windows.markers)))
    assert set(kept) == _selected(everything, windows)
    assert {n.split("::")[0] for n in kept} == {modules[0], modules[1], modules[4], modules[5]}
    assert [n for n in kept if n.startswith(modules[1])] == [
        f"{modules[1]}::test_concurrent_top_up_on_stale_shared_db"]
