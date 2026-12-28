"""The scripts that decide what CI runs and what it reports: a pull request that changes only the CHANGELOG, the gate of
a scheduled run with nothing new, and the issue of a failed one.

The scripts of ``.github/scripts`` are not part of the package, so they are loaded or run by path.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

SCRIPTS = Path(__file__).resolve().parents[1] / ".github" / "scripts"
RUN = "https://github.com/o/r/actions/runs/7"


@pytest.fixture(scope="module")
def ci_issue():
    spec = importlib.util.spec_from_file_location("ci_issue", SCRIPTS / "ci_issue.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)


@pytest.fixture
def github(ci_issue, monkeypatch):
    """A GitHub with the open issues ``github.issues``, the run's jobs and their logs; ``github.changes`` are the calls
    that would change an issue: ``(verb, number or title, text)``."""

    class GitHub:
        issues = [{"number": 3, "title": "weekly: tests fail on Windows or macOS"}]
        jobs = [
            [11, "Linux 3.14 / shard 1/6", "success", "url11", 9],
            [12, "Linux 3.14 / shard 2/6", "failure", "url12", 9],
            [13, "macOS 3.14 / shard 1/2", "cancelled", "url13", 0],      # GitHub had no runner for it
            [14, "Open, update or close the issue", None, "url14", 2],
        ]
        logs = {12: "2026-12-25T01:02:03.4567890Z [gw0] [ 1%] FAILED tests/a.py::t\n"
                    "2026-12-25T01:02:04.4567890Z FAILED tests/a.py::t - assert 1 == 2\n"
                    "2026-12-25T01:02:04.5567890Z = 1 failed, 9 passed in 3.00s =\n"}
        changes: list[tuple[str, str, str]] = []

    state = GitHub()
    state.changes = []

    def gh(*args: str, stdin: str | None = None) -> str:
        if args[:2] == ("issue", "list"):
            return json.dumps(state.issues)
        if args[0] == "api" and args[-1].endswith("/logs"):
            job = int(args[-1].split("/")[-2])
            if job not in state.logs:
                raise subprocess.CalledProcessError(1, "gh")
            return state.logs[job]
        if args[0] == "api":
            assert "actions/runs/7/jobs" in args[2] and args[-1].endswith("(.steps | length)] | @json")
            return "\n".join(json.dumps(job) for job in state.jobs)
        if args[:2] == ("label", "create"):
            return ""
        assert args[0] == "issue", args
        named = args[args.index("--title") + 1] if args[1] == "create" else args[2]
        state.changes.append((args[1], named, stdin if stdin is not None else args[-1]))
        return ""

    monkeypatch.setattr(ci_issue, "gh", gh)
    return state


def _finish(ci_issue, results: str, *more: str) -> None:
    ci_issue.main(["--run-name", "nightly", "--results", results, "--run-id", "7", "--run-url", RUN, *more])


def test_a_failed_run_opens_an_issue_that_names_the_jobs_and_tests(ci_issue, github):
    _finish(ci_issue, "success failure cancelled")
    [(verb, title, body)] = github.changes
    assert (verb, title) == ("create", "nightly: tests fail on main")
    assert RUN in body
    assert "**[Linux 3.14 / shard 2/6](url12)**: failure\n```\nFAILED tests/a.py::t - assert 1 == 2\n= 1 failed" in body
    assert "**[macOS 3.14 / shard 1/2](url13)**: cancelled\n```\n(the job has no log)" in body
    assert "url11" not in body and "url14" not in body


def test_the_next_failed_run_updates_the_open_issue(ci_issue, github):
    github.issues = [*github.issues, {"number": 5, "title": "nightly: tests fail on main"}]
    _finish(ci_issue, "failure")
    assert [(verb, number) for verb, number, _ in github.changes] == [("edit", "5"), ("comment", "5")]
    assert "FAILED tests/a.py::t" in github.changes[0][2] and RUN in github.changes[1][2]


def test_a_clean_run_closes_its_own_issue_only(ci_issue, github):
    _finish(ci_issue, "success success")
    assert github.changes == []
    github.issues = [*github.issues, {"number": 5, "title": "nightly: tests fail on main"}]
    _finish(ci_issue, "success success")
    assert [(verb, number) for verb, number, _ in github.changes] == [("close", "5")]


@pytest.mark.parametrize(("results", "jobs"), [
    ("success skipped", [[11, "Linux", "success", "url11", 9]]),
    ("failure skipped skipped", [[12, "The gate", "failure", "url12", 3]]),
    ("success cancelled", [[13, "macOS", "cancelled", "url13", 7]]),      # stopped at its time limit
    ("success cancelled cancelled", [[13, "macOS", "cancelled", "url13", 7], [15, "macOS 2", "cancelled", "url15", 0]]),
], ids=["skipped", "gate_failed", "time_limit", "time_limit_and_no_runner"])
def test_only_a_run_whose_every_job_succeeded_is_clean(ci_issue, github, results, jobs):
    github.jobs = jobs
    _finish(ci_issue, results)
    assert [verb for verb, _, _ in github.changes] == ["create"]


@pytest.mark.parametrize("more", [(), ("--dry-run",)], ids=["", "dry_run"])
def test_a_run_that_only_lacked_runners_leaves_the_issue_alone(ci_issue, github, capsys, more):
    """No test failed there and none was seen to pass: an open issue is neither updated nor closed."""
    github.issues = [*github.issues, {"number": 5, "title": "nightly: tests fail on main"}]
    github.jobs = [[11, "Linux 3.14 / shard 1/6", "success", "url11", 9],
                   [13, "macOS 3.14 / shard 1/2", "cancelled", "url13", 0],
                   [15, "macOS 3.14 / shard 2/2", "cancelled", "url15", 0],
                   [14, "Open, update or close the issue", None, "url14", 2]]
    _finish(ci_issue, "success cancelled", *more)
    assert github.changes == []
    assert ("GitHub had no runner for macOS 3.14 / shard 1/2, macOS 3.14 / shard 2/2; the issue stays as it is"
            in capsys.readouterr().out)


def test_a_dry_run_changes_nothing(ci_issue, github, capsys):
    _finish(ci_issue, "failure", "--dry-run")
    assert github.changes == []
    assert "FAILED tests/a.py::t" in capsys.readouterr().out


@pytest.mark.parametrize(("event", "last", "run"), [
    ("schedule", "abc", "false"),           # the commit the last green run tested
    ("schedule", "000", "true"),
    ("schedule", "", "true"),               # no green run yet
    ("workflow_dispatch", "abc", "true"),   # by hand: always
])
def test_the_gate_skips_only_a_commit_already_tested(tmp_path, event, last, run):
    fake = tmp_path / "gh"
    fake.write_text(f'#!/bin/sh\necho "$@" > "{tmp_path}/asked"\necho "{last}"\n', encoding="utf-8")
    fake.chmod(0o755)
    output = tmp_path / "output"
    subprocess.run(
        ["bash", str(SCRIPTS / "new_commits.sh"), "tests-weekly.yml"], check=True, capture_output=True,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}", "GITHUB_OUTPUT": str(output),
             "GITHUB_SHA": "abc", "GITHUB_REF_NAME": "main", "GITHUB_EVENT_NAME": event})
    assert output.read_text(encoding="utf-8") == f"run={run}\n"
    asked = (tmp_path / "asked").read_text(encoding="utf-8")
    assert "--workflow tests-weekly.yml --branch main --event schedule --status success" in asked


# --- a pull request that changes only CHANGELOG.md --------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", *args], cwd=repo, check=True,
                          capture_output=True, text=True, encoding="utf-8").stdout.strip()


def _commit(repo: Path, message: str, files: dict[str, str | None]) -> str:
    """Write *files* (None: delete the file), commit, and return the commit."""
    for name, text in files.items():
        path = repo / name
        if text is None:
            path.unlink()
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def pull_request(tmp_path):
    """``pull_request(files, main=...)`` checks out the merge commit of a pull request with *files*, as GitHub makes it
    (first parent: ``main``, which got the files of *main* meanwhile), and returns the pull request's own commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _commit(repo, "start", {"CHANGELOG.md": "old\n", "code.py": "x = 1\n", "docs/page.md": "page\n"})

    def merge(files: dict[str, str | None], main: dict[str, str | None] | None = None) -> str:
        _git(repo, "checkout", "-q", "-b", "branch")
        head = _commit(repo, "pull request", files)
        _git(repo, "checkout", "-q", "main")
        if main:
            _commit(repo, "meanwhile", main)
        _git(repo, "merge", "-q", "--no-ff", "-m", "merge", "branch")
        return head

    merge.repo = repo
    return merge


def _only_changelog(repo: Path, head: str) -> str:
    output = repo.parent / "output"
    output.write_text("", encoding="utf-8")
    subprocess.run(["bash", str(SCRIPTS / "only_changelog.sh")], cwd=repo, check=True, capture_output=True,
                   env={**os.environ, "GITHUB_OUTPUT": str(output), "PR_HEAD": head})
    return output.read_text(encoding="utf-8").strip().removeprefix("only_changelog=")


@pytest.mark.parametrize(("files", "answer"), [
    ({"CHANGELOG.md": "new\n"}, "true"),
    ({"CHANGELOG.md": "new\n", "code.py": "x = 2\n"}, "false"),
    ({"code.py": "x = 2\n"}, "false"),
    ({"docs/page.md": "other\n"}, "false"),                 # another Markdown file is not the CHANGELOG
    ({"docs/CHANGELOG.md": "new\n"}, "false"),               # nor one of the same name in a folder
    ({"CHANGELOG.md": "new\n", "code.py": None}, "false"),   # a deleted file
    ({"CHANGELOG.md": "x = 1\n", "code.py": None}, "false"),  # moved onto the CHANGELOG
])
def test_only_a_change_of_the_changelog_alone_is_one(pull_request, files, answer):
    assert _only_changelog(pull_request.repo, pull_request(files)) == answer


def test_what_main_got_meanwhile_is_not_the_pull_requests(pull_request):
    head = pull_request({"CHANGELOG.md": "new\n"}, main={"code.py": "x = 3\n"})
    assert _only_changelog(pull_request.repo, head) == "true"


def test_a_checkout_that_is_not_the_merge_commit_gives_no_skip(pull_request):
    """The first parent must be ``main``: if the second is not the pull request's commit, the script cannot tell."""
    head = pull_request({"CHANGELOG.md": "new\n"})
    assert _only_changelog(pull_request.repo, "0" * 40) == "false"
    _git(pull_request.repo, "checkout", "-q", "branch")
    assert _only_changelog(pull_request.repo, head) == "false"
