"""The GitHub issue of a CI run that nobody waits for: opened when the run finds a problem, updated by the next run
that finds one, closed by the next clean run.  One open issue per kind of run (its title and label).

The weekly canary uses the functions (``dependency_caps.py issue``).  The nightly and the weekly tests
(``.github/workflows/tests-nightly.yml``, ``tests-weekly.yml``) end with this script::

    python .github/scripts/ci_issue.py --run-name nightly --results "success failure success" \
        --run-id 123 --run-url https://github.com/<owner>/<repo>/actions/runs/123 [--dry-run]

``--results`` are the results of the run's jobs: anything but ``success`` is a problem.  The issue lists the failed
jobs of the run and the failed tests in their logs.  A job that GitHub gave no runner ran no test: when that is all
that is wrong with the run, the issue stays as it is.  Uses the ``gh`` CLI (``GH_TOKEN``, ``GH_REPO``) and the standard
library only.  ``--dry-run`` reads the run, but prints what it would do to the issue.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from typing import NamedTuple

#: GitHub refuses a longer issue body (65,536 characters).
MAX_BODY = 60_000
_JOB_LOG_TIME = re.compile(r"^\ufeff?\d{4}-\d\d-\d\dT[\d:.]+Z ")


class Issue(NamedTuple):
    title: str
    label: str
    label_description: str


#: The issue of each scheduled test workflow, by ``--run-name``.
TEST_RUNS = {
    "nightly": Issue("nightly: tests fail on main", "scheduled-tests", "Nightly and weekly test runs"),
    "weekly": Issue("weekly: tests fail on Windows or macOS", "scheduled-tests", "Nightly and weekly test runs"),
}


def gh(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["gh", *args], input=stdin, check=True, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout.strip()


def _open_number(issue: Issue) -> str | None:
    listed = gh("issue", "list", "--state", "open", "--label", issue.label, "--json", "number,title", "--limit", "100")
    return next((str(i["number"]) for i in json.loads(listed or "[]") if i["title"] == issue.title), None)


def settle(issue: Issue, *, problem: str | None, run_url: str, clean: str, dry_run: bool) -> None:
    """Bring *issue* in line with a run: *problem* is the issue's text, or None after a clean run, which closes an open
    issue with the comment *clean*."""
    if dry_run:
        print(f"DRY RUN: issue {issue.title!r}: " + (f"close: {clean}" if problem is None else f"open or update:\n{problem}"))
        return
    number = _open_number(issue)
    if problem is None:
        if number:
            gh("issue", "close", number, "--comment", clean)
        print("clean run; " + (f"closed #{number}" if number else "no open issue"))
        return
    problem = problem[:MAX_BODY]
    if number:
        gh("issue", "edit", number, "--body-file", "-", stdin=problem)
        gh("issue", "comment", number, "--body", f"Still open after run {run_url}.")
        print(f"updated #{number}")
        return
    gh("label", "create", issue.label, "--force", "--color", "fbca04", "--description", issue.label_description)
    print("opened " + gh("issue", "create", "--title", issue.title, "--label", issue.label, "--body-file", "-",
                         stdin=problem))


def failed_tests(log: str, limit: int = 60) -> str:
    """The failures and the last line of pytest's summary in *log*: pytest's output, or the log of a CI job."""
    lines = [_JOB_LOG_TIME.sub("", line) for line in log.splitlines()]
    failed = [line for line in lines if line.startswith(("FAILED ", "ERROR "))]
    summary = [line for line in lines if re.match(r"^=+ .*(passed|failed|error).* =+$", line)]
    out = [line[:300] for line in failed[:limit]]
    if len(failed) > limit:
        out.append(f"... and {len(failed) - limit} more")
    return "\n".join(out + summary[-1:]) or "(no failures listed)"


class Job(NamedTuple):
    id: int
    name: str
    conclusion: str
    url: str
    steps: int

    @property
    def got_no_runner(self) -> bool:
        """GitHub cancels a job that waited too long for a runner, before its first step.  A job cancelled at its time
        limit has steps."""
        return self.conclusion == "cancelled" and self.steps == 0


def failed_jobs(run_id: str) -> list[Job]:
    """The jobs of the run that ended without success."""
    listed = gh("api", "--paginate", f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/jobs?per_page=100",
                "--jq", ".jobs[] | [.id, .name, .conclusion, .html_url, (.steps | length)] | @json")
    jobs = [Job(*json.loads(line)) for line in listed.splitlines()]
    return [job for job in jobs if job.conclusion not in (None, "success", "skipped", "neutral")]   # None: this job itself


def described(jobs: list[Job]) -> str:
    """Markdown: *jobs*, each with the failed tests in its log."""
    parts = []
    for job in jobs:
        try:
            tests = failed_tests(gh("api", f"repos/{{owner}}/{{repo}}/actions/jobs/{job.id}/logs"), limit=20)
        except subprocess.CalledProcessError:
            tests = "(the job has no log)"
        parts.append(f"**[{job.name}]({job.url})**: {job.conclusion}\n```\n{tests}\n```")
    return "\n\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-name", choices=sorted(TEST_RUNS), required=True)
    parser.add_argument("--results", required=True, help="the results of the run's jobs, separated by spaces")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    problem = None
    if set(args.results.split()) != {"success"}:
        jobs = failed_jobs(args.run_id)
        if jobs and all(job.got_no_runner for job in jobs):
            print("no test failed, but GitHub had no runner for " + ", ".join(job.name for job in jobs)
                  + "; the issue stays as it is")
            return 0
        problem = (f"Opened and updated by the {args.run_name} tests (`.github/workflows/tests-{args.run_name}.yml`); "
                   f"the next clean run closes it.\n\nLatest run: {args.run_url}\n\n{described(jobs)}\n")
    settle(TEST_RUNS[args.run_name], problem=problem, run_url=args.run_url, clean=f"Run {args.run_url} is clean. Closing.",
           dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
