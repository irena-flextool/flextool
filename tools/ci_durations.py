"""Rebuild ``tests/ci_durations.json``, the seconds that balance the CI shards (``--shard``, ``tests/_ci_shard.py``).

Usage (``gh`` logged in; it only reads)::

    gh run list --workflow tests.yml --status success --limit 10
    python tools/ci_durations.py <run id> <run id> <run id> [--logs FOLDER]
    python tools/ci_durations.py --local LOG [LOG ...]

It reads the logs of the successful Linux shard jobs of the runs, at least three: one runner can be twice as fast as
another, and the first tests of a worker pay for what the later ones share.  Add a nightly run for the tests that only
the night has.  ``--logs`` keeps the logs in a folder and takes those that are there already.

The seconds of a test, from the ``pytest -v`` lines (``<time> <test>`` when it starts, ``<time> [gw0] [ 5%] PASSED
<test>`` when it ends):

* from its start to its end, and on to the start of the worker's next test (the end of module fixtures);
* the first test of a worker counts from the first output of the run, when the worker started it;
* times the reference start-up / the start-up of the job.  The start-up (from ``runner:``, printed by
  ``.github/scripts/peak_mem.py``, to the first test) is the same work in every job, so it measures the runner;
* the median over the jobs that ran the test.

``--local`` adds estimates of the modules that no CI run has had yet, before the first run of a branch with many: from the output of ``pytest --durations=0`` on
the developer's machine, times ``LOCAL_FACTOR``.  The entries that are there stay; the next rebuild replaces the estimates.

The file: ``source`` (runs, commits, date) and ``modules``, module -> test -> seconds.  ``*`` holds the tests under
``LISTED_SECONDS`` together.  Never edited by hand: a new module weighs a default per test until the next rebuild, and a
deleted module is deleted from the file (``tests/test_ci_shard.py``).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUTPUT = REPO / "tests" / "ci_durations.json"
GITHUB_REPO = "irena-flextool/flextool"
MIN_RUNS = 3
#: Seconds from ``runner:`` to the first test on the runner whose seconds the file gives (the median of December 2026).
REFERENCE_STARTUP = 53.8
#: A test of at least this many seconds has a line of its own.
LISTED_SECONDS = 3.0
REST = "*"
#: Seconds of a CI worker for one of a worker on the developer's machine (the modules of the file in December 2026: 19 765 s there, 12 212 s here).
LOCAL_FACTOR = 1.62

_STAMP = r"(\S+)Z "
_RUNNER = re.compile(_STAMP + r"runner: \d+ logical")
_START = re.compile(_STAMP + r"(tests/\S+?\.py::.*?) *$")
_LOCAL = re.compile(r"([\d.]+)s (?:setup|call|teardown) +(tests/\S+?\.py::.*?) *$")
_RESULT = re.compile(_STAMP + r"\[(gw\d+)\] \[ *\d+%\] [A-Z]+ (tests/\S+?\.py::.*?) *$")


def _time(stamp: str) -> float:
    return dt.datetime.fromisoformat(stamp[:26] + "+00:00").timestamp()


def seconds_of_job(log: str) -> dict[str, float]:
    """Test -> seconds of one job's *log*, on the reference runner."""
    runner = first = None
    started: dict[str, float] = {}
    last: dict[str, tuple[str, float]] = {}     # worker -> its last test and when that ended
    out: dict[str, float] = defaultdict(float)
    for line in log.splitlines():
        if runner is None:
            if match := _RUNNER.match(line):
                runner = _time(match[1])
        elif match := _RESULT.match(line):
            end, worker, test = _time(match[1]), match[2], match[3]
            if worker not in last:
                start = first
            elif last[worker][0] == test:       # a second line of the test, for its teardown
                start = last[worker][1]
            else:
                before, ended = last[worker]
                start = started.get(test, ended)
                out[before] += start - ended
            out[test] += end - start
            last[worker] = test, end
        elif match := _START.match(line):
            started[match[2]] = _time(match[1])
            first = started[match[2]] if first is None else first
    if not out:
        raise ValueError("no `runner:` line followed by `pytest -v` lines of xdist workers")
    factor = REFERENCE_STARTUP / (first - runner)
    return {test: seconds * factor for test, seconds in out.items()}


def combined(jobs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Module -> test -> seconds: the median of each test over the *jobs* that ran it, the short ones summed."""
    measured: dict[str, list[float]] = defaultdict(list)
    for job in jobs:
        for test, seconds in job.items():
            measured[test].append(seconds)
    modules: dict[str, dict[str, float]] = defaultdict(lambda: {REST: 0.0})
    for nodeid, values in sorted(measured.items()):
        module, _, test = nodeid.partition("::")
        seconds = statistics.median(values)
        if seconds >= LISTED_SECONDS:
            modules[module][test] = round(seconds, 1)
        else:
            modules[module][REST] += seconds
    return {module: {**tests, REST: round(tests[REST], 1)} for module, tests in modules.items()}


def add_local(data: dict, logs: list[str]) -> list[str]:
    """Add the modules that the durations file *data* lacks, with the seconds of the ``--durations=0`` lines of the *logs*; returns them."""
    seconds: dict[str, float] = defaultdict(float)
    for line in "\n".join(logs).splitlines():
        if match := _LOCAL.match(line):
            seconds[match[2]] += float(match[1]) * LOCAL_FACTOR
    new = {module: tests for module, tests in combined([seconds]).items() if module not in data["modules"] and (REPO / module).is_file()}
    data["modules"] |= new
    data["source"]["estimated"] = sorted({*data["source"].get("estimated", ()), *new})
    return sorted(new)


def file_text(source: dict, modules: dict[str, dict[str, float]]) -> str:
    """The text of the durations file: one line per module."""
    lines = ",\n".join(f"  {json.dumps(module)}: {json.dumps(modules[module])}" for module in sorted(modules))
    return f'{{\n "source": {json.dumps(source)},\n "modules": {{\n{lines}\n }}\n}}\n'


def _gh(*args: str) -> str:
    done = subprocess.run(["gh", "api", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise SystemExit(f"gh api {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def linux_shard_logs(run: str, folder: Path) -> tuple[str, list[Path]]:
    """The commit of *run* and the logs of its successful Linux shard jobs, fetched into *folder* unless there."""
    listing = folder / f"{run}.json"
    if not listing.exists():
        listing.write_text(_gh(f"repos/{GITHUB_REPO}/actions/runs/{run}/jobs?per_page=100"), encoding="utf-8")
    jobs = json.loads(listing.read_text(encoding="utf-8"))["jobs"]
    logs = []
    for job in jobs:
        if job["conclusion"] == "success" and "ubuntu-latest" in job["labels"] and re.search(
                r"shard \d+/\d+", job["name"]):
            log = folder / f"{run}-{job['id']}.log"
            if not log.exists():
                log.write_text(_gh(f"repos/{GITHUB_REPO}/actions/jobs/{job['id']}/logs"), encoding="utf-8")
            logs.append(log)
    if not logs:
        raise SystemExit(f"run {run} has no successful Linux shard job")
    return jobs[0]["head_sha"], logs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="*", metavar="run id", help=f"at least {MIN_RUNS} runs of the Tests workflows")
    ap.add_argument("--logs", type=Path, default=None, help="keep the logs in this folder, take those already there")
    ap.add_argument("-o", "--output", type=Path, default=OUTPUT)
    ap.add_argument("--local", type=Path, nargs="+", default=None, metavar="LOG", help="add estimates of new modules from logs of pytest --durations=0")
    args = ap.parse_args(argv)
    if args.local:
        if args.runs:
            ap.error("give runs or --local, not both")
        data = json.loads(args.output.read_text(encoding="utf-8"))
        new = add_local(data, [log.read_text(encoding="utf-8", errors="replace") for log in args.local])
        args.output.write_text(file_text(data["source"], data["modules"]), encoding="utf-8", newline="\n")
        print(f"{args.output}: {len(new)} modules added, {sum(sum(data['modules'][module].values()) for module in new):.0f} s")
        return 0
    if len(set(args.runs)) < MIN_RUNS:
        ap.error(f"give at least {MIN_RUNS} different runs")
    with tempfile.TemporaryDirectory() as temporary:
        folder = args.logs or Path(temporary)
        folder.mkdir(parents=True, exist_ok=True)
        commits, jobs = {}, []
        for run in sorted(set(args.runs)):
            commits[run], logs = linux_shard_logs(run, folder)
            jobs += [seconds_of_job(log.read_text(encoding="utf-8")) for log in logs]
    modules = combined(jobs)
    gone = sorted(module for module in modules if not (REPO / module).exists())
    for module in gone:
        del modules[module]
    source = {"runs": commits, "linux_shard_jobs": len(jobs), "reference_startup_seconds": REFERENCE_STARTUP,
              "date": dt.date.today().isoformat()}
    args.output.write_text(file_text(source, modules), encoding="utf-8", newline="\n")
    seconds = sum(sum(tests.values()) for tests in modules.values())
    print(f"{args.output}: {len(modules)} modules, {seconds:.0f} s, from {len(jobs)} jobs of {len(commits)} runs")
    once = sorted(module for module in modules if sum(any(t.startswith(f"{module}::") for t in j) for j in jobs) < 3)
    print(f"measured in fewer than three jobs: {len(once)} modules {once[:10]}")
    print(f"left out, no longer in the repository: {gone}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
