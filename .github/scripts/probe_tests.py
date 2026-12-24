"""Run a few tests many times on one CI runner and keep everything needed to read a failure or a hang.

Usage: ``python .github/scripts/probe_tests.py --out DIR --repeat N NODEID [NODEID ...]``

The ``probe`` job of ``.github/workflows/tests.yml`` (a manual run with the ``only`` input) calls it.  It writes:

* ``DIR/runner_facts.txt``: the system, processor and memory, the CPUs Python sees, ``python -VV``, ``pip freeze``
  and the highspy and polars builds;
* ``DIR/serial/<test>/<k>/``: repetition *k* of one test, alone and without xdist workers (``-n 0``): ``pytest.log``,
  ``highs.log`` (every HiGHS solve of the run, appended), ``last_model.mps`` (the model of the run's last solve
  that started: after a hang, the model that hung) and ``watchdog/`` (``tests/_support/watchdog.py``: the stuck
  test's Python stacks and the native snapshot: ``sample`` stacks, ``vm_stat``, ``top``);
* ``DIR/xdist/``: the same, once for the modules of the tests together under ``-n logical``, as a CI shard runs
  them (a module with its other tests, the other workers busy).

The tests' solver option folder starts with a ``highs.opt`` (``FLEXTOOL_TEST_SOLVER_OPTION_FILES``,
``tests/user_dirs_guard.py``): FlexTool's packaged options plus the log and model files.  Each run gets
``--timeout=TIMEOUT`` (default 300 s), so a hang costs minutes, not the suite's 900 s.  A summary table of the
runs (exit code, seconds) goes to the log and to ``DIR/summary.txt``.  The exit code is 1 when any run failed.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HIGHS_TEMPLATE = REPO / "flextool" / "solver_config" / "highs.opt.template"


def _command(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                              check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"$ {' '.join(cmd)}\n(failed: {exc})\n\n"
    return f"$ {' '.join(cmd)}  (exit {proc.returncode})\n{proc.stdout}{proc.stderr}\n"


_PYTHON_FACTS = r"""
import importlib.metadata as md, os, platform, sys
print("platform:", platform.platform(), platform.machine())
print("os.cpu_count():", os.cpu_count())
if hasattr(os, "sched_getaffinity"):
    print("sched_getaffinity:", len(os.sched_getaffinity(0)))
if hasattr(os, "process_cpu_count"):
    print("os.process_cpu_count():", os.process_cpu_count())
import psutil
print("psutil cpu_count logical/physical:", psutil.cpu_count(True), psutil.cpu_count(False))
print("memory GiB total/available:", round(psutil.virtual_memory().total / 2**30, 2),
      round(psutil.virtual_memory().available / 2**30, 2))
import highspy
h = highspy.Highs()
print("highspy", md.version("highspy"), "HiGHS", h.version(), "githash", h.githash())
print("highspy file:", highspy.__file__)
import polars
print("polars file:", polars.__file__)
polars.show_versions()
try:
    print("polars build_info:", polars.build_info())
except Exception as exc:
    print("polars build_info: n/a", exc)
"""


def runner_facts() -> str:
    parts = []
    if sys.platform == "darwin":
        parts += [_command(["sw_vers"]),
                  _command(["sysctl", "hw.ncpu", "hw.physicalcpu", "hw.logicalcpu", "hw.memsize",
                            "machdep.cpu.brand_string", "hw.perflevel0.physicalcpu", "hw.perflevel1.physicalcpu"])]
    elif sys.platform.startswith("linux"):
        parts += [_command(["lscpu"]), _command(["free", "-m"])]
    else:
        parts += [_command(["systeminfo"])]
    if sys.platform != "win32":
        parts.append(_command(["uname", "-a"]))
    parts += [_command([sys.executable, "-VV"]), _command([sys.executable, "-c", _PYTHON_FACTS]),
              _command([sys.executable, "-m", "pip", "freeze"])]
    return f"platform.platform(): {platform.platform()}\n\n" + "".join(parts)


def _write_options(folder: Path, run_dir: Path) -> None:
    """The ``highs.opt`` of one run: the packaged options, the solver's log and the model of each solve."""
    folder.mkdir(parents=True, exist_ok=True)
    text = HIGHS_TEMPLATE.read_text(encoding="utf-8")
    text += ("\n# probe_tests.py: the solver's log and the model of each solve (the last one is kept)\n"
             f"output_flag=true\nlog_file={run_dir / 'highs.log'}\n"
             f"write_model_to_file=true\nwrite_model_file={run_dir / 'last_model.mps'}\n")
    (folder / "highs.opt").write_text(text, encoding="utf-8")


def _slug(nodeid: str) -> str:
    """A file name for a node id: letters, digits, ``_ . -`` only (no free text in a file name on Windows)."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid.split("::", 1)[-1])[:80]


def run_pytest(args: list[str], run_dir: Path, timeout: float) -> tuple[int, float]:
    """One pytest run with its own option file, watchdog folder and log; prints the log and any watchdog file."""
    run_dir.mkdir(parents=True, exist_ok=True)
    options = run_dir / "solver_options"
    _write_options(options, run_dir)
    env = {**os.environ, "FLEXTOOL_TEST_SOLVER_OPTION_FILES": str(options),
           "FLEXTOOL_TEST_WATCHDOG_DIR": str(run_dir / "watchdog"), "FLEXTOOL_AUTOSCALE_STRICT": "1"}
    cmd = [sys.executable, "-m", "pytest", *args, "-v", "--tb=long", f"--timeout={timeout:g}", "-p", "no:cacheprovider",
           "-m", "not csv_reload and not axis_enums and not release_only"]
    print(f"\n===== {run_dir.relative_to(run_dir.parents[2])}: {' '.join(cmd[3:])}", flush=True)
    started = time.monotonic()
    with open(run_dir / "pytest.log", "w", encoding="utf-8") as log:
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    seconds = time.monotonic() - started
    log_text = (run_dir / "pytest.log").read_text(encoding="utf-8", errors="replace")
    print(log_text if proc.returncode else "\n".join(log_text.splitlines()[-5:]), flush=True)
    for dump in sorted((run_dir / "watchdog").glob("*")):
        print(f"----- {dump.name} -----\n{dump.read_text(encoding='utf-8', errors='replace')}", flush=True)
    print(f"===== exit {proc.returncode} in {seconds:.1f} s", flush=True)
    return proc.returncode, seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("nodeids", nargs="+")
    args = parser.parse_args(argv)
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    facts = runner_facts()
    (out / "runner_facts.txt").write_text(facts, encoding="utf-8")
    print(facts, flush=True)

    rows: list[tuple[str, int, float]] = []
    for nodeid in args.nodeids:
        for k in range(1, args.repeat + 1):
            code, seconds = run_pytest([nodeid, "-n", "0"], out / "serial" / _slug(nodeid) / f"{k:02d}",
                                       args.timeout)
            rows.append((f"serial {k:02d} {nodeid}", code, seconds))
    modules = list(dict.fromkeys(nodeid.split("::", 1)[0] for nodeid in args.nodeids))
    code, seconds = run_pytest([*modules, "-n", "logical"], out / "xdist" / "modules" / "01", args.timeout)
    rows.append((f"xdist -n logical {' '.join(modules)}", code, seconds))

    summary = "\n".join(f"exit {code:>3}  {seconds:8.1f} s  {label}" for label, code, seconds in rows)
    (out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(f"\n===== summary\n{summary}", flush=True)
    return 1 if any(code for _, code, _ in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
