"""Headless tests for the RP / calibration auxiliary-job launcher.

No real solve runs: the argv builders are monkeypatched to return tiny
``python -c`` fake commands so the worker's streaming, finalisation,
serialization, and watchdog-exemption behaviour can be exercised deterministically
against a real ``ExecutionManager`` (constructed but never ``.start()``ed — no
scheduler thread or watchdog thread runs).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import flextool.gui.calibrate_jobs as cj
import flextool.gui.execution_manager as em
from flextool.gui.calibrate_jobs import (
    CalibJobSpec,
    RpJobSpec,
    _SerialRunner,
    launch_calibration_jobs,
    launch_rp_jobs,
)
from flextool.input_writer import InputWriteError
from flextool.gui.data_models import ExecutionLimits, ProjectSettings
from flextool.gui.execution_manager import (
    ExecutionJob,
    ExecutionManager,
    JobStatus,
    JobType,
    MemoryWatchdog,
)

GB = 1024 ** 3


def _make_manager(
    tmp_path: Path, *, reserve_gb: float = 2.0, swap_allow_gb: float = 1.0
) -> ExecutionManager:
    settings = ProjectSettings()
    settings.execution_limits = ExecutionLimits(
        system_reserve_gb=reserve_gb, swap_allowance_gb=swap_allow_gb
    )
    return ExecutionManager(project_path=tmp_path, settings=settings)


def _calib_spec(scenario: str) -> CalibJobSpec:
    return CalibJobSpec(
        db_url="sqlite:///m.sqlite",
        scenario=scenario,
        source_number=1,
        iterations=1,
        sizing="timed",
    )


def _find_job(mgr: ExecutionManager, action_key: str) -> ExecutionJob:
    for j in mgr.get_jobs():
        if j.action_key == action_key:
            return j
    raise AssertionError(f"no job with action_key {action_key!r}")


# --------------------------------------------------------------------------- #
# Streaming + finalisation
# --------------------------------------------------------------------------- #

def _fake_argv(script: str, *extra: str) -> list[str]:
    return [sys.executable, "-c", script, *extra]


def test_streams_stdout_and_finishes_success(tmp_path: Path, monkeypatch) -> None:
    script = "import sys; print('hello from calib'); print('iteration 1/1'); sys.exit(0)"
    monkeypatch.setattr(cj, "build_calibrate_command", lambda *a, **k: _fake_argv(script))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")

    launch_calibration_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path,
        jobs=[_calib_spec("base")], runner=runner,
    )
    runner.wait(timeout=30)

    job = _find_job(mgr, "calibrate:base_1")
    assert job.status == JobStatus.SUCCESS
    assert job.job_type == JobType.OUTPUT_ACTION
    assert job.display_name == "Calibrate: base"
    assert job.watchdog_exempt is True
    assert "hello from calib" in job.stdout_lines
    assert "iteration 1/1" in job.stdout_lines
    # The exact command is logged first, mirroring the scenario runner.
    assert any("-c" in line for line in job.stdout_lines[:2])


def test_the_window_calibrates_into_the_folder_of_the_scenarios_source(tmp_path: Path, monkeypatch) -> None:
    """R05 B5: ``base`` of source 2 is calibrated into ``output_parquet/base_2/`` (``--output-subdir base_2``), its
    work folder is ``work/calibrate_base_2``; the legacy bare ``base/`` of source 1 is never named.  Before, the
    command named no subdir, so the calibration wrote and cleared ``output_parquet/base/``."""
    seen: list[dict] = []

    def _record(*args, **kwargs):
        seen.append(kwargs)
        return _fake_argv("import sys; sys.exit(0)")

    monkeypatch.setattr(cj, "build_calibrate_command", _record)
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")
    launch_calibration_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path, runner=runner,
        jobs=[CalibJobSpec(db_url="sqlite:///m2.sqlite", scenario="base", source_number=2, iterations=1,
                           sizing="timed")],
    )
    runner.wait(timeout=30)
    (kwargs,) = seen
    assert kwargs["output_subdir"] == "base_2"
    assert kwargs["output_location"] == str(tmp_path)
    assert Path(kwargs["work_dir"]) == tmp_path / "work" / "calibrate_base_2"
    assert _find_job(mgr, "calibrate:base_2").status == JobStatus.SUCCESS


def test_nonzero_exit_144_marks_failed(tmp_path: Path, monkeypatch) -> None:
    # exit-144 is the known intermittent calibrator exit; it must FAIL, not raise.
    script = "import sys; print('boom before exit'); sys.exit(144)"
    monkeypatch.setattr(cj, "build_calibrate_command", lambda *a, **k: _fake_argv(script))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")

    launch_calibration_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path,
        jobs=[_calib_spec("s1")], runner=runner,
    )
    runner.wait(timeout=30)

    job = _find_job(mgr, "calibrate:s1_1")
    assert job.status == JobStatus.FAILED
    assert "boom before exit" in job.stdout_lines
    assert "Process exited with code 144" in job.stdout_lines


def test_rp_job_streams_and_succeeds(tmp_path: Path, monkeypatch) -> None:
    script = "import sys; print('rp preprocess done'); sys.exit(0)"
    monkeypatch.setattr(cj, "build_rp_command", lambda *a, **k: _fake_argv(script))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")

    launch_rp_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path,
        jobs=[RpJobSpec(db_url="sqlite:///m.sqlite", scenario="base", n_rp=4, period_length=24)],
        runner=runner,
    )
    runner.wait(timeout=30)

    job = _find_job(mgr, "rp:base")
    assert job.status == JobStatus.SUCCESS
    assert job.display_name == "RP: base"
    assert "rp preprocess done" in job.stdout_lines


def test_rp_on_success_hook_runs_after_success(tmp_path: Path, monkeypatch) -> None:
    """The RP ``on_success(scenario)`` hook fires once, with the scenario name,
    only after the subprocess exits 0."""
    script = "import sys; print('rp ok'); sys.exit(0)"
    monkeypatch.setattr(cj, "build_rp_command", lambda *a, **k: _fake_argv(script))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")
    calls: list[str] = []

    launch_rp_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path,
        jobs=[RpJobSpec(
            db_url="sqlite:///m.sqlite", scenario="base", n_rp=4,
            period_length=24, on_success=calls.append,
        )],
        runner=runner,
    )
    runner.wait(timeout=30)

    assert _find_job(mgr, "rp:base").status == JobStatus.SUCCESS
    assert calls == ["base"]


def test_rp_on_success_hook_skipped_on_failure(tmp_path: Path, monkeypatch) -> None:
    """A failed RP subprocess must NOT run the post-success hook."""
    script = "import sys; sys.exit(1)"
    monkeypatch.setattr(cj, "build_rp_command", lambda *a, **k: _fake_argv(script))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")
    calls: list[str] = []

    launch_rp_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path,
        jobs=[RpJobSpec(
            db_url="sqlite:///m.sqlite", scenario="base", n_rp=4,
            period_length=24, on_success=calls.append,
        )],
        runner=runner,
    )
    runner.wait(timeout=30)

    assert _find_job(mgr, "rp:base").status == JobStatus.FAILED
    assert calls == []


def test_rp_on_success_hook_error_surfaces_in_log(tmp_path: Path, monkeypatch) -> None:
    """A hook that raises is caught and streamed into the job log, and does
    not flip the recorded success or crash the worker."""
    script = "import sys; print('rp ok'); sys.exit(0)"
    monkeypatch.setattr(cj, "build_rp_command", lambda *a, **k: _fake_argv(script))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")

    def _boom(_scenario: str) -> None:
        raise RuntimeError("wiring exploded")

    launch_rp_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path,
        jobs=[RpJobSpec(
            db_url="sqlite:///m.sqlite", scenario="base", n_rp=4,
            period_length=24, on_success=_boom,
        )],
        runner=runner,
    )
    runner.wait(timeout=30)

    job = _find_job(mgr, "rp:base")
    assert job.status == JobStatus.SUCCESS
    assert any("wiring exploded" in line for line in job.stdout_lines)


def test_a_scenario_that_cannot_be_written_gives_the_message_only(tmp_path: Path, monkeypatch, caplog) -> None:
    """The hook puts the alternative into the scenario; a database in use is told in the job's log, without a traceback."""
    monkeypatch.setattr(cj, "build_rp_command", lambda *a, **k: _fake_argv("pass"))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")

    def in_use(_scenario: str) -> None:
        raise InputWriteError("m.sqlite is in use by another program.")

    launch_rp_jobs(mgr, python_exe=sys.executable, project_path=tmp_path, runner=runner, jobs=[
        RpJobSpec(db_url="sqlite:///m.sqlite", scenario="base", n_rp=4, period_length=24, on_success=in_use)])
    runner.wait(timeout=30)
    assert "The result could not be put into the scenario: m.sqlite is in use by another program." in _find_job(mgr, "rp:base").stdout_lines
    assert not [record for record in caplog.records if record.exc_info]


# --------------------------------------------------------------------------- #
# Concurrency cap: calibration jobs never overlap
# --------------------------------------------------------------------------- #

def test_calibration_jobs_are_serialized(tmp_path: Path, monkeypatch) -> None:
    marker = tmp_path / "timeline.txt"
    # Each fake process records ENTER, sleeps, then EXIT into a shared file.
    # If the launcher serializes correctly the file strictly alternates
    # ENTER / EXIT; any overlap would produce two consecutive ENTERs.
    script = (
        "import sys, time\n"
        "p = sys.argv[1]\n"
        "open(p, 'a').write('ENTER\\n')\n"
        "time.sleep(0.3)\n"
        "open(p, 'a').write('EXIT\\n')\n"
    )
    monkeypatch.setattr(
        cj, "build_calibrate_command",
        lambda *a, **k: _fake_argv(script, str(marker)),
    )
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")

    launch_calibration_jobs(
        mgr, python_exe=sys.executable, project_path=tmp_path,
        jobs=[_calib_spec("a"), _calib_spec("b"), _calib_spec("c")],
        runner=runner,
    )
    runner.wait(timeout=60)

    events = marker.read_text(encoding="utf-8").split()
    assert events == ["ENTER", "EXIT"] * 3, events
    # Sanity: all three jobs exist and succeeded.
    for name in ("a", "b", "c"):
        assert _find_job(mgr, f"calibrate:{name}_1").status == JobStatus.SUCCESS


# --------------------------------------------------------------------------- #
# Watchdog exemption: a calibration job is never the kill victim
# --------------------------------------------------------------------------- #

class _FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.killed = False

    def poll(self):
        return None  # still running

    def kill(self):
        self.killed = True


def _running(job_id: int, *, pid: int, cap_gb: float, exempt: bool) -> ExecutionJob:
    return ExecutionJob(
        job_id=job_id,
        job_type=JobType.OUTPUT_ACTION if exempt else JobType.SCENARIO,
        scenario_name=f"job{job_id}",
        status=JobStatus.RUNNING,
        process=_FakeProc(pid),
        memory_cap_gb=cap_gb,
        watchdog_exempt=exempt,
    )


def test_exempt_calibration_job_is_not_killed(tmp_path: Path, monkeypatch) -> None:
    # RSS by pid: the exempt calibration (pid 20) is the BIGGEST overage
    # (20 GB rss, 0 estimate) and would be the victim without the exemption;
    # the normal scenario (pid 10) is 3 GB rss over a 1 GB estimate.
    rss_by_pid = {10: 3 * GB, 20: 20 * GB}

    class _FakePsProc:
        def __init__(self, pid):
            self._rss = rss_by_pid[pid]

        def memory_info(self):
            return types.SimpleNamespace(rss=self._rss)

        def children(self, recursive=False):
            return []

    monkeypatch.setattr(em.psutil, "Process", _FakePsProc)
    monkeypatch.setattr(
        em.psutil, "virtual_memory",
        lambda: types.SimpleNamespace(available=int(0.5 * GB), total=64 * GB),
    )
    monkeypatch.setattr(
        em.psutil, "swap_memory",
        lambda: types.SimpleNamespace(used=int(5 * GB)),
    )

    mgr = _make_manager(tmp_path, reserve_gb=2.0, swap_allow_gb=1.0)
    normal = _running(1, pid=10, cap_gb=1.0, exempt=False)
    calib = _running(2, pid=20, cap_gb=0.0, exempt=True)
    mgr._jobs = [normal, calib]

    wd = MemoryWatchdog(mgr)
    # Drive exactly one poll of the real _loop, then stop.
    calls = {"n": 0}

    def _wait_once(timeout=None):
        calls["n"] += 1
        return calls["n"] > 1  # False first (run body), True after (exit)

    wd._stop.wait = _wait_once  # type: ignore[method-assign]
    wd._loop()

    # The normal scenario is killed; the exempt calibration is spared even
    # though its overage is far larger. Its peak RSS is still tracked.
    assert normal.process.killed is True
    assert calib.process.killed is False
    assert normal.killed_for_memory is True
    assert calib.killed_for_memory is False
    assert calib.peak_rss_mb > 0


# --------------------------------------------------------------------------- #
# Stopping a calibration: its flextool-run supervisor records the engine run
# --------------------------------------------------------------------------- #

_REPO = Path(__file__).resolve().parents[2]
_STUB_ENGINE = _REPO / "tests" / "run_record" / "_stub_engine.py"


def test_stopping_a_calibration_job_records_the_engine_run_as_killed(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time

    import psutil

    from flextool.run_record import RUN_LOG_FILE, read_status_file

    folder = tmp_path / "output_parquet" / "base"
    # The calibrator runs the supervisor as a capturing subprocess (as calibrate/_solve.run_solve does), and the
    # supervisor runs the stub engine, which writes a running record and sleeps.
    supervisor = (
        "import sys, flextool_run_supervisor as s; "
        f"s.main(sys.argv[1:], child_cmd=[sys.executable, {str(_STUB_ENGINE)!r}])"
    )
    calibrator = (
        "import subprocess, sys; "
        f"subprocess.run([sys.executable, '-c', {supervisor!r}, {str(folder)!r}, 'sleep'], "
        "stdout=subprocess.PIPE, stderr=subprocess.STDOUT); "
        "print('calibrator went on', flush=True)"
    )
    monkeypatch.setattr(cj, "build_calibrate_command", lambda *a, **k: _fake_argv(calibrator))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")

    launch_calibration_jobs(mgr, python_exe=sys.executable, project_path=tmp_path,
                            jobs=[_calib_spec("base")], runner=runner)
    deadline = time.monotonic() + 60
    log = folder / RUN_LOG_FILE
    while not (log.exists() and "sleeping" in log.read_text(encoding="utf-8")):
        assert time.monotonic() < deadline, "the stub engine did not start"
        time.sleep(0.05)
    job = _find_job(mgr, "calibrate:base_1")
    tree = psutil.Process(job.process.pid).children(recursive=True)
    assert len(tree) == 2  # the supervisor and its engine
    stop_file = getattr(job, "stop_file", None)

    mgr.kill_job(job.job_id)
    for stopper in [w for w in mgr._live_waits if isinstance(w, threading.Thread)]:
        stopper.join(60)
    runner.wait(timeout=60)

    record = read_status_file(folder)
    assert record["state"] == "killed"
    assert record["error"]["message"] == "stopped from the FlexTool window"
    assert job.status == JobStatus.KILLED
    # The calibrator is not killed with its supervisors: it goes on after its solve stopped (the real one then
    # puts the earlier calibration back) and ends by itself.
    assert "calibrator went on" in job.stdout_lines
    assert not any(p.is_running() and p.status() != psutil.STATUS_ZOMBIE for p in tree)
    assert stop_file is not None and not stop_file.parent.exists()


def test_a_stopped_calibration_that_does_not_end_is_killed_after_its_grace(tmp_path: Path, monkeypatch) -> None:
    """A calibrator that ignores its stop file is killed once its grace (here 0.5 s) is over."""
    import threading
    import time

    monkeypatch.setattr(em, "AUX_RESTORE_GRACE_S", 0.5)
    script = "import time; print('started', flush=True); time.sleep(60)"
    monkeypatch.setattr(cj, "build_calibrate_command", lambda *a, **k: _fake_argv(script))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")
    launch_calibration_jobs(mgr, python_exe=sys.executable, project_path=tmp_path,
                            jobs=[_calib_spec("base")], runner=runner)
    job = _find_job(mgr, "calibrate:base_1")
    deadline = time.monotonic() + 30
    while "started" not in job.stdout_lines:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    proc = job.process
    started = time.monotonic()
    mgr.kill_job(job.job_id)
    for stopper in [w for w in mgr._live_waits if isinstance(w, threading.Thread)]:
        stopper.join(30)
    runner.wait(timeout=30)
    assert proc.poll() is not None
    assert time.monotonic() - started < 20  # the grace, not the script's 60 s
    assert job.status == JobStatus.KILLED


# --------------------------------------------------------------------------- #
# Queued jobs are listed at once and stopped by "Kill all"
# --------------------------------------------------------------------------- #

def test_kill_all_stops_the_queued_calibrations(tmp_path: Path, monkeypatch) -> None:
    """Calibrations a, b, c (2 s each): all three are listed at once (a RUNNING, b and c PENDING); "Kill all" while
    a runs stops all three and b and c never start (before, only a was listed and stopped, then b and c ran).  A
    project switch stops the old project's jobs with the same ``kill_all``."""
    import time

    marker = tmp_path / "started.txt"
    script = "import sys, time; open(sys.argv[1], 'a').write(sys.argv[2] + '\\n'); time.sleep(2)"
    names = iter(["a", "b", "c"])
    monkeypatch.setattr(cj, "build_calibrate_command",
                        lambda *a, **k: _fake_argv(script, str(marker), next(names)))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")
    launch_calibration_jobs(mgr, python_exe=sys.executable, project_path=tmp_path, runner=runner,
                            jobs=[_calib_spec("a"), _calib_spec("b"), _calib_spec("c")])
    deadline = time.monotonic() + 30
    while not marker.exists():
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert [(j.display_name, j.status) for j in mgr.get_jobs()] == [
        ("Calibrate: a", JobStatus.RUNNING), ("Calibrate: b", JobStatus.PENDING), ("Calibrate: c", JobStatus.PENDING)]
    assert mgr.has_pending_or_running()

    mgr.kill_all()
    runner.wait(timeout=60)
    assert [j.status for j in mgr.get_jobs()] == [JobStatus.KILLED] * 3
    assert marker.read_text(encoding="utf-8").split() == ["a"]
    assert not mgr.has_pending_or_running()


def test_a_removed_queued_rp_run_does_not_start(tmp_path: Path, monkeypatch) -> None:
    """An RP run removed from the list while it waits is not run."""
    marker = tmp_path / "ran.txt"
    script = "import sys, time; time.sleep(0.5); open(sys.argv[1], 'a').write(sys.argv[2] + '\\n')"
    names = iter(["first", "second"])
    monkeypatch.setattr(cj, "build_rp_command", lambda *a, **k: _fake_argv(script, str(marker), next(names)))
    mgr = _make_manager(tmp_path)
    runner = _SerialRunner("test")
    launch_rp_jobs(mgr, python_exe=sys.executable, project_path=tmp_path, runner=runner,
                   jobs=[RpJobSpec(db_url="sqlite:///m.sqlite", scenario=s, n_rp=2, period_length=24)
                         for s in ("first", "second")])
    mgr.remove_job(_find_job(mgr, "rp:second").job_id)
    runner.wait(timeout=30)
    assert marker.read_text(encoding="utf-8").split() == ["first"]
