"""``tools/ci_durations.py`` on logs written by hand: whose seconds are whose, the speed of the runner, the median."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parents[1]
#: Modules that the tool keeps (they exist) and one that it leaves out.
A, B, GONE = "tests/test_ci_shard.py", "tests/test_blocks.py", "tests/test_was_deleted.py"


@pytest.fixture(scope="module")
def tool():
    spec = importlib.util.spec_from_file_location("ci_durations", REPO / "tools" / "ci_durations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _log(speed: float = 1.0, module: str = A) -> str:
    """Two workers; the runner starts at 0 s and shows the first test at 40 s.  *speed* 2: everything takes twice as
    long."""
    events = [
        (0, "runner: 4 logical / 2 physical cores, 15.6 GiB RAM, 14.2 GiB available"),
        (40, f"{module}::test_one "),
        (40, f"{B}::test_named[a b] "),
        (46, f"[gw0] [ 25%] PASSED {module}::test_one "),
        (47, f"{module}::test_two "),               # 1 s for the fixtures that end after test_one
        (47, f"[gw1] [ 50%] PASSED {B}::test_named[a b] "),
        (50, f"[gw0] [ 75%] SKIPPED {module}::test_two "),
        (51, f"{B}::test_named[a c] "),             # 4 s after test_named[a b]
        (62, f"[gw1] [100%] PASSED {B}::test_named[a c] "),
        (63, "==== 3 passed, 1 skipped in 63.00s (0:01:03) ===="),
    ]
    return "".join(f"2026-12-23T17:{int(s * speed) // 60:02d}:{s * speed % 60:010.7f}Z {text}\n" for s, text in events)


@pytest.mark.parametrize("speed", [1.0, 2.0])
def test_a_test_has_its_own_time_and_the_gap_after_it_on_the_reference_runner(tool, speed):
    """The start-up of 40 s is 53.8 s on the reference runner; a runner of half the speed gives the same seconds."""
    seconds = tool.seconds_of_job(_log(speed))
    by_hand = {f"{A}::test_one": 6 + 1, f"{A}::test_two": 3, f"{B}::test_named[a b]": 7 + 4,
               f"{B}::test_named[a c]": 11}
    assert seconds == pytest.approx({test: value * 53.8 / 40 for test, value in by_hand.items()}, abs=1e-4)


def test_a_log_without_the_runner_or_the_tests_is_refused(tool):
    with pytest.raises(ValueError, match="runner:"):
        tool.seconds_of_job(_log().replace("runner:", "machine:"))
    with pytest.raises(ValueError, match="pytest -v"):
        tool.seconds_of_job(_log().split("\n")[0])


def test_the_median_of_the_jobs_and_the_short_tests_together(tool):
    jobs = [{f"{A}::long": 4.0, f"{A}::short": 0.4}, {f"{A}::long": 30.0, f"{A}::short": 0.5, f"{A}::other": 0.7},
            {f"{A}::long": 5.0, f"{A}::short": 0.9}]
    assert tool.combined(jobs) == {A: {"*": 1.2, "long": 5.0}}


def test_the_file_names_its_runs_and_leaves_out_deleted_modules(tool, tmp_path, capsys):
    for run in ("11", "12", "13"):
        jobs = [("Linux 3.14 / shard 1/2", "ubuntu-latest", "success", _log()),
                ("Linux 3.14 / shard 2/2", "ubuntu-latest", "success", _log(module=GONE)),
                ("Windows 3.14 / shard 1/3", "windows-latest", "success", ""),
                ("Linux 3.14 / shard 2/2", "ubuntu-latest", "failure", ""),
                ("Verify master template is up to date", "ubuntu-latest", "success", "")]
        (tmp_path / f"{run}.json").write_text(json.dumps({"jobs": [
            {"id": i, "name": name, "labels": [system], "conclusion": conclusion, "head_sha": f"c{run}"}
            for i, (name, system, conclusion, _text) in enumerate(jobs)]}), encoding="utf-8")
        for i, (*_, text) in enumerate(jobs):
            if text:
                (tmp_path / f"{run}-{i}.log").write_text(text, encoding="utf-8")
    out = tmp_path / "durations.json"
    assert tool.main(["11", "12", "13", "--logs", str(tmp_path), "-o", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["source"].pop("date")
    assert data["source"] == {"runs": {"11": "c11", "12": "c12", "13": "c13"}, "linux_shard_jobs": 6,
                              "reference_startup_seconds": 53.8}
    assert data["modules"] == {A: {"*": 0.0, "test_one": 9.4, "test_two": 4.0},
                               B: {"*": 0.0, "test_named[a b]": 14.8, "test_named[a c]": 14.8}}
    assert GONE in capsys.readouterr().out


def test_a_log_of_this_machine_adds_only_the_modules_that_the_file_lacks(tool, tmp_path, capsys):
    """1.62 CI seconds for one here: 5 + 1 s are 9.72, 0.5 s are 0.81."""
    out, log = tmp_path / "durations.json", tmp_path / "local.log"
    out.write_text(json.dumps({"source": {"runs": {"11": "c11"}}, "modules": {A: {"*": 1.0}}}), encoding="utf-8")
    log.write_text(f"5.00s call     {B}::test_long[a b]\n1.00s setup    {B}::test_long[a b]\n0.50s call     {B}::test_short\n9.00s call     {A}::test_one\n"
                   f"9.00s call     {GONE}::test_x\n(3 durations < 0.005s hidden.)\n", encoding="utf-8")
    assert tool.main(["--local", str(log), "-o", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "source": {"runs": {"11": "c11"}, "estimated": [B]}, "modules": {A: {"*": 1.0}, B: {"*": 0.8, "test_long[a b]": 9.7}}}
    assert "1 modules added" in capsys.readouterr().out


def test_fewer_than_three_runs_are_refused(tool, capsys):
    with pytest.raises(SystemExit):
        tool.main(["11", "12", "12"])
    assert "at least 3 different runs" in capsys.readouterr().err
