"""``--shard K/N`` (tests/_ci_shard.py) partitions the selection exactly.

CI runs the suite as N shard jobs per OS/Python cell; a test in no shard would
silently never run, one in two would run twice.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from _ci_shard import assign_modules, load_durations, module_weights, parse_shard, shard_nodeids

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parent.parent


def _ids() -> list[str]:
    ids = [f"tests/m{i}.py::test_{j}" for i in range(12) for j in range(i + 1)]
    return ids + ["tests/new.py::test_a", "tests/new.py::test_b[x]"]


@pytest.mark.parametrize("n", [1, 2, 4, 7])
def test_shards_partition_the_ids_module_atomically(n):
    ids = _ids()
    durations = {f"tests/m{i}.py": {"*": float(100 - 7 * i)} for i in range(12)}  # tests/new.py unknown
    shards = [shard_nodeids(ids, k, n, durations) for k in range(1, n + 1)]
    assert set().union(*shards) == set(ids)
    assert sum(len(s) for s in shards) == len(ids)
    for s in shards:
        for nid in s:
            same_module = {x for x in ids if x.split("::")[0] == nid.split("::")[0]}
            assert same_module <= s


def test_lpt_balances_and_is_order_independent():
    weights = {f"tests/m{i}.py": w for i, w in enumerate([50.0, 40.0, 30.0, 30.0, 20.0, 10.0])}
    a = assign_modules(weights, 2)
    b = assign_modules(dict(reversed(list(weights.items()))), 2)
    assert a == b
    loads = [sum(weights[m] for m, s in a.items() if s == i) for i in range(2)]
    assert loads == [90.0, 90.0]


def test_a_module_weighs_the_seconds_of_its_selected_tests():
    """20 s of ``test_night`` count only where it runs; the short tests count together; a new module has 3.25 s a
    test."""
    durations = {"tests/a.py": {"*": 1.5, "test_day": 4.0, "test_night": 20.0}}
    day = ["tests/a.py::test_day", "tests/a.py::test_short", "tests/new.py::test_a", "tests/new.py::test_b"]
    assert module_weights(day, durations) == {"tests/a.py": 5.5, "tests/new.py": 6.5}
    assert module_weights([*day, "tests/a.py::test_night"], durations)["tests/a.py"] == 25.5


def test_the_durations_file_has_no_entry_of_a_deleted_module():
    gone = [module for module in load_durations() if not (REPO / module).is_file()]
    assert not gone, f"delete their lines from tests/ci_durations.json: {gone}"


@pytest.mark.parametrize("bad", ["0/4", "5/4", "2", "a/b", "1/0"])
def test_parse_shard_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        parse_shard(bad)


def _collect(*args: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/calibrate", "--collect-only", "-q", "-n", "0",
         "-p", "no:cacheprovider", "-m", "not nightly_heavy and not release_only", *args],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    # The child's own report (a collection error, the session's user-folder check) is the failure message.
    assert done.returncode == 0, f"exit {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}"
    return [line for line in done.stdout.splitlines() if "::" in line]


def test_the_shard_option_partitions_a_real_marker_filtered_collection():
    full = _collect()
    shards = [_collect("--shard", f"{k}/3") for k in (1, 2, 3)]
    assert full and all(shards)
    assert sorted(x for s in shards for x in s) == sorted(full)
