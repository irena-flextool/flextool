"""``--shard K/N``: run one of N time-balanced, module-atomic slices of the suite.

CI (``.github/workflows/test-shards.yml``) runs the suite on each OS/Python
cell as N matrix jobs, each passing ``--shard K/N``.  The split:

* is **module-atomic** — every test of a file lands in the same shard, so a
  module-scoped fixture is built once (the same reason the suite runs with
  ``--dist loadfile``; within a shard xdist still distributes by file);
* is **time-balanced** — modules are weighted by the recorded CI worker
  seconds of their selected tests (``tests/ci_durations.json``) and placed
  greedily, heaviest first, into the currently lightest shard (LPT).  A module
  missing from the file (a new one) weighs
  ``len(its selected tests) * DEFAULT_SECONDS_PER_TEST``;
* is **deterministic** — it depends only on the selected test ids and the
  committed durations file (ties broken by module path, then shard index), so
  every xdist worker and every shard job computes the same assignment;
* runs **after** ``-m`` / ``-k`` / ``--platform-set`` / ``--regenerate`` deselection (``trylast``),
  so the N shards partition exactly the set the same command would run
  unsharded (checked by ``tests/test_ci_shard.py``).

The durations file is written by ``tools/ci_durations.py`` from CI runs, never by
hand (see CONTRIBUTING "Running Tests").
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

DURATIONS_FILE = Path(__file__).parent / "ci_durations.json"
# Mean worker seconds per test over the recorded Linux CI runs (~789 worker-min
# over ~14 600 tests); the weight of one test of a module not in the file.
DEFAULT_SECONDS_PER_TEST = 3.25


def parse_shard(value: str) -> tuple[int, int]:
    """``"K/N"`` -> ``(K, N)`` with ``1 <= K <= N``; raises ``ValueError`` otherwise."""
    try:
        k_str, n_str = value.split("/")
        k, n = int(k_str), int(n_str)
    except ValueError:
        raise ValueError(f"--shard expects K/N (e.g. 2/4), got {value!r}") from None
    if not 1 <= k <= n:
        raise ValueError(f"--shard {value!r}: need 1 <= K <= N")
    return k, n


def load_durations(path: Path = DURATIONS_FILE) -> dict[str, dict[str, float]]:
    """Module path (``tests/...py``) -> test (the node id after ``::``; ``*``: the short ones together) -> recorded
    worker seconds."""
    return json.loads(path.read_text(encoding="utf-8"))["modules"]


def module_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


def module_weights(nodeids: Iterable[str], durations: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Module -> the seconds of its tests among *nodeids*: the recorded ones, the default per test of a new module."""
    selected: dict[str, set[str]] = {}
    for nodeid in nodeids:
        module, _, test = nodeid.partition("::")
        selected.setdefault(module, set()).add(test)
    return {
        module: sum(seconds for test, seconds in durations[module].items() if test == "*" or test in tests)
        if module in durations else len(tests) * DEFAULT_SECONDS_PER_TEST
        for module, tests in selected.items()
    }


def assign_modules(weights: Mapping[str, float], n: int) -> dict[str, int]:
    """Module -> shard index (0-based) by LPT over the modules' *weights*."""
    loads = [0.0] * n
    out: dict[str, int] = {}
    for m in sorted(weights, key=lambda m: (-weights[m], m)):
        i = min(range(n), key=lambda j: (loads[j], j))
        out[m] = i
        loads[i] += weights[m]
    return out


def shard_nodeids(
    nodeids: Iterable[str], k: int, n: int, durations: Mapping[str, Mapping[str, float]]
) -> set[str]:
    """The node ids (of ``nodeids``) that shard ``k`` of ``n`` (1-based) runs."""
    ids = list(nodeids)
    where = assign_modules(module_weights(ids, durations), n)
    return {nid for nid in ids if where[module_of(nid)] == k - 1}


class ShardPlugin:
    def __init__(self, k: int, n: int) -> None:
        self.k, self.n = k, n

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        keep = shard_nodeids((it.nodeid for it in items), self.k, self.n, load_durations())
        selected = [it for it in items if it.nodeid in keep]
        deselected = [it for it in items if it.nodeid not in keep]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
        items[:] = selected

    def pytest_report_header(self, config: pytest.Config) -> str:
        return f"shard: {self.k}/{self.n} (module-atomic, time-balanced; tests/_ci_shard.py)"
