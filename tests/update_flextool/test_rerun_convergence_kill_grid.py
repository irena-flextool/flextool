"""Every kill inside every migration step converges on a rerun (release_only): the grid of
``test_every_kill_inside_a_step_converges``, in a module of its own so that it runs next to the other rerun tests
(``test_rerun_convergence.py``, the restamp grid) instead of after them on the same worker.  The clean chains are
the fixtures of ``tests/update_flextool/conftest.py``."""
from __future__ import annotations

import pytest

from flextool.update_flextool import FLEXTOOL_DB_VERSION

from tests.update_flextool._rerun import commit_messages, kill_and_rerun


@pytest.mark.release_only  # no CI job runs it; run at each minor release (pyproject markers)
@pytest.mark.timeout(3600)
def test_every_kill_inside_a_step_converges(v2_chain, v25_chain, v75_chain, online_chain, tmp_path) -> None:
    """For every step k (12..current on the v2 chain, 76..current on the v75 and online chains, 56 (V5: the one
    that makes ``Base``) and current on the v25 chain) and every commit j of it: the run of step k on clean k-1
    killed right after commit j, migrated to k again, equals clean k."""
    last = FLEXTOOL_DB_VERSION + 1
    failures = []
    for name, chain, steps in (("v2", v2_chain, range(12, last)), ("v75", v75_chain, range(76, last)),
                               ("online", online_chain, range(76, last)), ("v25", v25_chain, (56, last - 1))):
        for k in steps:
            clean = {**chain, **chain.get("step only", {})} if k in chain.get("step only", {}) else chain
            for j in range(1, len(commit_messages(chain[k - 1], k))):
                result = kill_and_rerun(clean, k, j, tmp_path)
                if result:
                    failures.append((name, k, j, result[:3]))
    assert failures == []
