"""Every grid restamp of the clean chains converges (release_only): ``test_every_restamp_of_the_grid_converges``, in a
module of its own so that it runs next to the other rerun tests (``test_rerun_convergence.py``, the kill grid)
instead of after them on the same worker.  The clean chains are the fixtures of
``tests/update_flextool/conftest.py``."""
from __future__ import annotations

import pytest

from tests.update_flextool._rerun import LEGACY_LAST_CONTENT, copy_db, diff, migrate, restamp_file, snapshot, version_of


#: The restamp grid (review m12): stamps s × contents k, s < k.  The contents end at :data:`LEGACY_LAST_CONTENT`:
#: a stamp more than one step behind its content comes only from a migration by FlexTool 4.6.0 or older.
GRID_STAMPS = (11, 18, 24, 31, 37, 43, 50, 55, 60, 64, 70, 75)
GRID_CONTENTS = (38, 45, 56, 62, 65, 75, LEGACY_LAST_CONTENT)


@pytest.mark.release_only  # no CI job runs it; run at each minor release (pyproject markers)
@pytest.mark.timeout(3600)
def test_every_restamp_of_the_grid_converges(v2_chain, v25_chain, v75_chain, online_chain, tmp_path) -> None:
    """Content k of the v2, v25, v75 and online chains under every grid stamp s < k (a hand edit, a lost or a legacy
    stamp), migrated to k, equals the clean content k."""
    failures = []
    cases = 0
    for name, chain in (("v2", v2_chain), ("v25", v25_chain), ("v75", v75_chain), ("online", online_chain)):
        for k in GRID_CONTENTS:
            if k not in chain:
                continue
            for s in GRID_STAMPS:
                if s >= k:
                    continue
                cases += 1
                path = copy_db(chain[k], tmp_path / f"{name}_{s}_{k}.sqlite")
                restamp_file(path, s)
                try:
                    migrate(path, up_to=k)
                except Exception as exc:  # noqa: BLE001 - collect, report all
                    failures.append((name, s, k, repr(exc)[:200]))
                    continue
                found = diff(snapshot(chain[k]), snapshot(path))
                if version_of(path) != k or found:
                    failures.append((name, s, k, version_of(path), found[:3]))
                path.unlink()
    assert cases > 100
    assert failures == []
