"""What a run says about N-1 security beside its tables: the warning about unserved energy (W-0419), the outages that lack reserve only because a requirement pays for
its largest shortfall (W-0411), the run-log line of the outages of a group, and the overloads in ``summary_solve.csv``.

**Triangle** of ``_n_1_db``: equal lines ab, ac, cb of 100 MW, demand 140 at B and only gA at A.  Without an outage ab carries two thirds, 93 MW.  After any outage one
path of 100 MW is left, so N-1 security allows 100 MW.  1 MW more is 1 MW above the rating on each of the three lines: 15 000 CUR/MWh at the default penalty of 5000, more
than the 10 000 of unserved energy, so 40 MW stay unserved.  With a penalty of 1000 nothing does: 40 MW above the rating on each line.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import RunCache, b64, write_run_outputs
from tests.model._n_1_db import ROLLING, triangle

pytestmark = pytest.mark.solver

_RUNS = RunCache()
GA = {"gA": 20.0}


def _write(tmp_path_factory, alt: str, model: tuple[list, list]):
    """Solve *model* and write its result files; the folder of all of them."""
    steps, work, scenario = _RUNS.get(tmp_path_factory, alt=alt, base_chain=["init"], entities=model[0], values=model[1], results=True)
    out = tmp_path_factory.mktemp(f"{alt}_out")
    write_run_outputs(steps, work, scenario, out, write_methods=("parquet", "csv"))
    return out


# ─── the overloads in the summary ──────────────────────────────────────────


@pytest.mark.parametrize("extra", [[], ROLLING], ids=["one solve", "rolls"])
def test_the_summary_has_the_overloads_beside_the_other_slacks(tmp_path_factory, extra) -> None:
    """40 MW above the rating on each line in two hours, 80 MWh; not in a run without one."""
    def rows(alt: str, model) -> list[str]:
        [path] = _write(tmp_path_factory, alt, model).rglob("summary_solve.csv")
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("N1Overload")]

    free = [["group", "net", "penalty_n_1_overload", b64(1000.0)], *extra]
    assert rows("n1m_sum", triangle(140.0, units=GA, extra=free)) == [f"N1Overload, {line}, p2020, 80" for line in ("ab", "ac", "cb")]
    assert rows("n1m_sum_none", triangle(140.0, units=GA, extra=extra)) == []
