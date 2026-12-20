"""Relabelling invariance: the LP does not depend on how step and period labels sort as text.

Step and period names are free labels (``docs/reference/entities_and_time.md``: a step name is "abstract like
't0001' or ... a datetime format of choice"); the timeline keeps its steps in list order and a solve keeps its
periods in ``period_timeset`` order.  So renaming every label, while keeping the order of the timeline and of each
solve, must give the same LP with the names renamed.

Each case runs one fixture twice, from ``tests/fixtures/tests.json``:

* *padded*: step names as in the fixture (``t0001`` ...) and the periods ``p2020, p2025, p2030, p2035`` relabelled
  ``p02, p10, p15, p20`` (text order = solve order);
* *unpadded*: steps ``t1`` ... (``t10`` sorts before ``t9``) and periods ``p2, p10, p15, p20`` (``p10`` sorts before
  ``p2``).

The unpadded run's names are renamed back (``t9`` -> ``t0009``, ``p2`` -> ``p02``) and every built LP is compared
with the padded run's, build by build, up to row and column order (``lp_snapshot.canonical_diff``, exact).  The
expected difference is none: a relabelling cannot change the model.  Before the fix the unpadded single and rolling
runs stopped with a false "steps not consecutive" error (``dt`` sorted by name), and the nested run with "the
replacement generations ... do not cover the periods" (the years of ``years_represented`` counted in name order).

Fixtures (a single solve, a rolling solve and a nested solve, since rolls and nested sub-solves take other
producers of the time structure):

* single: ``y2020_2029_2x5y`` (two periods of 48 hourly steps, coal and wind investments) plus a battery bound
  ``bind_forward_only`` (the storage start step and the forward-only predecessor of the first step are taken by
  step and period order);
* rolling: the same two periods as a rolling dispatch (horizon 12 h, jump 8 h: a roll starts at ``t9``, whose
  successor ``t10`` sorts before it);
* nested: ``multi_fullYear_battery_nested_24h_invest_one_solve`` with a shorter dispatch roll (horizon 36 h, jump
  24 h, ``storage_nested_method`` fix_price): an invest solve on 24 h steps, a storage solve on 6 h steps
  (``t1, t7, t13, ...``) and the rolling dispatch, over four periods.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import pytest

from tests.engine import _solve_copy_models as scm
from tests.engine._unit_db import add_override_alternative, b64

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "tests.json"
PADDED_PERIODS = {"p2020": "p02", "p2025": "p10", "p2030": "p15", "p2035": "p20"}
UNPADDED_PERIODS = {"p2020": "p2", "p2025": "p10", "p2030": "p15", "p2035": "p20"}
_STEP = re.compile(r"^t0*(\d+)$")


def _packed(value) -> list:
    if isinstance(value, str):
        return b64(value, "str")
    return b64(float(value), "float")


CASES = {
    "single": dict(
        base=["init", "west", "wind", "coal", "coal_invest", "wind_invest", "battery", "2x5y"],
        values=[["storage", "battery", "storage_binding_method", "bind_forward_only"],
                ["storage", "battery", "storage_start_end_method", "fix_nothing"]]),
    "rolling": dict(
        base=["init", "west", "wind", "coal", "battery", "2x5y"],
        values=[["solve", "y2020_2029_2x5y", "solve_mode", "rolling_window"],
                ["solve", "y2020_2029_2x5y", "rolling_solve_horizon", 12.0],
                ["solve", "y2020_2029_2x5y", "rolling_solve_jump", 8.0]]),
    "nested": dict(
        base=["init", "west", "coal", "coal_invest", "wind", "wind_invest", "battery", "battery_invest",
              "invest_solveSequence_5weeks", "invest_allYears_5weeks", "fullYear", "dispatch_fullYear_roll",
              "storage_fullYear_6h", "invest_24h", "bind_battery_forward", "unlimited_investment"],
        values=[["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 36.0],
                ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 24.0],
                ["storage", "battery", "storage_nested_method", "fix_price"]]),
}


def _relabel(obj, periods: dict[str, str], unpad: bool):
    if isinstance(obj, str):
        if obj in periods:
            return periods[obj]
        m = _STEP.match(obj) if unpad else None
        return f"t{int(m.group(1))}" if m else obj
    if isinstance(obj, list):
        return [_relabel(x, periods, unpad) for x in obj]
    if isinstance(obj, dict):
        return {_relabel(k, periods, unpad): _relabel(v, periods, unpad) for k, v in obj.items()}
    return obj


def _fixture(case: str, unpadded: bool) -> dict:
    """``tests.json`` + the case's override alternative, every label in a parameter value relabelled."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    spec = CASES[case]
    add_override_alternative(data, "relabel", [[c, e, p, _packed(v)] for c, e, p, v in spec["values"]],
                             spec["base"])
    periods = UNPADDED_PERIODS if unpadded else PADDED_PERIODS
    rows = []
    for cls, ent, par, (payload, kind), alt in data["parameter_values"]:
        value = _relabel(json.loads(base64.b64decode(payload)), periods, unpadded)
        rows.append([cls, ent, par, [base64.b64encode(json.dumps(value).encode()).decode(), kind], alt])
    data["parameter_values"] = rows
    return data


def _run(case: str, unpadded: bool, folder: Path) -> list:
    from tests.engine._solve_copy_models import build_db

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "f.json"
    path.write_text(json.dumps(_fixture(case, unpadded)), encoding="utf-8")
    built, _steps = scm.run_capturing(build_db(path, folder), "relabel_test", folder)
    return built


def _renames(built: list) -> dict[str, str]:
    """Every unpadded step name of the captured LPs -> its padded name, and the unpadded periods -> padded."""
    back = {UNPADDED_PERIODS[k]: v for k, v in PADDED_PERIODS.items()}
    lps = scm.lp_snapshot()
    names = set()
    for _solve, path, _off in built:
        m = lps.parse_mps(path)
        for n in (*m.rows, *m.cols):
            head, _, rest = n.partition("[")
            names.update(rest.rstrip("]").split(","))
    steps = {t: f"t{int(t[1:]):04d}" for t in names if re.fullmatch(r"t\d+", t)}
    return {**steps, **{p: back[p] for p in names if p in back}}


@pytest.mark.parametrize("case", list(CASES))
def test_lp_invariant_under_label_order(tmp_path, case):
    padded = _run(case, False, tmp_path / "padded")
    unpadded = _run(case, True, tmp_path / "unpadded")
    lps = scm.lp_snapshot()
    renames = _renames(unpadded)
    # The unpadded run really carries the unpadded names (else the comparison is vacuous).
    assert "p2" in renames and "t10" in renames, sorted(renames)[:10]
    assert padded and len(padded) == len(unpadded)
    diffs = {}
    for (solve, pa, off_a), (_solve_b, pb, off_b) in zip(padded, unpadded):
        a = lps.parse_mps(pa)
        b = lps.renamed_model(lps.parse_mps(pb), renames, set())
        msgs = lps.canonical_diff(a, b, 0.0, off_a, off_b)
        if msgs:
            diffs[solve] = msgs
    assert not diffs, diffs
