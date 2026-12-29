"""``large_failure_method`` of units with a *piecewise_linear* curve and with a ``delay`` (``engine/model/_failure.py``).

``plant``, 3 subunits of 100 MW, serves its load alone, nothing holds reserve and a shortfall costs 1 CUR/MW, so the shortfall is F.  x = 0, 90, 240 to the town, or the draw from it.  Hand values:

* **a curve of two lines**: efficiency 0.4, 0.5, 0.45 at load 0.4, 0.7, 1, so 1, 1.4, 2.222 MW of input: 1 + 4/3 · (load − 0.4) up to 0.7 and 1.4 + 2.741 · (load − 0.7) above.  *Upward* the output fails: as
  without a curve, 100 for a full subunit.  *Downward* the input: a full subunit draws 222.2 MW.  ``min_load`` 0.4, outputs 0, 90, 240: with integer start-ups one subunit online at 90 (its cost is
  the draw): 1.4 + 2.741 · 0.2 = 194.8 MW; two at 60 and 30 % is not allowed (0.4 each, 80 of 90 MW, is: 2 · (1 + 4/3 · 0.05) = 213.3, more).  Three at 0.8 for 240:
  3 · (1.4 + 0.2741) = 502.2.
* **a delay** of an hour, outputs 0, 90, 240, 0 at efficiency 0.5: the draw is 180, 480, 0, 0, and X = 200.  Half of the input an hour later and half two hours later: outputs 0, 90, 90, 0 from a draw of 360
  in the first hour, and X = 400, because the input that covers the output of an hour alone is twice that of its full load.  *full_subunit_when_online* counts the hours with a subunit online.  Those are the hours
  with a draw too when the plant can hold downward reserve at its input.  When it cannot (``reliability`` 0), 180 MW would be drawn with none online: a full subunit always.
"""
from __future__ import annotations

import pytest

from tests.engine._unit_db import b64
from tests.engine.test_reserve_equal_share import PROVIDER, SOLVE, _near, _report, _run, _times
from tests.engine.test_reserve_failure_methods import ALWAYS, EXACT, METHODS, ONLINE, SHARE, WHOLE, _penalty, _plant
from tests.engine.test_reserve_full_subunit import _consumer

pytestmark = pytest.mark.solver

CURVE = b64({"index_type": "str", "data": [["0.4", 0.4], ["0.7", 0.5], ["1.0", 0.45]]}, "map")
OUTPUTS = [0.0, 90.0, 240.0]


def _curved(rows: tuple[list, list]) -> tuple[list, list]:
    gone = ("efficiency", "efficiency_at_min_load", "conversion_method", "min_load")
    return rows[0], [v for v in rows[1] if v[2] not in gone or v[1] != "plant"] + [
        ["unit", "plant", "conversion_method", b64("piecewise_linear")], ["unit", "plant", "piecewise_linear_efficiency", CURVE], ["unit", "plant", "min_load", b64(0.4)]]


def _burner(method: str) -> tuple[list, list]:
    entities, values = _curved(_plant(OUTPUTS, method, "integer"))
    return entities + [["node", "fuel", None], ["unit__inputNode", ["plant", "fuel"], None]], values + [
        ["node", "fuel", "node_type", b64("balance")], ["node", "fuel", "inflow", b64(2000.0)], ["node", "fuel", "penalty_down", b64(0.0)]]


def _drawing(method: str) -> tuple[list, list]:
    """The consumer: its power costs 50 CUR/MWh, so it draws as little as it can."""
    entities, values = _penalty(_consumer())
    changed = {("sea", "inflow"): _times([-v for v in OUTPUTS]), ("town", "inflow"): b64(0.0), ("g2", "existing"): b64(2000.0), ("plant", "large_failure_method"): b64(method)}
    return entities, [[*v[:3], b64(0.0) if v[2] == "max_share" else changed.get((v[1], v[2]), v[3]) if isinstance(v[1], str) else v[3]] for v in values]


LOW, HIGH = 194.8148148, 502.2222222
FULL = 222.2222222


@pytest.mark.parametrize("method", METHODS)
def test_a_curve_of_two_lines(tmp_path_factory, method) -> None:
    cases = {f"{kind}{METHODS.index(m)}": rows for m in METHODS for kind, rows in (("up", _burner(m)), ("down", _curved(_drawing(m))))}
    (step,) = _run(tmp_path_factory, "lfc_curve", cases, 3, [["solve", SOLVE, "solver_mip_gap", b64(0.0)]])[0].values()
    up = {WHOLE: (0.0, 90.0, 240.0), SHARE: (0.0, 30.0, 80.0), ALWAYS: (100.0,) * 3, ONLINE: (0.0, 100.0, 100.0), EXACT: (0.0, 90.0, 100.0)}[method]
    down = {WHOLE: (0.0, LOW, HIGH), SHARE: (0.0, LOW / 3.0, HIGH / 3.0), ALWAYS: (FULL,) * 3, ONLINE: (0.0, FULL, FULL), EXACT: (0.0, LOW, FULL)}[method]
    assert _report(step, f"up{METHODS.index(method)}", "shortfall") == _near(*up)
    assert _report(step, f"down{METHODS.index(method)}", "shortfall") == _near(*down)


HOUR = b64(1.0)
TWO_HOURS = b64({"index_type": "str", "data": [["1.0", 0.5], ["2.0", 0.5]]}, "map")
#: ``{name: (delay, draw, X)}``
DELAYS = {"hour": (HOUR, (180.0, 480.0, 0.0, 0.0), 200.0), "halves": (TWO_HOURS, (360.0, 0.0, 0.0, 0.0), 400.0)}


def _delayed(method: str, name: str, *, reliability: float = 1.0) -> tuple[list, list]:
    entities, values = _drawing(method)
    output = [0.0, -90.0, -240.0, 0.0] if name == "hour" else [0.0, -90.0, -90.0, 0.0]
    changed = {("sea", "inflow"): _times(output), ("plant", "startup_cost"): b64(0.0)}
    values = [[*v[:3], changed.get((v[1], v[2]), v[3]) if isinstance(v[1], str) else v[3]] for v in values
              if v[2] not in ("efficiency_at_min_load", "conversion_method", "min_load")]
    return entities, [*values, ["unit", "plant", "delay", DELAYS[name][0]], [PROVIDER, ["rs", "down", "plant", "town"], "reliability", b64(reliability)]]


@pytest.mark.parametrize("name", DELAYS)
def test_a_delay(tmp_path_factory, name) -> None:
    cases = {f"m{METHODS.index(m)}": _delayed(m, name) for m in METHODS} | {"before": _delayed(ONLINE, name, reliability=0.0)}
    (step,) = _run(tmp_path_factory, f"lfc_{name}", cases, 4, [["solve", SOLVE, "solver_mip_gap", b64(0.0)]])[0].values()
    _delay, draw, full = DELAYS[name]
    found = {case: _report(step, case, "shortfall") for case in cases}
    assert found["m0"] == _near(*draw)
    assert found["m1"] == _near(*(v / 3.0 for v in draw))
    assert found["m2"] == _near(*[full] * 4)
    # Where the unit is a holder of downward reserve, its draw needs a subunit online: in every hour with a draw or an output.
    assert found["m3"] == _near(full, full, full, 0.0)
    assert found["m4"] == _near(*(min(v, full) for v in draw))
    assert found["before"] == _near(*[full] * 4)
