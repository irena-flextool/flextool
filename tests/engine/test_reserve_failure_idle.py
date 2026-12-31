"""``large_failure_method`` where nothing of a consumer is available: the draw of subunits that are online all the same (``engine/model/_failure.py``).

The consumer of ``test_reserve_full_subunit.py``, 3 subunits, takes 200 MW a subunit from the town at full load; a shortfall costs 1 CUR/MW, nothing holds reserve.  Hand values:

* **min_load 0.4** (5/3 per MW of output and 33.3 MW a subunit online): at ``availability`` 0 there is no output, so not the minimum output of a subunit online: none is online
  and nothing is drawn.  *full_subunit_always* asks for 0.  In the next hour one of three is available: 200.
* **a curve without a minimum output** (*piecewise_linear*, a straight line from half load with efficiency 0.4 to full load with 0.5: input = 1.5 · output + 50 MW a subunit online), in a
  town that pays for each MW that it cannot use: all three are online in both hours.  At ``availability`` 0 they draw 3 · 50 = 150 MW, less than a full subunit: 150.
* **no start-ups**, constant efficiency: at ``availability`` 0 nothing is drawn: 0.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests.engine._unit_db import b64, utf8
from tests.engine.test_reserve_equal_share import _mw, _near, _report, _run, _times
from tests.engine.test_reserve_failure_methods import ALWAYS, ONLINE, _penalty
from tests.engine.test_reserve_full_subunit import _consumer

pytestmark = pytest.mark.solver

CURVE = b64({"index_type": "str", "data": [["0.5", 0.4], ["1.0", 0.5]]}, "map")


def _idle(startup: str, *, method: str = ALWAYS, curve: bool = False) -> tuple[list, list]:
    entities, values = _penalty(_consumer())
    changed = {("sea", "inflow"): _times([0.0, -100.0]), ("town", "inflow"): b64(1000.0), ("plant", "startup_method"): b64(startup), ("plant", "large_failure_method"): b64(method)}
    values = [[*v[:3], b64(0.0) if v[2] == "max_share" else changed.get((v[1], v[2]), v[3]) if isinstance(v[1], str) else v[3]] for v in values]
    if curve:
        values = [v for v in values if v[2] not in ("efficiency", "efficiency_at_min_load", "min_load", "conversion_method")] + [
            ["unit", "plant", "conversion_method", b64("piecewise_linear")], ["unit", "plant", "piecewise_linear_efficiency", CURVE]]
    if startup == "no_startup":
        values = [v for v in values if v[2] != "startup_cost"]
    return entities, values + [["unit", "plant", "availability", _times([0.0, 1.0 / 3.0])], ["node", "town", "penalty_down", b64(10.0 if curve else 0.0)]]


def test_no_subunit_is_online_below_its_minimum_output(tmp_path_factory) -> None:
    cases = {startup[:3]: _idle(startup) for startup in ("integer", "linear")}
    (step,) = _run(tmp_path_factory, "lfi_min", cases, 2)[0].values()
    for case in cases:
        assert _report(step, case, "shortfall") == _near(0.0, 200.0), case


def test_nothing_is_drawn_without_units_online(tmp_path_factory) -> None:
    entities, values = _idle("no_startup")
    values = [v for v in values if v[2] not in ("efficiency_at_min_load", "min_load", "conversion_method")]
    (step,) = _run(tmp_path_factory, "lfi_none", {"n": (entities, values)}, 2)[0].values()
    assert _report(step, "n", "shortfall") == _near(0.0, 200.0)


def test_the_idle_draw_of_subunits_without_a_minimum_output(tmp_path_factory) -> None:
    cases = {"int": _idle("integer", curve=True), "lin": _idle("linear", curve=True), "online": _idle("integer", method=ONLINE, curve=True)}
    (step,) = _run(tmp_path_factory, "lfi_curve", cases, 2)[0].values()
    for case in cases:
        online = utf8(step.solution.value(f"v_online_{'linear' if case == 'lin' else 'integer'}")).filter(pl.col("p") == f"plant_{case}").sort("t")
        assert online["value"].to_list() == _near(3.0, 3.0), case
        assert _mw(step, f"plant_{case}") == _near(0.0, 100.0), case
        assert _report(step, case, "shortfall") == _near(150.0, 200.0), case
