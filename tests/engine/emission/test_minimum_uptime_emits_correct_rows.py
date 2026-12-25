"""``minimum_uptime``: one row per step of a unit with a minimum up-time, with the sense ``>=``.

``coal_wind_min_uptime``, by hand from ``tests/fixtures/tests.json``: ``coal_plant`` is the only unit with a
``min_uptime`` (5 h, ``minimum_time_method`` both) and has ``startup_method`` linear.  Its alternative
``coal_min_updowntime`` lengthens the timeset ``2day`` to 168 h from ``t0001``; the timeline ``y2020`` ends at
``t0072`` with 1-hour steps, so the one period of the solve has 72 steps: 1 unit x 72 steps = 72 rows.
"""

from __future__ import annotations

import pytest

from tests.engine.emission._helpers import (
    assert_cstr_absent,
    assert_cstr_row_count,
    build,
)


@pytest.mark.smoke
@pytest.mark.emission
def test_minimum_uptime_emits_correct_rows(scenario_run)-> None:
    """72 rows of the linear family and none of the integer one (``coal_plant`` is the only unit with start-ups).

    The sense: the units online must be at least the start-ups of the last 5 h (v_online >= sum of v_startup);
    with ``<=`` a unit could shut down right after its start."""
    pb, _data = build(scenario_run("coal_wind_min_uptime"))

    assert_cstr_row_count(pb, "minimum_uptime_linear", 72)
    assert_cstr_absent(pb, "minimum_uptime_integer")

    recs = pb.cstrs_named("minimum_uptime")
    assert [r.name for r in recs] == ["minimum_uptime_linear"]
    assert recs[0].proto.sense == ">="
