"""A reserve link without ``max_share`` holds none of that reserve (the reserves reference page), also when no link
of the model has a ``max_share``; W-0110 names each such link.

Base (``tests/model/test_round_trip_storage.py``'s ``_base`` on ``tests/fixtures/tests.json`` alternative ``init``):
balance node ``elec`` with demand 50 MW in one 1-h step, unit ``cheap`` (1000 MW, 10 CUR/MWh); upward reserve ``rs``
of group ``g`` {elec}, ``timeseries_only``, reservation 30 MW, penalty 5000 CUR/MW.

A: the link ``rs, up, cheap, elec`` has no max_share and no other link exists: cheap holds 0, the shortfall is 30.
   (Before, the reserve rows were left out when no link had a max_share: cheap held its free 950 MW.)
B: A plus unit ``peak`` (200 MW, 100 CUR/MWh, idle) with ``max_share`` 0.01: peak holds 0.01 × 200 = 2, cheap 0,
   shortfall 30 − 2 = 28.
"""
from __future__ import annotations

import pytest

from tests._support.coded_warnings import capture_coded
from tests.engine._unit_db import RunCache
from tests.model.test_round_trip_storage import _base
from tests.model.test_storage_reserves import _group, _join, _provider, _reserve, _shortfall

pytestmark = pytest.mark.solver

UNIT = "reserve__upDown__unit__node"
CASES = {
    "A": (dict(peak=False), (_provider(UNIT, "cheap"),)),
    "B": (dict(peak=True), (_provider(UNIT, "cheap"), _provider(UNIT, "peak", max_share=0.01))),
}


def _run(tmp_path_factory, case: str):
    """``(the step, the names W-0110 gave)`` of *case*, solved without the cache (the warning is emitted once)."""
    flags, links = CASES[case]
    base = _base(steps=1, inflow=[-50.0], cheap_avail=[1.0], **flags)
    extra = _join(_group(reservation=30.0), *links)
    with capture_coded() as got:
        steps, _wf, _scen = RunCache().get(tmp_path_factory, alt=f"no_share_{case}", values=base[1] + extra[1],
                                           base_chain=["init"], entities=base[0] + extra[0])
    return list(steps.values())[-1], got.names("W-0110")


def test_a_link_without_max_share_holds_no_reserve(tmp_path_factory) -> None:
    step, warned = _run(tmp_path_factory, "A")
    assert _reserve(step, "cheap") == pytest.approx(0.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(30.0, abs=1e-6)
    assert warned == ["rs, up, cheap, elec"]


def test_beside_a_link_with_max_share(tmp_path_factory) -> None:
    step, warned = _run(tmp_path_factory, "B")
    assert _reserve(step, "cheap") == pytest.approx(0.0, abs=1e-6)
    assert _reserve(step, "peak") == pytest.approx(2.0, abs=1e-6)
    assert _shortfall(step) == pytest.approx(28.0, abs=1e-6)
    assert warned == ["rs, up, cheap, elec"]
