"""The reserve price reaches the results database as ``group__reserve__upDown`` ``price_t`` (#28).

tests.json ``init, west, coal, wind, reserve`` plus an override: the ``primary/up/electricity`` group asks for
10 000 MW of timeseries reserve with ``penalty_reserve`` 1000.  Its only provider, ``wind_plant`` (``max_share``
0.2, ``reliability`` 0.5), counts at most a tenth of its capacity, far below 10 000 MW, so the group is short at
every step.  One more MW of requirement is then one more MW of shortfall for one hour, so the price is
``penalty_reserve`` = 1000 CUR/MWh at each of the 48 steps of p2020.
"""
from __future__ import annotations

import pytest
from spinedb_api import from_database

from flextool.update_flextool.db_handle import open_database_mapping
from tests.engine._unit_db import b64, make_db, write_run_outputs

pytestmark = pytest.mark.solver

GROUP = ["primary", "up", "electricity"]
PENALTY = 1000.0


def _leaves(value, keys=()):
    """``{(solve, period, time): price}`` of a nested Map."""
    indexes = getattr(value, "indexes", None)
    if indexes is None:
        return {keys: value}
    out = {}
    for idx in indexes:
        out.update(_leaves(value.get_value(idx), keys + (str(idx),)))
    return out


def test_reserve_price_in_results_db(tmp_path_factory) -> None:
    from flextool.engine import run_chain_from_db

    vals = [["reserve__upDown__group", GROUP, "reservation", b64(10000.0, "float")],
            ["reserve__upDown__group", GROUP, "penalty_reserve", b64(PENALTY, "float")]]
    url, scen = make_db(tmp_path_factory, alt="rpdb", values=vals,
                        base_chain=["init", "west", "coal", "wind", "reserve"])
    wf = tmp_path_factory.mktemp("rpdb_w")
    steps = run_chain_from_db(url, scen, work_folder=wf, keep_solutions=True)
    assert steps and all(s.solution is not None for s in steps.values())

    out = tmp_path_factory.mktemp("rpdb_out")
    results_url = "sqlite:///" + str(out / "results.sqlite")
    write_run_outputs(steps, wf, scen, out, write_methods=("parquet", "spinedb"), results_db_url=results_url)

    with open_database_mapping(results_url) as db:
        rows = [pv for pv in db.get_parameter_value_items(entity_class_name="group__reserve__upDown",
                                                          alternative_name=scen)
                if pv["parameter_definition_name"] == "price_t"]
        assert [pv["entity_byname"] for pv in rows] == [tuple(GROUP)]
        leaves = _leaves(from_database(rows[0]["value"], rows[0]["type"]))
    assert len(leaves) == 48
    assert {period for _solve, period, _t in leaves} == {"p2020"}
    for key, price in leaves.items():
        assert price == pytest.approx(PENALTY, rel=1e-7), key
