"""The peak demand of a capacity-margin group (``relative_of_peak_demand``) from a time map and constants."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.emit._capacity_margin_peak import derive_capacity_margin_peak


def test_a_step_without_a_value_takes_the_constant_inflow() -> None:
    """n1 has -5 at t1 only and the constant -3, n2 the constant -4; steps of 1 h.  The group's demand is 5 + 4 = 9 MW
    at t1 and 3 + 4 = 7 MW at t2: the peak is 9.  n3 is in no group."""
    p = FlexDataProvider()
    for key, columns, rows in (
            ("input/groupCapacityMargin", ["group"], [("g",)]),
            ("input/node", ["node"], [("n1",), ("n2",), ("n3",)]),
            ("input/group__node", ["group", "node"], [("g", "n1"), ("g", "n2")]),
            ("input/p_node", ["node", "param", "value"], [("n1", "inflow", -3.0), ("n2", "inflow", -4.0),
                                                          ("n3", "inflow", -50.0), ("n1", "existing", 99.0)]),
            ("input/pt_node_inflow", ["node", "time", "value"], [("n1", "t1", -5.0)]),
            ("input/timeline", ["timeline", "time", "duration"], [("tl", "t1", 1.0), ("tl", "t2", 1.0)]),
            ("solve_data/invest_periods_of_current_solve", ["period"], [("p1",)]),
            ("solve_data/period__branch", ["period", "branch"], [("p1", "p1")]),
            ("solve_data/period__timeline_set", ["period", "timeline"], [("p1", "tl")]),
            ("solve_data/node__inflow_method", ["node", "method"], [(n, "use_original") for n in ("n1", "n2", "n3")]),
            ("solve_data/nodeBalance", ["node"], [("n1",), ("n2",), ("n3",)])):
        p.put(key, pl.DataFrame(rows, schema=columns, orient="row"))
    assert derive_capacity_margin_peak(Path("input"), Path("solve_data"), provider=p).rows() == [("g", "p1", 9.0)]
