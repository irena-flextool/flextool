"""Connection ``delay`` is not implemented and is ignored, with a warning.

No connection term shifts a flow in time (the delayed input term exists
only in the indirect conversion of units).  The ``delay`` used to mark the
connection delayed anyway: it became ``fork_yes`` (another method), its
arcs moved from ``process_source_sink_eff`` to ``_noEff`` (efficiency
losses dropped) and a ``regular`` connection became one-way — on the
network chain with a 3 h delay on ``west_east`` the objective fell from
585.7 M to 507.5 M.  Now the delay is filtered out where it is read (the
input_derivation delay tables and process-method classification, which the
engine reads, the engine's delay distributions and ``process_delayed``),
so the connection is modelled exactly as without a delay, and
``validate_connection_delay`` warns once per connection.

Each case is a pair of lines from west to a node of its own with the same demand, one line with the ``delay``, one
without, all in one solve of ``tests.json`` (``init, west, coal, wind``), built from JSON.
"""
from __future__ import annotations

import polars as pl
import pytest

from tests._support.coded_warnings import capture_coded
from tests.engine._lp_rows import assert_same_part
from tests.engine._unit_db import b64, make_db, run, utf8

pytestmark = pytest.mark.solver

DELAY = b64(3.0)
DELAY_MAP = b64({"index_type": "float", "rank": 1, "data": [[2.0, 0.5], [3.0, 0.5]], "index_name": "constraint", "type": "map"},
                "map")
#: ``{case: (transfer_method, delay, demand of each node in MW)}``
CASES = {"regular": ("regular", DELAY, 60.0), "one_way": ("unidirectional", DELAY, 70.0),
         "lossless": ("no_losses_no_variable_cost", DELAY, 80.0), "mapped": ("regular", DELAY_MAP, 90.0)}


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    """``(step, warnings)`` of the solve with the lines ``<case>_plain`` and ``<case>_delayed``."""
    ents, vals = [], []
    for case, (method, delay, mw) in CASES.items():
        for name in (f"{case}_plain", f"{case}_delayed"):
            line, node = f"line_{name}", f"node_{name}"
            ents += [["node", node, None], ["connection", line, None], ["connection__node__node", [line, "west", node], None]]
            vals += [["node", node, k, b64(v)] for k, v in (("node_type", "balance"), ("inflow", -mw), ("penalty_up", 9000.0),
                                                            ("penalty_down", 9000.0))]
            vals += [["connection", line, k, b64(v)] for k, v in (("transfer_method", method), ("existing", 200.0),
                                                                  ("efficiency", 0.8))]
        vals.append(["connection", f"line_{case}_delayed", "delay", delay])
    url, scen = make_db(tmp_path_factory, alt="connection_delay", values=vals, base_chain=["init", "west", "coal", "wind"],
                        entities=ents)
    with capture_coded() as got:
        (step,) = run(tmp_path_factory, url, scen).values()
    return step, got


@pytest.mark.parametrize("case", list(CASES))
def test_connection_delay_is_ignored(lines, case) -> None:
    """The line with the delay is the part of the LP of the line without, in the same arc sets, and in no delay set.  Every
    hour it brings the demand of its own hour, with its losses."""
    step, _ = lines
    fd = step.flex_data
    line = f"line_{case}_delayed"
    assert_same_part(step, f"_{case}_plain", f"_{case}_delayed")

    def arcs(field: str, name: str) -> list[tuple]:
        frame = getattr(fd, field)
        rows = [] if frame is None else utf8(frame).filter(pl.col("p") == name).rows()
        return sorted(tuple(x.replace("_delayed", "_plain") for x in row) for row in rows)

    for field in ("process_source_sink_eff", "process_source_sink_noEff", "process_source_sink_2way_1var"):
        assert arcs(field, line) == arcs(field, f"line_{case}_plain"), field
    for field in ("process_delayed", "process_delayed__duration", "process_source_delayed", "process_source_sink_delayed"):
        assert not arcs(field, line), field
    weight = fd.p_process_delay_weight
    assert weight is None or utf8(weight.frame).filter(pl.col("p") == line).height == 0
    flows = utf8(step.solution.value("v_flow")).filter((pl.col("p") == line) & (pl.col("source") == "west"))
    assert flows.height == 48
    assert flows["value"].to_list() == pytest.approx([CASES[case][2] / 200.0] * 48, rel=1e-9)     # units of 200 MW, at the sink


def test_each_delay_is_named_once(lines) -> None:
    _, got = lines
    assert sorted(n for call in got.calls if call.code == "W-0220" for n in call.names) == sorted(f"line_{c}_delayed" for c in CASES)
