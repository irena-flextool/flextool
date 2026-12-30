"""Small DC power-flow models for the tests of N-1 security, in the fixture ``tests.json`` with two time steps of one hour.

Equal reactances of 0.1 p.u. at base 100 give a susceptance of 1000.  gA at A costs 20 CUR/MWh, gB at B 50.  The hand values are in the
tests."""
from __future__ import annotations

import pytest

from tests.engine._unit_db import b64, build, cstr_over

SOLVE = "y2020_2day_dispatch"
STEPS = ("t0001", "t0002")
#: Two rolls of one step each.
ROLLING = [["solve", SOLVE, "solve_mode", b64("rolling_window")], ["solve", SOLVE, "rolling_solve_jump", b64(1.0)],
           ["solve", SOLVE, "rolling_solve_horizon", b64(1.0)], ["solve", SOLVE, "rolling_duration", b64(-1.0)]]


N_1_METHODS = ("all_constraints", "violated_constraints")


#: For a test whose kind of outage has another test with both methods.
ONE_METHOD = pytest.mark.parametrize("rounds", [pytest.param("all_constraints", marks=pytest.mark.release_only), "violated_constraints"])


def with_methods(arguments: str, cases: dict, *, both: int = 1, most: "int | None" = None):
    """Decorator: the *cases* ``{id: values of the *arguments*}`` with each ``n_1_solve_method`` (argument ``rounds``).  On a pull request the first *both* have the
    two, the others up to *most* one of them in turn; what is left is ``release_only``: both methods have one cost, which one case of each kind shows."""
    found = []
    for i, (name, values) in enumerate(cases.items()):
        for k, method in enumerate(N_1_METHODS):
            marks = () if i < both or (i - both) % 2 != k and (most is None or i < most) else pytest.mark.release_only
            found.append(pytest.param(*(values if isinstance(values, tuple) else (values,)), method, marks=marks, id=f"{name}-{method}"))
    return pytest.mark.parametrize(f"{arguments}, rounds", found)


def by_index(index: str, values: dict) -> list:
    return b64({"index_type": "str", "index_name": index, "data": [[k, v] for k, v in values.items()]}, "map")


def names(values: list[str]) -> list:
    return b64({"value_type": "str", "data": values}, "array")


def dc_model(lines: dict[str, tuple[str, str, dict]], demand: float, *, method: str = "dc_power_flow_n_1",
           units: dict[str, float] | None = None, extra=(), entities=()) -> tuple[list, list]:
    """*lines*: ``{name: (first node, second node, {parameter: value})}``; *units*: ``{gA or gB: CUR/MWh}``."""
    nodes = sorted({n for a, b, _v in lines.values() for n in (a, b)})
    ents: list = [["group", "net", None]]
    vals: list = [["group", "net", "transfer_method", b64(method)], ["node", "B", "inflow", b64(-demand)],
                  ["timeset", "2day", "timeset_duration", b64({"index_type": "str", "data": [["t0001", 2.0]]}, "map")]]
    for n in nodes:
        ents += [["node", n, None], ["group__node", ["net", n], None]]
        vals += [["node", n, "node_type", b64("balance")], ["node", n, "penalty_up", b64(10000.0)],
                 ["node", n, "penalty_down", b64(10000.0)]]
    for line, (a, b, values) in lines.items():
        ents += [["connection", line, None], ["connection__node__node", [line, a, b], None]]
        vals += [["connection", line, name, value if isinstance(value, list) else b64(value)]
                 for name, value in values.items()]
    for unit, cost in (units or {"gA": 20.0, "gB": 50.0}).items():
        node = unit[1]
        ents += [["unit", unit, None], ["unit__outputNode", [unit, node], None]]
        vals += [["unit", unit, "existing", b64(400.0)], ["unit", unit, "conversion_method", b64("none")],
                 ["unit__outputNode", [unit, node], "other_operational_cost", b64(cost)]]
    return ents + list(entities), vals + list(extra)


def triangle(demand: float = 180.0, *, ratio=None, **kwargs) -> tuple[list, list]:
    values = {"existing": 100.0, "reactance": 0.1} | ({} if ratio is None else {"post_outage_rating_ratio": ratio})
    return dc_model({"ab": ("A", "B", values), "ac": ("A", "C", values), "cb": ("C", "B", values)}, demand, **kwargs)


#: The outage of one circuit of a line of several; without it all of them fail.
ONE_CIRCUIT = {"large_failure_method": "equal_circuit_share"}


def double_line(*, fails: "dict | None" = None, **kwargs) -> tuple[list, list]:
    """*fails*: :data:`ONE_CIRCUIT`, or None for the default *whole_flow*."""
    d = {"existing": 2.0, "virtual_unitsize": 100.0, "reactance": 0.1, **(fails or {})}
    return dc_model({"D": ("A", "B", d), "E": ("A", "B", {"existing": 100.0, "reactance": 0.2})}, 300.0, **kwargs)


def group_of(name: str, *connections: str, **values) -> tuple[list, list]:
    return ([["group", name, None]] + [["group__connection", [name, c], None] for c in connections],
            [["group", name, k, b64(v)] for k, v in values.items()])


def rating_rows(d) -> int:
    """The rows of the outages of lines and links in the LP of the data *d*, one per coarse step where they are averaged over it."""
    problem = build(d)
    found = [cstr_over(problem, f"n_1_rating_{side}{coarse}") for side in ("forward", "back") for coarse in ("", "_coarse")]
    return sum(rows.height for rows in found if rows is not None)
