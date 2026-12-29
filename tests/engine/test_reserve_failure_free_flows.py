"""``large_failure_method`` of plants with a flow that their size does not limit: ``conversion_flow_coeff`` 0 (``engine/model/_failure.py``).

Hand values, per hour, as in ``test_reserve_failure_methods.py``: 3 subunits of 100 MW serve a town alone, nothing else holds reserve and a shortfall costs 1 CUR/MW, so
the shortfall is F − own, own = the reserve that the plant holds.

* **a second output**, heat, with ``conversion_flow_coeff`` 0 and no ``large_failure_ratio``, a demand of 30 MW: no part of what fails.  x = 0, 90, 240 to the town.
  ``max_share`` 0: F as without it: x / 3 | 100 | 100 while a subunit is online | min(x, 100).
  ``max_share`` 0.2: the plant holds 60 MW at heat, of which one subunit has 20: X = 120.  (x + 60) / 3 = 20, 50, 100 | 120 | 0, 120, 120 | min(x + 60, 120) = 60, 120, 120.  Less the 60 held,
  at least 0.  With one of three away, x = 200: the three subunits hold 60 all the same, (200 + 60) / 2 = 130, X = 120: 70 | 60 | 60 | 60.
* **a second input** of a consumer (efficiency 0.5: 200 MW of power for a full subunit), auxiliary power of 30 MW with ``conversion_flow_coeff`` 0, downward reserve.  Output 0, 40, 240:
  x = 0, 80, 480 from the town.  ``max_share`` 0: x / 3 | 200 | 0, 200, 200 | min(x, 200).  0.2: 60 held, 20 of one subunit, X = 220: (x + 60) / 3 = 20, 46.7, 180 | 220 | 0, 220, 220 |
  60, 140, 220.  Less 60.
* **a ratio on the flow** as well: with *equal_subunit_share* the 30 MW count as they flow: (x + 30) / 3.  The methods of a full subunit are an input error: there is no full subunit of such a flow.
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.model._reserve import reserve_shortfall_scale
from tests.engine._unit_db import b64, utf8
from tests.engine.test_reserve_equal_share import AVAILABLE, PROVIDER, SOLVE, _near, _report, _run, _town
from tests.engine.test_reserve_failure_methods import ALWAYS, EXACT, METHODS, ONLINE, SHARE, WHOLE, _penalty

pytestmark = pytest.mark.solver

EXACT_SOLVE = [["solve", SOLVE, "solver_mip_gap", b64(0.0)]]
#: ``{side: (the node of the flow with coefficient 0, the class of the flow, the direction of the reserve, the output of the plant)}``
SIDES = {"output": ("heat", "unit__outputNode", "up", [0.0, 90.0, 240.0]), "input": ("aux", "unit__inputNode", "down", [0.0, 40.0, 240.0])}


def _node(name: str, inflow: float, *, free: bool = False) -> tuple[list, list]:
    return [["node", name, None]], [["node", name, "node_type", b64("balance")], ["node", name, "inflow", b64(inflow)],
                                    *([["node", name, "penalty_down", b64(0.0)]] if free else [])]


def _with_free_flow(side: str, method: str, *, share: float = 0.0, ratio: float | None = None, load: list[float] | None = None, **plant) -> tuple[list, list]:
    """The plant with a second output (heat) or input (aux) with ``conversion_flow_coeff`` 0 at a node of the group."""
    node, cls, ud, output = SIDES[side]
    output = output if load is None else load
    plant = {"startup_method": "integer", "startup_cost": 0.0, "large_failure_method": method, "efficiency": 0.5, **plant}
    if side == "output":
        entities, values = _town(output, plant=plant, g2_share=0.0)
        parts = [_node("heat", -30.0), _node("fuel", 2000.0, free=True)]
        entities += [["unit__inputNode", ["plant", "fuel"], None]]
    else:
        # The town has power to give away, which only the plant takes.
        entities, values = _town([-2.0 * v for v in output], plant=plant, g2_share=0.0, ud="down")
        entities = [["unit__inputNode", *e[1:]] if e[:2] == ["unit__outputNode", ["plant", "town"]] else e for e in entities]
        values = [v for v in values if v[:2] != ["unit__outputNode", ["plant", "town"]]] + [["node", "town", "penalty_down", b64(100000.0)]]
        parts = [_node("aux", 30.0), _node("sea", 0.0, free=True)]
        entities += [["unit__outputNode", ["plant", "sea"], None]]
    entities += [["group__node", ["g", node], None], [cls, ["plant", node], None], [PROVIDER, ["rs", ud, "plant", node], None]]
    values += [[cls, ["plant", node], "conversion_flow_coeff", b64(0.0)], [PROVIDER, ["rs", ud, "plant", node], "max_share", b64(share)]]
    if ratio is not None:
        values.append([PROVIDER, ["rs", ud, "plant", node], "large_failure_ratio", b64(ratio)])
    for more_entities, more_values in parts:
        entities, values = entities + more_entities, values + more_values
    return _penalty((entities, values))


#: ``{(side, max_share): {method: shortfall}}``
EXPECTED = {
    ("output", 0.0): {WHOLE: (0.0, 90.0, 240.0), SHARE: (0.0, 30.0, 80.0), ALWAYS: (100.0,) * 3, ONLINE: (0.0, 100.0, 100.0), EXACT: (0.0, 90.0, 100.0)},
    ("output", 0.2): {WHOLE: (0.0, 90.0, 240.0), SHARE: (0.0, 0.0, 40.0), ALWAYS: (60.0,) * 3, ONLINE: (0.0, 60.0, 60.0), EXACT: (0.0, 60.0, 60.0)},
    ("input", 0.0): {WHOLE: (0.0, 80.0, 480.0), SHARE: (0.0, 80.0 / 3.0, 160.0), ALWAYS: (200.0,) * 3, ONLINE: (0.0, 200.0, 200.0), EXACT: (0.0, 80.0, 200.0)},
    ("input", 0.2): {WHOLE: (0.0, 80.0, 480.0), SHARE: (0.0, 0.0, 120.0), ALWAYS: (160.0,) * 3, ONLINE: (0.0, 160.0, 160.0), EXACT: (0.0, 80.0, 160.0)},
}


def _name(side: str, share: float, method: str) -> str:
    return f"{side[:1]}{int(10 * share)}m{METHODS.index(method)}"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("side, share", EXPECTED)
def test_a_flow_without_a_limit_is_no_part_of_a_full_subunit(tmp_path_factory, side, share, method) -> None:
    cases = {_name(s, held, m): _with_free_flow(s, m, share=held) for s, held in EXPECTED for m in METHODS}
    (step,) = _run(tmp_path_factory, "lff_plain", cases, 3, EXACT_SOLVE)[0].values()
    case = _name(side, share, method)
    assert _report(step, case, "shortfall") == _near(*EXPECTED[side, share][method])
    # Nor of the most that a shortfall can be.
    scale = utf8(reserve_shortfall_scale(step.flex_data).frame.lazy().collect())
    assert scale.filter(scale["g"] == f"g_{case}")["value"].max() <= 600.0 + 1e-6


def test_all_subunits_hold_reserve_at_such_a_flow(tmp_path_factory) -> None:
    """One of three is away."""
    cases = {f"m{METHODS.index(m)}": _with_free_flow("output", m, share=0.2, load=[200.0], availability=AVAILABLE) for m in METHODS}
    (step,) = _run(tmp_path_factory, "lff_away", cases, 1, EXACT_SOLVE)[0].values()
    assert {m: _report(step, f"m{METHODS.index(m)}", "shortfall") for m in METHODS} == {
        WHOLE: _near(200.0), SHARE: _near(70.0), ALWAYS: _near(60.0), ONLINE: _near(60.0), EXACT: _near(60.0)}


@pytest.mark.parametrize("side, need", [("output", (10.0, 40.0, 90.0)), ("input", (10.0, 110.0 / 3.0, 170.0))])
def test_a_ratio_on_such_a_flow_counts_what_flows(tmp_path_factory, side, need) -> None:
    cases = {s[:1]: _with_free_flow(s, SHARE, ratio=1.0) for s in SIDES}
    (step,) = _run(tmp_path_factory, "lff_ratio", cases, 3, EXACT_SOLVE)[0].values()
    assert _report(step, side[:1], "shortfall") == _near(*need)


def _one_in_one_out(zero: str) -> tuple[list, list]:
    """The plant turns fuel into power for the town, one flow in the model: a coefficient of 0 at the *zero* end takes the limit from both."""
    entities, values = _town(90.0, plant={"large_failure_method": ALWAYS, "efficiency": 0.5})
    nodes, inflows = _node("fuel", 2000.0, free=True)
    cls, node = ("unit__inputNode", "fuel") if zero == "input" else ("unit__outputNode", "town")
    return entities + nodes + [["unit__inputNode", ["plant", "fuel"], None]], values + inflows + [[cls, ["plant", node], "conversion_flow_coeff", b64(0.0)]]


def test_a_ratio_on_such_a_flow_is_an_input_error_with_a_full_subunit(tmp_path_factory) -> None:
    cases = {f"{side[:1]}m{METHODS.index(m)}": _with_free_flow(side, m, ratio=1.0) for side in SIDES for m in METHODS}
    cases |= {"direct": _one_in_one_out("input"), "directout": _one_in_one_out("output")}
    with pytest.raises(FlexToolConfigError) as error:
        _run(tmp_path_factory, "lff_error", cases, 1)
    lines = [line.strip() for line in str(error.value).splitlines() if line.strip().startswith("unit '")]
    found = {line.split("'")[1]: line for line in lines}
    assert set(found) == {f"plant_{side[:1]}m{METHODS.index(m)}" for side in SIDES for m in (ALWAYS, ONLINE, EXACT)} | {"plant_direct", "plant_directout"}
    assert len(lines) == len(found)
    for side, (node, *_rest) in SIDES.items():
        case = f"{side[:1]}m{METHODS.index(ALWAYS)}"
        assert all(part in found[f"plant_{case}"] for part in (f"'{node}_{case}'", "conversion_flow_coeff", ALWAYS, WHOLE))
    assert all(part in found["plant_direct"] for part in ("'town_direct'", "'fuel_direct'"))


def test_a_ratio_in_the_other_direction_loses_nothing(tmp_path_factory) -> None:
    """An upward requirement is about what the plant brings: a ratio on its auxiliary power has no effect there, so it is no error."""
    entities, values = _with_free_flow("input", ALWAYS)
    up = [PROVIDER, ["rs", "up", "plant", "aux"]]
    group = ["reserve__upDown__group", ["rs", "up", "g"]]
    rows = (entities + [[*up, None], [*group, None]],
            values + [[*up, "large_failure_ratio", b64(1.0)], [*up, "max_share", b64(0.0)], [*group, "reserve_method", b64("large_failure_only")]])
    (step,) = _run(tmp_path_factory, "lff_other", {"o": rows}, 1)[0].values()
    from flextool.engine.output._reserve_report import reserve_requirement_report

    summary = reserve_requirement_report(step.flex_data, step.solution)[0]
    needs = {direction: need for direction, need in summary.select("updown", "requirement_n_1").iter_rows()}
    assert needs.pop("down") == pytest.approx(200.0)
    assert not any(needs.values())
