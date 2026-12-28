"""A flow with a *fixed* profile offers no reserve; with a fee on the profile it may, and the reserve pays the fee.

*fixed* is an *upper_limit* and a *lower_limit* at once, for the flow and its reserve together
(``profile_flow_upper_limit``, ``profile_flow_lower_limit``, ``profile_flow_*_limit_reserve``).  Before, a fixed profile held
only the flow, so a unit of 100 MW fixed at 60 could hold 40 MW upward and 60 MW downward.

The model: one step of an hour, 200 MW of demand at node w, served by *plant* (100 MW, efficiency 0.5, no cost, input from node
x) and by a second unit at *energy* CUR/MWh.  Every requirement that nobody holds costs ``penalty_reserve`` 100 CUR/MW.  The
expected values are derived by hand in each test, in CUR/h.
"""
from __future__ import annotations

import pandas as pd
import polars as pl
import pytest
from spinedb_api import Array, Map

from flextool.engine import run_chain_from_db
from flextool.engine.model.core._profile_fees import _Plan
from tests._support.result_frames import read_lean_parquet
from tests._support.coded_warnings import capture_coded
from tests.db_utils import new_db
from tests.engine._unit_db import utf8, write_run_outputs

pytestmark = pytest.mark.solver

PLANT, LINE, STORE = ("unit", "plant"), ("connection", "line"), ("storage", "store")
LINKS = {PLANT: ("reserve__upDown__unit__node", "unit__node__profile"),
         LINE: ("reserve__upDown__connection__node", "connection__profile"),
         STORE: ("reserve__upDown__storage", "storage__profile")}
INF = float("inf")


def _over(axis: str, values: dict) -> Map:
    return Map(list(values), list(values.values()), index_name=axis)


def _ladder(*tiers: tuple[float, float]) -> Map:
    return _over("tier", {str(i): _over("field", {"price": p, "quantity": q}) for i, (p, q) in enumerate(tiers, 1)})


def _system(energy: float, demand: float = 200.0) -> dict:
    """Node w with its demand and the second unit; node x with plenty of free fuel."""
    slack = {"node_type": "balance", "penalty_up": 3000.0}
    return {("node", "w"): {**slack, "penalty_down": 3000.0, "inflow": -demand},
            ("node", "x"): {**slack, "penalty_down": 0.0, "inflow": 400.0},
            ("unit", "second"): {"existing": 1000.0}, ("unit__outputNode", ("second", "w")): {"other_operational_cost": energy}}


def _plant(**values) -> dict:
    return {PLANT: {"existing": 100.0, "efficiency": 0.5, **values}, ("unit__inputNode", ("plant", "x")): {},
            ("unit__outputNode", ("plant", "w")): {}}


def _chp() -> dict:
    """The plant with a second output, heat, that nothing needs: its fuel, power and heat are flows of their own."""
    return {**_plant(), ("node", "h"): {"node_type": "balance", "penalty_up": 3000.0, "penalty_down": 3000.0},
            ("unit__outputNode", ("plant", "h")): {}}


def _two_fuels(**values) -> dict:
    """The plant with a second input, y, with plenty of free fuel too: 2 MW of the two together per MW of output."""
    return {**_plant(**values), ("node", "y"): _system(0.0)[("node", "x")], ("unit__inputNode", ("plant", "y")): {}}


#: One input and one output with a curve of three lines, so also two flows: 2 MW of input per MW up to 70 MW, 250 in all at 100.
CURVE = {"conversion_method": "piecewise_linear",
         "piecewise_linear_efficiency": Map([0.4, 0.7, 1.0], [0.5, 0.5, 0.4], index_name="load")}


def _line(method: str, first: str = "x", second: str = "w", efficiency: float = 1.0) -> dict:
    """A line of 100 MW; node x has 60 MW to give, and more at 40 CUR/MWh."""
    return {LINE: {"existing": 100.0, "efficiency": efficiency, "transfer_method": method},
            ("connection__node__node", ("line", first, second)): {}, ("node", "x"): {
                "node_type": "balance", "penalty_up": 3000.0, "penalty_down": 3000.0, "inflow": 60.0},
            ("unit", "sender"): {"existing": 1000.0}, ("unit__outputNode", ("sender", "x")): {"other_operational_cost": 40.0}}


def _store(method: str) -> dict:
    """A half full storage at w: 100 MW, 1,000 MWh, 0.9 each way."""
    return {STORE: {"storage_method": method, "number_of_existing_storages": 1.0, "unit_size_flow": 100.0,
                    "unit_size_energy": 1000.0, "efficiency": 0.9 if method.endswith("_only") else 0.81,
                    "storage_state_start": 0.5, "storage_start_end_method": "fix_start"},
            ("storage__node", ("store", "w")): {}}


def _profiles(flow: tuple, *profiles: tuple, node: str = "w", target: str | None = None) -> dict:
    """The profiles ``(profile_method, value, fees)`` of *flow*; a unit's are at *node*, a storage's on its *target*, or each at
    the node or on the target it names itself, ``(…, node or target)``."""
    rows: dict = {}
    for i, (method, value, fees, *own) in enumerate(profiles):
        node, target = (own[0], None) if own and flow == PLANT else (node, own[0] if own else target)
        ends = (flow[1], node, f"p{i}") if flow == PLANT else (flow[1], f"p{i}")
        rows[("profile", f"p{i}")] = {"profile": value}
        rows[(LINKS[flow][1], ends)] = {"profile_method": method, **fees, **({"profile_target": target} if target else {})}
    return rows


def _reserve(flow: tuple, products: dict[str, float], penalty: float = 100.0, own_share: bool = True) -> dict:
    """*flow* may hold the *products* ``{"up@w": MW required}``, each a reserve of its own, up to its capacity: with a
    ``max_share`` of 1, or without one (*own_share* false), as the default is 1 too."""
    rows: dict = {}
    for product, need in products.items():
        ud, node = product.split("@")
        link = (product, ud, flow[1]) if flow == STORE else (product, ud, flow[1], node)
        rows |= {("reserve", product): {}, ("upDown", ud): {}, ("group", f"at_{node}"): {},
                 ("group__node", (f"at_{node}", node)): {}, (LINKS[flow][0], link): {"max_share": 1.0, "reliability": 1.0} if own_share else {},
                 ("reserve__upDown__group", (product, ud, f"at_{node}")): {
                     "reserve_method": "timeseries_only", "reservation": need, "penalty_reserve": penalty}}
    return rows


class _Run:
    """The model of the merged *parts* solved for *periods* of *steps* hours: ``cost`` {solve: CUR/h}, the ``held`` reserve and
    the ``flow`` of the first step, and the result tables."""

    def __init__(self, tmp_path, *parts: dict, steps: int = 1, periods: tuple[str, ...] = ("p1",), solves: dict | None = None):
        names = [f"t{i}" for i in range(1, steps + 1)]
        model: dict = {("model", "flextool"): {"solves": Array(["s"])},
                       ("timeline", "tl"): {"timestep_duration": _over("time", {t: 1.0 for t in names})},
                       ("timeset", "ts"): {"timeline": "tl", "timeset_duration": _over("time", {"t1": float(steps)})}}
        for name, values in (solves or {"s": {"solve_mode": "single_solve"}}).items():
            model[("solve", name)] = {"period_timeset": _over("period", {p: "ts" for p in periods}),
                                      "years_represented": _over("period", {p: 1.0 for p in periods}),
                                      "realized_periods": Array(list(periods)), **values}
        for part in parts:
            for key, values in part.items():
                model[key] = {**model.get(key, {}), **values}
        entities = sorted(model, key=lambda key: isinstance(key[1], tuple))
        url = new_db(tmp_path / "m.sqlite", alternatives=[("a", "")], scenarios=[("s", False, "")],
                     scenario_alternatives=[("s", "a", None)], entities=entities,
                     entity_alternatives=[(c, (e,), "a", True) for c, e in entities if c in ("node", "unit", "connection", "storage")],
                     parameter_values=[(c, e, p, v, "a") for (c, e), values in model.items() for p, v in values.items()])
        self.folder = tmp_path
        self.steps = run_chain_from_db(url, "s", work_folder=tmp_path / "work", keep_solutions=True)
        self.last = list(self.steps.values())[-1]
        self.cost = {name: step.solution.obj * steps / 8760 for name, step in self.steps.items()}
        size = dict(utf8(self.last.flex_data.p_unitsize.frame).select("p", "value").iter_rows())

        def values(name: str) -> pl.DataFrame:
            frame = utf8(self.last.solution.value(name)).filter(pl.col("p").str.split("|").list.first().is_in(["plant", "line", "store"]))
            first_step = frame.select("d", "t").unique().sort("d", "t").head(1)
            return (frame.join(first_step, on=["d", "t"], how="semi")
                    .with_columns(pl.col("value") * pl.col("p").replace_strict(size, return_dtype=pl.Float64)))

        self.held = dict(values("v_reserve").select("r", "value").iter_rows()) if "v_reserve" in self.last.solution._vars else {}
        self.flow = {(source, sink): mw for source, sink, mw in values("v_flow").select("source", "sink", "value").iter_rows()}

    def table(self, name: str) -> pd.DataFrame:
        out = self.folder / "out"
        if not out.exists():
            out.mkdir()
            write_run_outputs(self.steps, self.folder / "work", "s", out)
        return read_lean_parquet(next(out.rglob(f"{name}.parquet")))


ALL = {"up@w": 1000.0, "down@w": 1000.0, "up@x": 1000.0, "down@x": 1000.0}
AT_W = {"up@w": 1000.0, "down@w": 1000.0}
ONE_VAR = "no_losses_no_variable_cost"


@pytest.mark.parametrize("flow, parts, share, products", [
    (PLANT, _plant(), 0.6, ALL),
    (PLANT, _plant(), 0.6, {"up@x": 1000.0, "down@x": 1000.0}),
    (PLANT, _plant(startup_method="linear", min_load=0.3), 0.6, ALL),
    (LINE, _line("unidirectional", efficiency=0.8), 0.6, ALL),
    (LINE, _line("regular"), 0.6, ALL),
    (LINE, _line(ONE_VAR), 0.6, ALL),
    (LINE, _line(ONE_VAR, "w", "x"), -0.6, ALL),
    (STORE, _store("charge_only"), 0.3, AT_W),
    (STORE, _store("discharge_only"), 0.3, AT_W),
    (STORE, _store("round_trip_exclusive_mip"), 0.3, AT_W)],
    ids=["unit", "unit_at_its_input", "online_unit", "one_way", "regular", "lossless", "lossless_from_w", "charge_only", "discharge_only", "exclusive"])
def test_a_fixed_flow_offers_no_reserve(tmp_path, flow, parts, share, products) -> None:
    """No headroom in either direction, at either node.  Before, the unit held 40 up and 60 down at w, or 120 and 80 at x, the
    one-way line 40, 60, 75 and 50.  An *exclusive_mip* storage that is set to discharge cannot charge instead."""
    target = {"charge_only": "charge", "discharge_only": "discharge", "round_trip_exclusive_mip": "discharge"}.get(
        parts.get(STORE, {}).get("storage_method"))
    run = _Run(tmp_path, _system(20.0), parts, _profiles(flow, ("fixed", share, {}), target=target), _reserve(flow, products))
    assert run.held == pytest.approx({product: 0.0 for product in products}, abs=1e-5)


def test_a_storage_offers_reserve_with_its_other_flow(tmp_path) -> None:
    """Discharge fixed at 30 MW, both ways at once allowed, the level at the end as at the start: it charges 30 / 0.9 = 33.33
    into the storage, 37.04 at w.  Up: the charge it can stop, 37.04; down: the charge it can add, (100 − 33.33) / 0.9 = 74.07.
    Before, 100 each: the discharge was free to change."""
    ends = {STORE: {"storage_start_end_method": "fix_start_end", "storage_state_end": 0.5}}
    run = _Run(tmp_path, _system(20.0), _store("round_trip_simultaneous_allowed"), ends,
               _profiles(STORE, ("fixed", 0.3, {}), target="discharge"), _reserve(STORE, AT_W))
    assert run.held == pytest.approx({"up@w": 30 / 0.81, "down@w": (100 - 30 / 0.9) / 0.9})


@pytest.mark.parametrize("target, product, held", [("discharge", "down@w", 70.0), ("charge", "up@w", 70 / 0.9)])
def test_the_lower_limit_of_a_storage_that_goes_one_way_at_a_time(tmp_path, target, product, held) -> None:
    """*round_trip_exclusive_mip*, at least 30 MW of discharge (of charge into the storage): it runs at 100 and can stop 70, for
    the charge 70 / 0.9 at w.  Before (since 4.8.0) it held 100, as if it could turn round in the step."""
    run = _Run(tmp_path, _system(20.0), _store("round_trip_exclusive_mip"),
               _profiles(STORE, ("lower_limit", 0.3, {}), target=target), _reserve(STORE, {product: 1000.0}))
    assert run.held == pytest.approx({product: held})


def test_a_lower_limit_of_0_leaves_the_direction_that_the_storage_is_set_to(tmp_path) -> None:
    """*round_trip_exclusive_mip* that must charge at least 30 MW, with a discharge *lower_limit* of 0: it can add 70 MW of charge,
    70 / 0.9 at w."""
    run = _Run(tmp_path, _system(20.0), _store("round_trip_exclusive_mip"),
               _profiles(STORE, ("lower_limit", 0.3, {}, "charge"), ("lower_limit", 0.0, {}, "discharge")),
               _reserve(STORE, {"down@w": 1000.0}))
    assert run.held == pytest.approx({"down@w": 70 / 0.9})


@pytest.mark.parametrize("target, product", [("charge", "up@w"), ("discharge", "down@w")])
def test_the_lower_limit_of_a_storage_whose_flows_share_the_capacity(tmp_path, target, product) -> None:
    """*round_trip_combined_limit*, 100 MW for both flows together, at least 60 of charge: it charges at 100, and after its
    upward reserve is used 60 are left, so it can discharge at 40: (100 − 60) / 0.9 + 40.  The other way round 40 stopped and 40
    of charge, 40 / 0.9 at w.  Before (since 4.8.0) it counted on 100 MW of the other flow beside the 60."""
    run = _Run(tmp_path, _system(20.0), _store("round_trip_combined_limit"),
               _profiles(STORE, ("lower_limit", 0.6, {}), target=target), _reserve(STORE, {product: 1000.0}))
    assert run.held == pytest.approx({product: 40 + 40 / 0.9})


def test_a_storage_with_a_lower_limit_on_both_flows(tmp_path) -> None:
    """At least 30 MW of charge and of discharge.  At w it can give 100 − 30 / 0.9 = 66.67 at most and take 100 / 0.9 − 30 = 81.11,
    so its two reserves are 147.78 together, whatever it does; it gives 18.89, as the downward one is 100 at most.  Each MW short
    of the two requirements of 1,000 costs 100."""
    run = _Run(tmp_path, _system(20.0), _store("round_trip_simultaneous_allowed"),
               _profiles(STORE, ("lower_limit", 0.3, {}, "charge"), ("lower_limit", 0.3, {}, "discharge")), _reserve(STORE, AT_W))
    most, least = 100 - 30 / 0.9, 30 - 100 / 0.9
    assert run.held == pytest.approx({"up@w": most - (100 + least), "down@w": 100.0})
    assert run.cost["s"] == pytest.approx((200 - (100 + least)) * 20 + (2000 - (most - least)) * 100)


@pytest.mark.parametrize("charge_fees, discharge_fees, need, held, fee", [
    ({}, {}, AT_W, 0.0, 0.0), ({}, {"fee_above": 35.0}, {"up@w": 9.0}, 9.0, 9 * 35),
    ({"fee_below": 35.0}, {}, {"up@w": 9.0}, 9.0, 9 * 0.9 * 35), ({"fee_above": 35.0}, {}, {"down@w": 9.0}, 9.0, 9 * 0.9 * 35),
    ({}, {"fee_below": 35.0}, {"down@w": 9.0}, 9.0, 9 * 35)],
    ids=["no_fee", "more_discharge", "less_charge", "more_charge", "less_discharge"])
def test_a_storage_with_both_flows_fixed(tmp_path, charge_fees, discharge_fees, need, held, fee) -> None:
    """Charge and discharge fixed at 30 MW each (33.33 of charge at w): neither can change, so there is no reserve.  With a fee on
    one side of one of them, that change gives the reserve: 9 MW at w are 9 of discharge or 8.1 of charge into the storage."""
    run = _Run(tmp_path, _system(20.0), _store("round_trip_simultaneous_allowed"),
               _profiles(STORE, ("fixed", 0.3, charge_fees, "charge"), ("fixed", 0.3, discharge_fees, "discharge")),
               _reserve(STORE, need))
    assert run.held == pytest.approx(dict.fromkeys(need, held), abs=1e-5)
    if fee:
        assert run.cost["s"] == pytest.approx((200 - 30 + 30 / 0.9) * 20 + fee)


def test_limits_of_both_kinds_of_flow_in_one_model(tmp_path) -> None:
    """The rows of a one-way and of a two-way line, and of both flows of a storage, stand side by side (the run stopped before,
    "already declared").  With a flow of at most 50 MW each way, the two lines can together draw 100 more at x than they do, and
    they do nothing.  The storage holds 50 − d + c / 0.9 up and d + (50 − c) / 0.9 down, together 50 + 50 / 0.9 whatever its flows
    are; as neither is more than 100, it discharges 100 − 50 / 0.9.  Each MW short of the three requirements of 1,000 costs 100."""
    second = {("node", "x"): {"inflow": 0.0}, ("connection", "two_way"): {"existing": 100.0, "transfer_method": "regular"},
              ("connection__node__node", ("two_way", "x", "w")): {}, ("connection__profile", ("two_way", "p0")): {
                  "profile_method": "upper_limit"},
              ("reserve__upDown__connection__node", ("down@x", "down", "two_way", "x")): {"max_share": 1.0, "reliability": 1.0}}
    limits = {("profile", "ps"): {"profile": 0.5}, **{("storage__profile", ("store", p)): {
        "profile_method": "upper_limit", "profile_target": target} for p, target in (("ps", "charge"), ("p0", "discharge"))}}
    run = _Run(tmp_path, _system(20.0), _line("unidirectional"), _profiles(LINE, ("upper_limit", 0.5, {})),
               _reserve(LINE, {"down@x": 1000.0}), second, _store("round_trip_simultaneous_allowed"), limits, _reserve(STORE, AT_W))
    assert run.cost["s"] == pytest.approx((100 + 50 / 0.9) * 20 + (1000 - 100) * 100 + (2000 - 50 - 50 / 0.9) * 100)


@pytest.mark.parametrize("parts, profile, node, need, held", [
    (_chp(), ("fixed", 1.2, {}), "x", {"up@w": 1000.0, "down@w": 1000.0}, {"up@w": 0.0, "down@w": 0.0}),
    (_chp(), ("upper_limit", 1.2, {}), "x", {"up@w": 1000.0}, {"up@w": 60.0}),
    ({**_chp(), ("unit__inputNode", ("plant", "x")): {"conversion_flow_coeff": 0.8}}, ("upper_limit", 1.2, {}), "x",
     {"up@w": 1000.0}, {"up@w": 48.0}),
    (_chp(), ("lower_limit", 1.2, {}), "x", {"down@w": 1000.0}, {"down@w": 40.0}),
    (_chp(), ("fixed", 0.6, {}), "w", {"down@x": 1000.0}, {"down@x": 80.0}),
    (_plant(**CURVE), ("fixed", 0.6, {}), "w", {"up@x": 1000.0, "down@x": 1000.0}, {"up@x": 0.0, "down@x": 0.0}),
    (_plant(**CURVE), ("fixed", 0.6, {}), "x", {"up@w": 1000.0, "down@x": 1000.0}, {"up@w": 0.0, "down@x": 0.0}),
    (_two_fuels(), ("fixed", 0.6, {}), "x", {"up@w": 1000.0}, {"up@w": 70.0})],
    ids=["fuel_fixed", "fuel_at_most", "weighted_fuel", "fuel_at_least", "one_output_fixed", "curve_output", "curve_input", "second_input"])
def test_the_other_end_of_a_unit(tmp_path, parts, profile, node, need, held) -> None:
    """The only fuel input ties the reserve at the outputs: with 120 MW of fuel, 60 of output, nothing up or down; at most 120 lets
    the plant hold all 60 as upward reserve (48 when a MW of fuel counts for 0.8), at least 120 lets it stop 40 of 100.  Before: 40 and 60, 100, 100, 100.  One output fixed
    leaves the fuel of the other one, 40 / 0.5 = 80.  With one input and one output either end ties the other (before: 250 and
    130).  A second fuel can take over: 60 MW of the first give 30, the second up to 70 more."""
    run = _Run(tmp_path, _system(20.0), parts, _profiles(PLANT, profile, node=node), _reserve(PLANT, need))
    assert run.held == pytest.approx(held, abs=1e-5)


#: The CHP plant with the curve: 2 MW of fuel per MW of output up to 70 MW, 11 / 3 beyond: 250 for 100.
CURVE_CHP = {**_chp(), PLANT: {**_plant(**CURVE)[PLANT]}}
STEEP = (180 + 350 / 3) / (11 / 3)


def _online_at_most(share: float) -> dict:
    """Units online up to *share* of the capacity."""
    return {"startup_method": "linear", "constraint_online_coeff": _over("constraint", {"cap": 1.0})}, {
        ("constraint", "cap"): {"sense": "less_than", "constant": share}}


@pytest.mark.parametrize("parts, profiles, need, held", [
    (_two_fuels(), [("fixed", 0.6, {}, "x"), ("fixed", 0.6, {}, "y")], {"up@w": 1000.0, "down@w": 1000.0}, {"up@w": 0.0, "down@w": 0.0}),
    (_chp(), [("fixed", 0.4, {}, "w"), ("fixed", 0.3, {}, "h")], {"up@x": 1000.0, "down@x": 1000.0}, {"up@x": 0.0, "down@x": 0.0}),
    (_two_fuels(), [("fixed", 0.6, {}, "x")], {"down@w": 1000.0}, {"down@w": 70.0}),
    (_two_fuels(), [("upper_limit", 0.6, {}, "x"), ("upper_limit", 0.5, {}, "y")], {"up@w": 1000.0}, {"up@w": 55.0}),
    (_two_fuels(), [("fixed", 0.6, {}, "w")], {"down@x": 1000.0}, {"down@x": 120.0}),
    (_two_fuels(), [("fixed", 0.6, {}, "y")], {"down@x": 1000.0}, {"down@x": 140.0}),
    ({**_two_fuels(**_online_at_most(0.8)[0]), **_online_at_most(0.8)[1]}, [("fixed", 0.6, {}, "y")], {"down@x": 1000.0}, {"down@x": 100.0}),
    ({**_chp(), ("unit__outputNode", ("plant", "h")): {"conversion_flow_coeff": 0.5}}, [("fixed", 0.4, {}, "w")], {"down@x": 1000.0},
     {"down@x": 60.0}),
    (CURVE_CHP, [("upper_limit", 1.2, {}, "x")], {"up@w": 1000.0}, {"up@w": 60.0}),
    (CURVE_CHP, [("upper_limit", 1.8, {}, "x")], {"up@w": 1000.0}, {"up@w": STEEP}),
    ({**CURVE_CHP, PLANT: {**CURVE_CHP[PLANT], "startup_method": "linear"}}, [("upper_limit", 1.8, {}, "x")], {"up@w": 1000.0}, {"up@w": STEEP}),
    (CURVE_CHP, [("fixed", 1.2, {}, "x")], {"up@w": 1000.0}, {"up@w": 0.0})],
    ids=["both_fuels", "both_outputs", "one_fuel_down", "both_fuels_at_most", "other_fuel_gives_way", "other_fuel_stays",
         "other_fuel_stays_online", "output_of_another_weight", "flat_line", "steep_line", "steep_line_online", "fixed_fuel_of_a_curve"])
def test_the_flows_at_the_other_end_together(tmp_path, parts, profiles, need, held) -> None:
    """What all flows at the other end can do together limits the reserve.  Both fuels fixed at 60 MW: 120 for 60 of output, nothing
    up or down (before: 40 and 60).  Both outputs fixed: the fuel stays at 140 (before: 140 up and 60 down).  One fuel fixed at 60, 100
    of output: only the other one can go, down to 30 of output (before: 100).  At most 60 and 50: 110 of fuel, 55 of output (before:
    100).  Output fixed at 60 on 120 of fuel y: x can take over all of it (before: 200).  Fuel y fixed at 60: x can take the rest of the 200 that the
    plant burns at full output (before: 200), or of 160 with 80 MW online.  Power fixed at 40, heat at half the fuel of power and at most the 60 MW left: fuel up to
    2 · (40 + 30) = 140 from 80 (before: 120 more).  With the curve, idle and at most 120 or 180 MW of fuel: 60 MW on the first line,
    80.9 on the second (before: 32.7 and 49.1, all of it at the steep line).  Fuel fixed: the plant cannot make less, burn the same and offer
    the rest as reserve."""
    run = _Run(tmp_path, _system(20.0), parts, _profiles(PLANT, *profiles), _reserve(PLANT, need))
    assert run.held == pytest.approx(held, abs=1e-5)


@pytest.mark.parametrize("energy, parts, profiles, need, cost", [
    (20.0, _two_fuels(), [("fixed", 0.6, {"fee_above": 35.0}, "x"), ("fixed", 0.6, {}, "y")], {"up@w": 10.0}, 20 * 35),
    (15.0, _two_fuels(), [("fixed", 0.6, {"fee_above": _ladder((10.0, 10.0), (40.0, INF))}, "x"), ("fixed", 0.6, {"fee_above": 25.0}, "y")],
     {"up@w": 10.0}, 10 * 10 + 10 * 25),
    (20.0, _two_fuels(), [("fixed", 0.6, {"fee_below": 10.0}, "x"), ("fixed", 0.6, {"fee_below": 100.0}, "y")], {"down@w": 50.0},
     60 * 10 + 40 * 100),
    (20.0, _chp(), [("fixed", 0.3, {"fee_above": 35.0}, "w"), ("fixed", 0.3, {}, "h")], {"down@x": 20.0}, 10 * 35),
    (20.0, _chp(), [("fixed", 1.2, {"fee_above": 35.0}, "x")], {"up@w": 10.0, "down@x": 20.0}, 20 * 35),
    (20.0, _plant(), [("fixed", 0.6, {"fee_above": 35.0}, "w")], {"up@w": 10.0, "down@x": 20.0}, 10 * 35),
    (20.0, _plant(), [("fixed", 0.6, {"fee_below": 35.0}, "w")], {"down@w": 10.0, "up@x": 20.0}, 10 * 35),
    (20.0, _plant(**CURVE), [("fixed", 0.6, {"fee_above": 35.0}, "w")], {"up@w": 10.0, "down@x": 20.0}, 10 * 35),
    (20.0, CURVE_CHP, [("fixed", 1.2, {"fee_above": 35.0}, "x")], {"up@w": 10.0}, 20 * 35)],
    ids=["one_of_two_fuels", "ladder_and_fee", "a_fuel_gives_no_more_than_it_has", "one_of_two_outputs", "both_ends_of_a_chp",
         "both_ends", "both_ends_less", "both_ends_with_a_curve", "line_of_the_curve"])
def test_the_reserve_pays_the_fee_of_the_flow_that_takes_it(tmp_path, energy, parts, profiles, need, cost) -> None:
    """10 MW of output are 20 MW of fuel: the flow with a fee takes them, the cheapest first.  50 MW down are 100 of fuel: 60 of the
    fuel at 10, all that there is, and 40 of the one at 100.  20 MW of fuel are 10 MW of power.  One change of the unit serves the
    reserve at both its ends and pays once (before: twice).  With the curve 10 MW more at 60 MW need 2 MW of fuel each (before: 11 / 3,
    the steepest line)."""
    run = _Run(tmp_path, _system(energy), parts, _profiles(PLANT, *profiles), _reserve(PLANT, need, penalty=1000.0))
    output = run.flow.get(("x", "w"), 0.0) + run.flow.get(("plant", "w"), 0.0)
    heat = 3000 * run.flow.get(("plant", "h"), 0.0)
    assert run.cost["s"] == pytest.approx((200 - output) * energy + heat + cost)
    assert output == pytest.approx(30.0 if profiles[0][1] == 0.3 else 60.0)
    assert run.held == pytest.approx(need)


def test_the_reserve_at_both_ends_of_a_unit_needs_its_fuel_once(tmp_path) -> None:
    """At most 120 MW of fuel, idle: 60 MW up at the power output or 120 down at the fuel, each on its own (before: 0 and 120)."""
    run = _Run(tmp_path, _system(0.0), _chp(), _profiles(PLANT, ("upper_limit", 1.2, {}), node="x"),
               _reserve(PLANT, {"up@w": 60.0, "down@x": 120.0}))
    assert run.held == pytest.approx({"up@w": 60.0, "down@x": 120.0})
    assert run.cost["s"] == pytest.approx(0.0, abs=1e-6)


def test_the_opposite_flow_of_a_line_has_only_its_online_capacity(tmp_path) -> None:
    """Two-way line, 0.8, at least 30 MW each way and at most 60 MW online.  It sends 60 to w and 30 back: 75 leave x and 30 arrive.
    With 30 to w and 60 back x gets 60 − 37.5 = 22.5 net, 67.5 more (before: 100, on 100 MW coming back)."""
    online, limit = _online_at_most(0.6)
    run = _Run(tmp_path, _system(100.0), _line("regular", efficiency=0.8), {LINE: online}, limit,
               _profiles(LINE, ("lower_limit", 0.3, {})), _reserve(LINE, {"up@x": 1000.0}))
    assert run.flow == pytest.approx({("x", "w"): 60.0, ("w", "x"): 30.0})
    assert run.held == pytest.approx({"up@x": 67.5})


@pytest.mark.parametrize("method", ["lower_limit", "fixed"])
@pytest.mark.parametrize("units", [{"startup_method": "linear"}, {"startup_method": "integer", "existing": 10.0, "virtual_unitsize": 10.0}],
                         ids=["linear", "integer"])
def test_a_line_with_less_online_than_its_lower_limit_pays_the_fee(tmp_path, units, method) -> None:
    """Two-way line, 0.5, 30 MW each way with a ``fee_below`` of 5, at most 10 MW online; node x needs 100 MW at 40.  It sends 10 MW to w for
    20 drawn at x, and none back: 20 and 30 MW too little.  20 MW upward at x are 10 MW coming and 5 less going, which is 5 MW more too
    little.  190 MW at 100, 120 at 40 and 55 at 5 (before: no solution, as the row of the online capacity had no fee)."""
    share = 1.0 if "virtual_unitsize" in units else 0.1
    online, limit = _online_at_most(share)
    run = _Run(tmp_path, _system(100.0), _line("regular", efficiency=0.5), {("node", "x"): {"inflow": -100.0}}, {LINE: {**online, **units}}, limit,
               _profiles(LINE, (method, 0.3, {"fee_below": 5.0})), _reserve(LINE, {"up@x": 20.0}))
    assert run.cost["s"] == pytest.approx(190 * 100 + 120 * 40 + 55 * 5)
    assert run.flow == pytest.approx({("x", "w"): 10.0, ("w", "x"): 0.0}, abs=1e-6)
    assert run.held == pytest.approx({"up@x": 20.0})


def test_the_fee_of_a_row_is_looked_up_by_its_profile_method() -> None:
    """A row that asks for the fee of no hard side is a mistake in the model, not a row without a fee."""
    for unknown in ("none", "lower_limit_reserve_online_linear"):
        with pytest.raises(ValueError, match=unknown):
            _Plan("flow").relax_terms(unknown)


def test_a_unit_with_a_delay_is_left_out(tmp_path) -> None:
    """The output of an hour comes from the fuel of the hour before: fixed fuel does not limit the reserve at the output, 40."""
    run = _Run(tmp_path, _system(20.0), _plant(delay=1.0), _profiles(PLANT, ("fixed", 1.2, {}), node="x"),
               _reserve(PLANT, {"up@w": 1000.0}), steps=2)
    assert run.held == pytest.approx({"up@w": 40.0})


@pytest.mark.parametrize("parts, node, fees, need, cost", [
    (_chp(), "x", {"fee_above": 35.0}, {"up@w": 10.0}, 2 * 10 * 35),
    (_plant(**CURVE), "w", {"fee_below": 35.0}, {"up@x": 12.0}, 12 / 2 * 35),
    (_plant(**CURVE), "w", {"fee_above": 35.0}, {"down@x": 12.0}, 12 / 2 * 35)], ids=["fuel", "curve_less", "curve_more"])
def test_the_fee_counts_the_reserve_in_the_profiled_flow(tmp_path, parts, node, fees, need, cost) -> None:
    """10 MW of power need 20 MW of fuel.  12 MW of input are 6 MW of output on the flattest line of the curve, 2 MW per MW: the
    most that the output can change."""
    run = _Run(tmp_path, _system(20.0), parts, _profiles(PLANT, ("fixed", 1.2 if node == "x" else 0.6, fees), node=node),
               _reserve(PLANT, need))
    assert run.cost["s"] == pytest.approx(140 * 20 + cost)
    assert run.held == pytest.approx(need)


@pytest.mark.parametrize("energy, fees, need, penalty, flow, held, cost", [
    (20.0, {"fee_above": 35.0}, {"up@w": 10.0}, 100.0, 60.0, 10.0, 140 * 20 + 10 * 35),
    (20.0, {"fee_above": 35.0}, {"up@w": 10.0}, 30.0, 60.0, 0.0, 140 * 20 + 10 * 30),
    (50.0, {"fee_above": 35.0}, {"up@w": 10.0}, 100.0, 90.0, 10.0, 110 * 50 + 40 * 35),
    (50.0, {"fee_above": _ladder((10.0, 20.0), (40.0, INF))}, {"up@w": 30.0}, 100.0, 70.0, 30.0, 130 * 50 + 20 * 10 + 20 * 40),
    (50.0, {"fee_below": 35.0}, {"down@w": 10.0}, 100.0, 60.0, 10.0, 140 * 50 + 10 * 35),
    (50.0, {"fee_below": 35.0}, {"up@w": 10.0}, 100.0, 50.0, 10.0, 150 * 50 + 10 * 35)],
    ids=["above", "dearer_than_the_penalty", "flow_and_reserve_above", "ladder", "below", "up_by_producing_less"])
def test_reserve_beyond_a_fixed_profile_pays_the_fee(tmp_path, energy, fees, need, penalty, flow, held, cost) -> None:
    """The plant fixed at 60 MW.  One excess for the flow and its reserve: with energy at 50 it pays 35 to produce up to its 100
    MW, 10 of them held as reserve; on a ladder of 20 MW at 10 and the rest at 40, 10 MW of flow and 30 of reserve.  With a fee
    below only, the upward side stays hard: it holds 10 MW by producing 10 less."""
    run = _Run(tmp_path, _system(energy), _plant(), _profiles(PLANT, ("fixed", 0.6, fees)), _reserve(PLANT, need, penalty))
    assert run.cost["s"] == pytest.approx(cost)
    assert run.flow == pytest.approx({("x", "w"): flow})
    assert run.held == pytest.approx(dict.fromkeys(need, held), abs=1e-6)


def test_one_change_of_a_lines_flow_pays_the_fee_once(tmp_path) -> None:
    """One-way line, efficiency 0.8, fixed at 60 MW with a fee of 35: 10 MW more arrive at w (upward there) and 12.5 more leave x
    (downward there).  140 · 20 + (75 − 60) · 40 + 10 · 35."""
    run = _Run(tmp_path, _system(20.0), _line("unidirectional", efficiency=0.8),
               _profiles(LINE, ("fixed", 0.6, {"fee_above": 35.0})), _reserve(LINE, {"up@w": 10.0, "down@x": 12.5}))
    assert run.cost["s"] == pytest.approx(2800 + 600 + 350)
    assert run.held == pytest.approx({"up@w": 10.0, "down@x": 12.5})


def test_a_period_without_a_fee_is_hard(tmp_path) -> None:
    """The fee starts in p2: the plant holds nothing in p1 (2,800 + 10 · 100) and pays 350 in p2 (2,800 + 350)."""
    run = _Run(tmp_path, _system(20.0), _plant(), _profiles(PLANT, ("fixed", 0.6, {"fee_above": _over("period", {"p2": 35.0})})),
               _reserve(PLANT, {"up@w": 10.0}), periods=("p1", "p2"))
    held = {d: 100 * mw for d, mw in utf8(run.last.solution.value("v_reserve")).select("d", "value").iter_rows()}
    assert held == pytest.approx({"p1": 0.0, "p2": 10.0}, abs=1e-6)
    assert run.cost["s"] == pytest.approx(3800 + 3150)


def test_fixed_is_both_limits_at_once(tmp_path_factory) -> None:
    """Over three hours of changing profile and demand, with a ladder above and a fee below, a *fixed* profile gives the cost of
    an *upper_limit* and a *lower_limit* with its values and its fee on the side that each makes hard."""
    share = _over("time", {"t1": 0.3, "t2": 0.7, "t3": 0.5})
    above, below = {"fee_above": _ladder((5.0, 15.0), (45.0, 20.0))}, {"fee_below": 25.0}
    demand = {("node", "w"): {"inflow": _over("time", {"t1": -150.0, "t2": -80.0, "t3": -200.0})}}
    costs = [_Run(tmp_path_factory.mktemp("both"), _system(30.0), demand, _plant(), _profiles(PLANT, *profiles),
                  _reserve(PLANT, {"up@w": 30.0, "down@x": 60.0}), steps=3).cost["s"]
             for profiles in ([("fixed", share, {**above, **below})],
                              [("upper_limit", share, above), ("lower_limit", share, below)])]
    assert costs[0] == pytest.approx(costs[1])


def test_a_later_market_stage_holds_its_own_profile(tmp_path) -> None:
    """The first stage plans in steps of two hours, at the mean of the profile, 55 MW, and fixes the flow and 10 MW of reserve;
    the second holds the 60 and 50 MW of its hours.  It keeps the award and pays the fee: (140 · 20 + 350) and (150 · 20 +
    350)."""
    fixes = _over("decision_type", {"flow": "fixed", "reserve": "fixed"})
    jump = {"rolling_solve_jump": 2.0, "rolling_solve_horizon": 2.0}
    solves = {"s": {"solve_mode": "market_design", "market_stages": Array(["plan", "real"])},
              "plan": {**jump, "new_stepduration": 2.0, "fixes": fixes, "period_timeset": _over("period", {"p1": "own"})},
              "real": jump}
    run = _Run(tmp_path, _system(20.0), _plant(), {("group", "fixed"): {}, ("group__unit", ("fixed", "plant")): {},
                                                    ("timeset", "own"): {"timeline": "tl", "timeset_duration": _over("time", {"t1": 2.0})}},
               _profiles(PLANT, ("fixed", _over("time", {"t1": 0.6, "t2": 0.5}), {"fee_above": 35.0})),
               _reserve(PLANT, {"up@w": 10.0}), steps=2, solves=solves)
    assert run.flow == pytest.approx({("x", "w"): 60.0})
    assert run.held == pytest.approx({"up@w": 10.0})
    assert run.cost[list(run.cost)[-1]] == pytest.approx(3150 + 3350)


def _fees(table: pd.DataFrame) -> dict[str, list[float]]:
    """``{"tier quantity": values}`` of a fee table of the plant with a fee above."""
    assert table.columns.get_level_values("side").unique().tolist() == ["above"]
    return {f"{column[-2]} {column[-1]}": table[column].tolist() for column in table.columns}


def test_the_fee_tables_tell_the_reserve_from_the_flow(tmp_path) -> None:
    """The ladder case above: 40 MW beyond the profile, the flow's 10 in the first tier (20 MW at 10), the reserve in the rest of
    it and in the second (at 40).  One more MW of reserve takes one of energy: its price is 50."""
    run = _Run(tmp_path, _system(50.0), _plant(),
               _profiles(PLANT, ("fixed", 0.6, {"fee_above": _ladder((10.0, 20.0), (40.0, INF))})), _reserve(PLANT, {"up@w": 30.0}))
    hour = {"1 deviation": 20, "1 cost": 200, "1 reserve_deviation": 10, "1 reserve_cost": 100,
            "2 deviation": 20, "2 cost": 800, "2 reserve_deviation": 20, "2 reserve_cost": 800}
    for name, hours in (("profile_fee_dt_eefstp", 1), ("profile_fee_d_eefstp", 8760)):
        table = _fees(run.table(name))
        assert {key: value for key, (value,) in table.items()} == pytest.approx({key: value * hours for key, value in hour.items()})
    assert run.table("reserve_prices_dt_ppg").to_numpy().ravel().tolist() == pytest.approx([50.0])


def test_reserve_alone_beyond_the_profile(tmp_path) -> None:
    """The flow keeps to its 60 MW and only the reserve goes beyond: the whole deviation is reserve, and its price is the fee."""
    run = _Run(tmp_path, _system(20.0), _plant(), _profiles(PLANT, ("fixed", 0.6, {"fee_above": 35.0})),
               _reserve(PLANT, {"up@w": 10.0}))
    table = _fees(run.table("profile_fee_dt_eefstp"))
    assert {key: value for key, (value,) in table.items()} == pytest.approx(
        {"1 deviation": 10.0, "1 cost": 350.0, "1 reserve_deviation": 10.0, "1 reserve_cost": 350.0})
    assert run.table("reserve_prices_dt_ppg").to_numpy().ravel().tolist() == pytest.approx([35.0])


def test_a_coarse_flow_beyond_the_mean_of_its_profile(tmp_path) -> None:
    """The nodes are balanced in steps of two hours: one flow at the mean of 0.6 and 0.4, 50 MW, and 10 MW of reserve.  All of the
    deviation is reserve in both hours, also where the profile is below the flow."""
    coarse = {("group", "coarse"): {"new_stepduration": 2.0}, ("group__node", ("coarse", "w")): {}, ("group__node", ("coarse", "x")): {}}
    run = _Run(tmp_path, _system(20.0), coarse, _plant(),
               _profiles(PLANT, ("fixed", _over("time", {"t1": 0.6, "t2": 0.4}), {"fee_above": 35.0})),
               _reserve(PLANT, {"up@w": 10.0}), steps=2)
    table = _fees(run.table("profile_fee_dt_eefstp"))
    assert table["1 deviation"] == pytest.approx([10.0, 10.0])
    assert table["1 reserve_deviation"] == pytest.approx([10.0, 10.0])


@pytest.mark.parametrize("fees, method, named", [
    ({}, "round_trip_simultaneous_allowed", ["up@w, up, plant, w", "down@x, down, plant, x"]),
    ({"fee_below": 35.0}, "discharge_only", ["up@w, up, store"])], ids=["plant", "one_way_storage"])
def test_a_link_that_can_offer_nothing_is_named(tmp_path, fees, method, named) -> None:
    """W-0113 names the links of the fixed plant at both of its nodes, and that of a storage that only discharges, at a fixed
    rate.  A fee, or a flow of the storage that is free to change, leaves something to offer.  A ``max_share`` of 0 is meant."""
    nothing = {("reserve__upDown__unit__node", ("down@w", "down", "plant", "w")): {"max_share": 0.0}}
    stored = {("profile", "ps"): {"profile": 0.3},
              ("storage__profile", ("store", "ps")): {"profile_method": "fixed", "profile_target": "discharge"}}
    with capture_coded() as got:
        _Run(tmp_path, _system(20.0), _plant(), _store(method), stored, _profiles(PLANT, ("fixed", 0.6, fees)),
             _reserve(PLANT, {"up@w": 10.0, "down@w": 10.0, "down@x": 10.0}), nothing, _reserve(STORE, {"up@w": 10.0}))
    assert sorted(got.names("W-0113")) == sorted(named)


def test_a_link_without_a_max_share_of_its_own_is_named_too(tmp_path) -> None:
    """The default ``max_share`` is 1, so a link without a value may hold reserve: W-0113 names it for a fixed unit, line and
    one-way storage, and they hold nothing.  The link with a 0 of its own is not named, nor that of the second unit."""
    zero = {("reserve__upDown__unit__node", ("down@w", "down", "plant", "w")): {"max_share": 0.0}}
    second = {("reserve__upDown__unit__node", ("up@w", "up", "second", "w")): {}}
    parts = [_reserve(flow, {"up@w": 10.0, **({"down@w": 10.0} if flow == PLANT else {})}, own_share=False)
             for flow in (PLANT, LINE, STORE)]
    with capture_coded() as got:
        run = _Run(tmp_path, _system(20.0), _plant(), _line("unidirectional"), _store("discharge_only"),
                   _profiles(PLANT, ("fixed", 0.6, {})),
                   {("connection__profile", ("line", "p0")): {"profile_method": "fixed"},
                    ("storage__profile", ("store", "p0")): {"profile_method": "fixed", "profile_target": "discharge"}},
                   *parts, zero, second)
    assert sorted(got.names("W-0113")) == ["up@w, up, line, w", "up@w, up, plant, w", "up@w, up, store"]
    held = utf8(run.last.solution.value("v_reserve")).filter(pl.col("value") > 1e-6)
    assert held.get_column("p").unique().to_list() == ["second"]


@pytest.mark.parametrize("parts, profiles, products, named", [
    (_chp(), [("fixed", 1.2, {}, "x")], ["up@w", "down@x"], ["up@w", "down@x"]),
    (_two_fuels(), [("fixed", 0.6, {}, "x"), ("fixed", 0.6, {}, "y")], ["up@w", "down@w"], ["up@w", "down@w"]),
    (_two_fuels(), [("fixed", 0.6, {}, "x")], ["up@w", "up@x"], ["up@x"]),
    (_chp(), [("fixed", 0.4, {}, "w"), ("fixed", 0.3, {}, "h")], ["up@x", "down@x"], ["up@x", "down@x"]),
    (_two_fuels(), [("fixed", 0.6, {}, "w")], ["up@w", "down@x"], ["up@w"]),
    ({**_chp(), ("unit__outputNode", ("plant", "h")): {"conversion_flow_coeff": 0.0}}, [("fixed", 1.2, {}, "x")], ["up@h", "up@w"], ["up@w"]),
    ({**_two_fuels(startup_method="linear"), ("unit__inputNode", ("plant", "y")): {
        "startup_input_method": "startup_only", "startup_energy": 1.0}}, [("fixed", 0.6, {}, "x")], ["up@w", "down@w"], ["up@w", "down@w"]),
    (_plant(), [("fixed", 0.6, {"fee_above": _over("period", {"p1": INF})}, "w")], ["up@w"], ["up@w"]),
    (_plant(), [("fixed", 0.6, {"fee_above": _ladder((INF, INF))}, "w")], ["up@w"], ["up@w"])],
    ids=["fuel", "both_fuels", "one_fuel", "both_outputs", "output_of_two_fuels", "output_without_fuel", "start_up_fuel", "fee_inf", "ladder_inf"])
def test_the_links_that_are_named_hold_nothing_and_the_others_do(tmp_path, parts, profiles, products, named) -> None:
    """W-0113 names just the links that the model leaves at 0: at an output when all the fuel is fixed, at a fuel when all outputs are.
    An output with a ``conversion_flow_coeff`` of 0 needs no fuel; a fuel for the start-ups only gives no output; a fee of inf is none."""
    with capture_coded() as got:
        run = _Run(tmp_path, _system(20.0), parts, _profiles(PLANT, *profiles), _reserve(PLANT, dict.fromkeys(products, 1000.0)))
    assert sorted(got.names("W-0113")) == sorted(f"{product}, {product.split('@')[0]}, plant, {product[-1]}" for product in named)
    assert {product for product, held in run.held.items() if held < 1e-5} == set(named)


@pytest.mark.parametrize("energy, fees, flow, cost", [
    (50.0, {"fee_above": 35.0}, 100.0, 100 * 50 + 40 * 35),
    (50.0, {"fee_above": _ladder((10.0, 20.0), (60.0, INF))}, 80.0, 120 * 50 + 20 * 10),
    (20.0, {"fee_below": 10.0}, 60.0, 140 * 20 + 60 * 25)], ids=["above", "ladder", "curtailment"])
def test_the_fee_of_a_profile_at_the_input_of_a_curve_unit(tmp_path, energy, fees, flow, cost) -> None:
    """A unit with one input and one output has one profile limit, on its output, whichever node the profile is at; so with a curve
    of several lines the fee goes with it (ignored before, since 4.8.0: 60 MW and 7,000 in the first case).  *upper_limit* 0.6 on
    100 MW.  Last case: running the plant costs 25, more than the 20 of the other unit but less than 20 + 10."""
    own = {("unit__outputNode", ("plant", "w")): {"other_operational_cost": 25.0 if "fee_below" in fees else 0.0}}
    run = _Run(tmp_path, _system(energy), _plant(**CURVE), own, _profiles(PLANT, ("upper_limit", 0.6, fees), node="x"))
    assert run.cost["s"] == pytest.approx(cost)
    assert run.flow[("plant", "w")] == pytest.approx(flow)
