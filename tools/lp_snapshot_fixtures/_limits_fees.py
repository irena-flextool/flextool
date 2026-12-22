"""``lp_snapshot`` fixture patches: priced limits (compliance fees on profiles and user constraints), window limits,
user constraints per period, period total and window, and market-stage fixes.

Each patch is a ``tests.json`` scenario with an override alternative; the values follow the model tests that pin
the families (``tests/model/test_profile_fees.py``, ``test_window_limits.py``, ``test_user_constraint_fees.py``,
``tests/engine/test_user_constraint_period_total.py``).  The corpus asks only that every row family is built and the
chain solves; the tests derive the values.
"""
from __future__ import annotations

from ._common import _overlay
from ._invest_reserve import _reserve

#: init / west / coal / wind / must_run_system: west 300 MW in every hour, coal_plant 500 MW, wind_plant 1000 MW.
_MUST_RUN = ["init", "west", "coal", "wind", "must_run_system"]
_WIND = ["wind_plant", "west", "wind_profile"]
_BASELOAD = ["baseload_plant", "west", "must_run_share"]


def _ladder(*tiers: tuple[str, float, float | None]) -> dict:
    """A fee ladder ``tier -> {price, quantity}`` (quantity None: unlimited)."""
    return {"index_type": "str", "index_name": "tier", "data": [
        [name, {"type": "map", "index_type": "str",
                "data": [["price", price]] + ([["quantity", qty]] if qty is not None else [])}]
        for name, price, qty in tiers]}


def _storage_profiles(sides: dict[str, tuple[str, dict]]) -> tuple[list, list]:
    """Profiles on the storage ``battery``: ``{profile: (profile_method, {fee_side: value})}``."""
    entities, values = [], [
        ["storage", "battery", "storage_binding_method", "bind_forward_only"],
        ["storage", "battery", "storage_solve_horizon_method", "free"],
        ["connection", "battery_inverter", "existing", 0.0],
        ["node", "battery", "inflow", 1.0]]
    for profile, (method, fees) in sides.items():
        link = ["battery", profile]
        entities += [["profile", profile], ["storage__profile", link]]
        values += [["profile", profile, "profile", 0.5], ["storage__profile", link, "profile_method", method]]
        values += [["storage__profile", link, f"fee_{side}", fee] for side, fee in fees.items()]
    return entities, values


def _patch_profile_fees_hard(data: dict) -> dict:
    """The deviation rows of a priced free side with the other side hard: wind_plant's curtailment (upper_limit) as
    a two-tier ladder, baseload_plant's excess over its lower_limit as a ladder; the battery's state above an
    upper_limit rule curve priced below, and above a lower_limit floor priced above."""
    ents, vals = _storage_profiles({
        "rule_cap": ("upper_limit", {"below": 2.0}), "rule_floor": ("lower_limit", {"above": 1.0})})
    return _overlay(data, name="profile_fees_hard", base=_MUST_RUN + ["must_run_profile", "battery"], entities=ents,
                    values=vals + [
                        ["unit__node__profile", _WIND, "fee_below", _ladder(("free", 0.0, 100.0), ("paid", 5.0, None))],
                        ["unit__node__profile", _BASELOAD, "fee_above", _ladder(("t1", 1.0, 50.0), ("t2", 9.0, None))]])


def _patch_profile_fees_soft(data: dict) -> dict:
    """Soft rows: both sides priced on wind_plant's upper_limit and baseload_plant's lower_limit, and a ``none``
    rule curve on the battery's state with both fees (tests/model/test_profile_fees.py, the rule curve)."""
    ents, vals = _storage_profiles({"rule_curve": ("none", {"below": 2.0, "above": 1.0})})
    return _overlay(data, name="profile_fees_soft", base=_MUST_RUN + ["must_run_profile", "battery"], entities=ents,
                    values=vals + [
                        ["unit__node__profile", _WIND, "fee_below", 5.0],
                        ["unit__node__profile", _WIND, "fee_above", 3.0],
                        ["unit__node__profile", _BASELOAD, "fee_above", 60.0],
                        ["unit__node__profile", _BASELOAD, "fee_below", 10.0]])


#: coal_plant_floor (greater_than 150 MW on coal_plant's output in every step) on top of _MUST_RUN.
_FLOOR = _MUST_RUN + ["must_run_constraint_one"]
_COAL = ["coal_plant", "west"]
_WIND_OUT = ["wind_plant", "west"]
_YEAR = 8760.0


def _constraint(name: str, sense: str, constant: float, **params) -> list:
    return ([["constraint", name, "sense", sense], ["constraint", name, "constant", constant]]
            + [["constraint", name, k, v] for k, v in params.items()])


def _coeffs(names: list[str]) -> dict:
    return {"index_type": "str", "index_name": "constraint", "data": [[n, 1.0] for n in names]}


def _patch_user_constraint_senses(data: dict) -> dict:
    """User constraints on coal_plant's output (coal_plant_floor keeps it at 150 MW or more) in every sense and
    period method, hard and priced, and window limits on a flow group of it; wind_plant's output over the period is
    fixed: per step (le_step at most 450 MW; le_fee 400 with fee_below, ge_fee 100 with fee_above: the free side
    priced), per period total (MWh a year: ge_total, le_total, their priced twins, eq_total on wind), per 24 h window
    (eq_window 200 MW on average, ge_window, le_window) and the flow group fg_coal between 160 and 400 MW on average
    per 24 h (tests/model/test_window_limits.py, test_user_constraint_fees.py)."""
    coal = ["coal_plant_floor", "le_step", "le_fee", "ge_fee", "ge_total", "le_total", "ge_total_fee",
            "le_total_fee", "eq_window", "ge_window", "le_window"]
    constraints = (
        _constraint("le_step", "less_than", 450.0)
        + _constraint("le_fee", "less_than", 400.0, fee_below=5.0)
        + _constraint("ge_fee", "greater_than", 100.0, fee_above=1.0)
        + _constraint("eq_total", "equal", 100.0 * _YEAR, constraint_period_method="period_total")
        + _constraint("ge_total", "greater_than", 100.0 * _YEAR, constraint_period_method="period_total")
        + _constraint("le_total", "less_than", 450.0 * _YEAR, constraint_period_method="period_total")
        + _constraint("ge_total_fee", "greater_than", 100.0 * _YEAR, constraint_period_method="period_total",
                      fee_above=0.1)
        + _constraint("le_total_fee", "less_than", 450.0 * _YEAR, constraint_period_method="period_total",
                      fee_below=0.1)
        + _constraint("eq_window", "equal", 200.0 * 24, constraint_period_method="window_total",
                      constraint_window=24.0)
        + _constraint("ge_window", "greater_than", 150.0 * 24, constraint_period_method="window_total",
                      constraint_window=24.0)
        + _constraint("le_window", "less_than", 450.0 * 24, constraint_period_method="window_total",
                      constraint_window=24.0))
    names = sorted({row[1] for row in constraints} - {"coal_plant_floor"})
    return _overlay(data, name="user_constraint_senses", base=_FLOOR,
                    entities=[["constraint", n] for n in names] + [
                        ["flowGroup", "fg_coal"], ["flowGroup__unit__node", ["fg_coal", "coal_plant", "west"]]],
                    values=constraints + [
                        ["unit__outputNode", _COAL, "constraint_flow_coeff", _coeffs(coal)],
                        ["unit__outputNode", _WIND_OUT, "constraint_flow_coeff", _coeffs(["eq_total"])],
                        ["flowGroup", "fg_coal", "max_window_flow", 400.0],
                        ["flowGroup", "fg_coal", "min_window_flow", 160.0],
                        ["flowGroup", "fg_coal", "flow_window", 24.0]])


def _patch_user_constraint_capacity_fees(data: dict) -> dict:
    """Constraints on wind_plant's capacity in service alone (one row per period) in multi_year_wind_growth_cap:
    cap_ge (greater_than 0), and the free side priced: cap_ge_fee (greater_than 0, fee_above), cap_le_fee
    (less_than 100 000 MW, fee_below)."""
    constraints = (_constraint("cap_ge", "greater_than", 0.0)
                   + _constraint("cap_ge_fee", "greater_than", 0.0, fee_above=0.001)
                   + _constraint("cap_le_fee", "less_than", 1.0e5, fee_below=0.001))
    names = ["cap_ge", "cap_ge_fee", "cap_le_fee"]
    return _overlay(data, name="user_constraint_capacity_fees", base="multi_year_wind_growth_cap",
                    entities=[["constraint", n] for n in names],
                    values=constraints + [["unit", "wind_plant", "constraint_capacity_coeff", _coeffs(names)]])


def _patch_market_fixes(data: dict) -> dict:
    """A market design over tests.json's 48 h: day-ahead ``da`` (24 h rolls) fixes the flows, the units online
    (linear) and the upward reserve award of group ``thermal`` = {coal_plant}, the only provider of reserve ``ru``
    on ``electricity``; real time ``rt`` (12 h rolls) holds them (flow_fix_eq, online_fix_eq_linear, reserve_fix_eq;
    tests/engine/test_market_fixes.py, test_market_reserve.py)."""
    ents, vals = _reserve("ru", "up", "electricity", [("unit", "coal_plant", "west")], reservation=40.0)
    timed = [["period_timeset", {"index_type": "str", "index_name": "period", "data": [["p2020", "2day"]]}],
             ["realized_periods", {"type": "array", "value_type": "str", "data": ["p2020"]}]]
    fixes = {"index_type": "str", "index_name": "decision_type",
             "data": [["flow", "thermal"], ["online", "thermal"], ["reserve", "thermal"]]}
    solves = {"mkt": timed + [["solve_mode", "market_design"],
                              ["market_stages", {"type": "array", "value_type": "str", "data": ["da", "rt"]}]],
              "da": timed + [["rolling_solve_jump", 24.0], ["rolling_solve_horizon", 24.0], ["fixes", fixes]],
              "rt": timed + [["rolling_solve_jump", 12.0], ["rolling_solve_horizon", 12.0]]}
    return _overlay(data, name="market_fixes", base=["init", "west", "coal"],
                    entities=ents + [["group", "thermal"], ["group__unit", ["thermal", "coal_plant"]]]
                    + [["solve", s] for s in solves],
                    values=vals + [["solve", s, p, v] for s, params in solves.items() for p, v in params]
                    + [["model", "flexTool", "solves", {"type": "array", "value_type": "str", "data": ["mkt"]}],
                       ["unit", "coal_plant", "startup_method", "linear"], ["unit", "coal_plant", "min_load", 0.2],
                       ["unit", "coal_plant", "startup_cost", 10.0]])
