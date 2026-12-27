"""``lp_snapshot`` fixture patches: built-in storages with a max holding time, a balance window or tied invest /
retire / extension decisions (``tests/model/test_storage_holding.py``, ``test_storage_balance_window.py``,
``test_round_trip_storage.py``).

The corpus asks only that every row family is built and the chain solves; the tests derive the values.
"""
from __future__ import annotations

from ._coarse_storage import _rp_stoch
from ._common import _overlay, _pmap

#: init / west / coal: west's demand, coal_plant 500 MW (one 48 h dispatch solve of 1-h steps).
_COAL = ["init", "west", "coal"]
#: tests.json's single solve over p2020 ... p2035 with coal and wind investments, without the battery's.
_MULTI_PERIOD = ["init", "west", "wind", "coal", "coal_invest", "battery", "5weeks", "invest_solveSequence_5weeks",
                 "invest_allYears_5weeks"]


def _builtin(name: str, node: str, **params) -> tuple[list, list]:
    """A built-in ``round_trip_combined_limit`` storage *name* on *node*."""
    raw = {"storage_method": "round_trip_combined_limit", **params}
    return ([["storage", name], ["storage__node", [name, node]]],
            [["storage", name, k, v] for k, v in raw.items()])


def _group(name: str, members: list[str], **params) -> tuple[list, list]:
    return ([["group", name]] + [["group__storage", [name, m]] for m in members],
            [["group", name, k, v] for k, v in params.items()])


def _merge(*parts: tuple[list, list]) -> tuple[list, list]:
    return [e for p in parts for e in p[0]], [v for p in parts for v in p[1]]


def _patch_storage_holding_windows(data: dict) -> dict:
    """Four lossless shifting storages on west and two with a 24 h balance window: H1 has its own max holding time
    (advance 2 h, delay 3 h, baseline half full), H2 and H3 share one through group gh (advance 1 h, delay 4 h);
    W1 returns to its start every 24 h, W2 and W3 together through group gw."""
    holding = dict(efficiency=1.0, number_of_existing_storages=1.0, unit_size_energy=100.0, unit_size_flow=30.0,
                   storage_binding_method="bind_forward_only", storage_start_end_method="fix_nothing",
                   storage_state_reference_value=0.5)
    window = dict(efficiency=0.81, number_of_existing_storages=1.0, unit_size_energy=100.0, unit_size_flow=22.5,
                  storage_binding_method="bind_forward_only", storage_start_end_method="fix_start",
                  storage_state_start=0.0)
    ents, vals = _merge(
        _builtin("H1", "west", storage_max_advance_time=2.0, storage_max_delay_time=3.0, **holding),
        _builtin("H2", "west", **holding), _builtin("H3", "west", **holding),
        _group("gh", ["H2", "H3"], storage_max_advance_time=1.0, storage_max_delay_time=4.0),
        _builtin("W1", "west", storage_balance_window=24.0, **window),
        _builtin("W2", "west", **window), _builtin("W3", "west", **window),
        _group("gw", ["W2", "W3"], storage_balance_window=24.0))
    return _overlay(data, name="storage_holding_windows", base=_COAL, entities=ents, values=vals)


def _patch_storage_ties(data: dict) -> dict:
    """Tied built-in storages on west (only invest_cost_energy: one storage unit is one energy and one flow unit)
    in the single solve over p2020 ... p2035: T_built invests 100 MWh in p2020 and retires that cohort in p2030
    (pinned), T_old's existing unit may retire, T_ext's existing unit (lifetime 10) may be extended by 10 years
    (tests/model/test_round_trip_storage.py, the multi-period ties)."""
    common = dict(unit_size_energy=100.0, unit_size_flow=50.0, invest_cost_energy=1.0,
                  lifetime_method="reinvest_choice")
    periods = ["p2020", "p2025", "p2030", "p2035"]

    def pinned(period: str) -> dict:
        return _pmap({d: 100.0 if d == period else 0.0 for d in periods})

    ents, vals = _merge(
        _builtin("T_built", "west", invest_method="invest_retire_period", lifetime_technical=20.0,
                 invest_min_period=pinned("p2020"), invest_max_period=pinned("p2020"),
                 retire_min_period=pinned("p2030"), retire_max_period=pinned("p2030"), **common),
        _builtin("T_old", "west", invest_method="invest_retire_no_limit", number_of_existing_storages=1.0,
                 lifetime_technical=20.0, **common),
        _builtin("T_ext", "west", number_of_existing_storages=1.0, lifetime_technical=10.0,
                 life_extension_years=10.0, life_extension_cost=0.001, **common))
    return _overlay(data, name="storage_ties", base=_MULTI_PERIOD, entities=ents, values=vals)


def _patch_storage_loss_changing_capacity(data: dict) -> dict:
    """Storages with a self_discharge_loss on west whose capacity changes in the single solve over p2020 ... p2035: L_start
    (fix_start 0.5) and L_hold (max holding time 2 h, baseline half full) each build 200 MWh in p2020 and retire 100 of
    them in p2030; L_ext (max holding time 2 h) may extend the life of its existing 100 MWh in p2030.  The start energy of the retired and
    of the extended capacity stands in one step only (tests/model/test_storage_loss_changing_capacity.py)."""
    common = dict(unit_size_energy=100.0, unit_size_flow=50.0, invest_cost_energy=1.0, self_discharge_loss=0.01,
                  storage_binding_method="bind_forward_only", lifetime_method="reinvest_choice")
    holding = dict(storage_state_reference_value=0.5, storage_max_advance_time=2.0, storage_max_delay_time=2.0)
    periods = ["p2020", "p2025", "p2030", "p2035"]

    def pinned(period: str, mwh: float) -> dict:
        return _pmap({d: mwh if d == period else 0.0 for d in periods})

    built = dict(invest_method="invest_retire_period", lifetime_technical=20.0,
                 invest_min_period=pinned("p2020", 200.0), invest_max_period=pinned("p2020", 200.0),
                 retire_min_period=pinned("p2030", 100.0), retire_max_period=pinned("p2030", 100.0))
    ents, vals = _merge(
        _builtin("L_start", "west", storage_start_end_method="fix_start", storage_state_start=0.5, **built, **common),
        _builtin("L_hold", "west", **built, **holding, **common),
        _builtin("L_ext", "west", number_of_existing_storages=1.0, lifetime_technical=10.0, life_extension_years=10.0,
                 life_extension_cost=0.001, **holding, **common))
    return _overlay(data, name="storage_loss_changing_capacity", base=_MULTI_PERIOD, entities=ents, values=vals)


_FO_B = "bind_forward_only_blended_weights"


def _patch_rp_chain_ends(data: dict) -> dict:
    """The representative-period chain ends of lh2_three_region_rp_invest's forward chains
    (tests/engine/test_rp_storage_chain_ends.py): lh2_A a free start (within the capacity, the end at least the
    start), lh2_B fix_start_end 0.5 / 0.25, lh2_C its start and end from the reference value 0.5."""
    return _overlay(data, name="rp_chain_ends", base="lh2_three_region_rp_invest", values=[
        ["storage", "lh2_A", "storage_binding_method", _FO_B], ["storage", "lh2_A", "storage_start_end_method", "fix_nothing"],
        ["storage", "lh2_B", "storage_binding_method", _FO_B],
        ["storage", "lh2_B", "storage_start_end_method", "fix_start_end"], ["storage", "lh2_B", "storage_state_end", 0.25],
        ["storage", "lh2_C", "storage_binding_method", _FO_B], ["storage", "lh2_C", "storage_start_end_method", "fix_nothing"],
        ["storage", "lh2_C", "storage_solve_horizon_method", "use_reference_value"],
        ["storage", "lh2_C", "storage_state_reference_value", 0.5]])


def _patch_rp_stoch_free_start(data: dict) -> dict:
    """rp_stoch_first_period with the three lh2 chains starting free (fix_nothing): each forecast's chain start is
    a decision, tied over the forecasts."""
    data = _rp_stoch(data, "rp_stoch_fan", "y2030", "t0001")
    return _overlay(data, name="rp_stoch_free_start", base="rp_stoch_fan",
                    values=[["storage", n, "storage_start_end_method", "fix_nothing"] for n in ("lh2_A", "lh2_B", "lh2_C")])


def _patch_rp_sequence(data: dict) -> dict:
    """lh2_three_region_rp_invest split into two representative-period solves, ``seq_1`` over y2030 and ``seq_2``
    over y2040, the lh2 chains forward and starting free: seq_1's chains start free within the capacity and end at
    least at their start; seq_2's start from the level carried over (rp_inter_period_start_carry) and end at least
    at the level the model started them from (rp_inter_period_start_match)."""
    def solve(period: str) -> list:
        one = {"type": "array", "value_type": "str", "data": [period]}
        return [["period_timeset", _pmap({period: f"rp_{period}__lh2_three_region_rp_invest"})],
                ["realized_periods", one], ["invest_periods", one], ["realized_invest_periods", one],
                ["years_represented", _pmap({period: 10.0})], ["solve_mode", "single_solve"]]
    solves = {"seq_1": solve("y2030"), "seq_2": solve("y2040")}
    return _overlay(data, name="rp_sequence", base="lh2_three_region_rp_invest",
                    entities=[["solve", s] for s in solves],
                    values=[["solve", s, k, v] for s, rows in solves.items() for k, v in rows]
                    + [["model", "flexTool", "solves", {"type": "array", "value_type": "str", "data": list(solves)}]]
                    + [row for n in ("lh2_A", "lh2_B", "lh2_C")
                       for row in (["storage", n, "storage_binding_method", _FO_B],
                                   ["storage", n, "storage_start_end_method", "fix_nothing"])])


def _patch_storage_profile_reserve(data: dict) -> dict:
    """wind_battery_round_trip's built-in battery holding up and down reserve on electricity with a discharge
    profile (upper_limit 0.5) and a charge profile (lower_limit 0.1): the profile rows of a storage connection that
    holds reserve at its node."""
    ents, vals = [], []
    for r, ud in (("rsu", "up"), ("rsd", "down")):
        grp, link = [r, ud, "electricity"], [r, ud, "battery_built_in"]
        ents += [["upDown", ud], ["reserve", r], ["reserve__upDown__group", grp], ["reserve__upDown__storage", link]]
        vals += [["reserve__upDown__group", grp, "reserve_method", "timeseries_only"],
                 ["reserve__upDown__group", grp, "reservation", 20.0],
                 ["reserve__upDown__group", grp, "penalty_reserve", 1000.0],
                 ["reserve__upDown__storage", link, "max_share", 1.0],
                 ["reserve__upDown__storage", link, "reliability", 1.0]]
    for profile, target, method, level in (("dis_cap", "discharge", "upper_limit", 0.5),
                                           ("chg_floor", "charge", "lower_limit", 0.1)):
        link = ["battery_built_in", profile]
        ents += [["profile", profile], ["storage__profile", link]]
        vals += [["profile", profile, "profile", level], ["storage__profile", link, "profile_target", target],
                 ["storage__profile", link, "profile_method", method]]
    return _overlay(data, name="storage_profile_reserve", base="wind_battery_round_trip", entities=ents, values=vals)


def _patch_roll_free_start(data: dict) -> dict:
    """The rolling fullYear dispatch (horizon 36 h, jump 24 h) with the battery forward and starting free: the roll
    that reaches the end of the model ends it at least at the level the first roll chose
    (storage_state_roll_match)."""
    return _overlay(data, name="roll_free_start",
                    base=["init", "west", "battery", "wind", "coal", "fullYear", "dispatch_fullYear_roll"],
                    values=[["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 36.0],
                            ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 24.0],
                            ["storage", "battery", "storage_binding_method", "bind_forward_only"],
                            ["storage", "battery", "storage_solve_horizon_method", "free"],
                            ["storage", "battery", "storage_start_end_method", "fix_nothing"]])

