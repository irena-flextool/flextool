"""``lp_snapshot`` fixture patches: built-in storages with a max holding time, a balance window or tied invest /
retire / extension decisions (``tests/model/test_storage_holding.py``, ``test_storage_balance_window.py``,
``test_round_trip_storage.py``).

The corpus asks only that every row family is built and the chain solves; the tests derive the values.
"""
from __future__ import annotations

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
