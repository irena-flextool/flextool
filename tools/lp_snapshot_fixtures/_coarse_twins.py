"""``lp_snapshot`` fixture patches: the ``_coarse`` twin rows (``model/_coarse_flows``) of existing fixtures.

Each patch takes a fixture scenario (patched or plain) and puts every balance node of it into one group with
``new_stepduration`` 2 h over the solve's 1-h steps: every process whose balance nodes are all coarse is coarse, so
its arc-local rows become the averaged ``<family>_coarse`` rows, and a row whose members are all coarse (user
constraints, capacity margin, inertia, non-synchronous, DC power flow) follows the row rule.
"""
from __future__ import annotations

import base64
import json
from typing import Callable

from ._common import _chain, _overlay
from ._invest_reserve import (
    _patch_invest_limits,
    _patch_reserve_floors,
    _patch_reserve_storage_duration,
    _patch_stoch_na_reserve,
    _reserve,
)
from ._limits_fees import _patch_user_constraint_senses
from ._network_misc import (
    _patch_dc_n_1,
    _patch_conn_online_1var,
    _patch_conn_online_1var_mip,
    _patch_conn_reserve_exact,
    _patch_nonsync_internal_dc,
    _patch_piecewise_multi_line,
)
from ._ramp_aggregation import (
    _patch_ramp_chp_integer,
    _patch_ramp_chp_linear,
    _patch_ramp_reserve_online,
    _patch_uc_midhorizon_input,
)
from ._stochastic import _patch_negcap_indirect, _patch_profiles

#: The coarse step (h): two of the fixtures' 1-h steps.
STEP = 2.0


def _unpack(packed: list):
    return json.loads(base64.b64decode(packed[0]))


def _balance_nodes(data: dict, scenario: str) -> list[str]:
    """The nodes whose ``node_type`` is ``balance`` in *scenario* (the last alternative of its chain that sets it)."""
    rank = {alt: i for i, alt in enumerate(_chain(data, scenario))}
    seen: dict[str, tuple[int, str]] = {}
    for cls, ent, param, value, alt in data["parameter_values"]:
        if cls == "node" and param == "node_type" and alt in rank:
            if ent not in seen or rank[alt] > seen[ent][0]:
                seen[ent] = (rank[alt], _unpack(value))
    return sorted(n for n, (_r, kind) in seen.items() if kind == "balance")


def _coarsened(name: str, base: str, patch: "Callable[[dict], dict] | None" = None) -> Callable[[dict], dict]:
    """The patch ``name``: *base* (after *patch*, the fixture patch that registers scenario *base*, when given)
    with every balance node in group ``every_node`` at :data:`STEP`."""
    def apply(data: dict) -> dict:
        if patch is not None:
            data = patch(data)
        nodes = _balance_nodes(data, base)
        return _overlay(data, name=name, base=base,
                        entities=[["group", "every_node"]] + [["group__node", ["every_node", n]] for n in nodes],
                        values=[["group", "every_node", "new_stepduration", STEP]])
    apply.__name__ = f"_patch_{name}"
    apply.__doc__ = f"{base} with every balance node coarse ({STEP:g} h steps)."
    return apply


_T = "tests/fixtures/tests.json"


def _ramp_reserve_source(data: dict) -> dict:
    """ramp_reserve_online with e_boiler (a ramp on its input arc) also holding upward reserve ru at west (consume
    less): both directions of reserve on a ramped input arc."""
    ents, vals = _reserve("ru", "up", "electricity", [("unit", "e_boiler", "west")], penalty=5000.0,
                          reservation=40.0)
    return _overlay(_patch_ramp_reserve_online(data), name="ramp_reserve_source", base="ramp_reserve_online",
                    entities=ents, values=vals)


#: Coarse fixture name -> (fixture JSON, base scenario, the patch that registers it or None for a plain scenario).
COARSE_TWINS: dict[str, tuple[str, str, "Callable[[dict], dict] | None"]] = {
    "coarse_all": (_T, "all", None),
    "coarse_conn_online_1var": (_T, "conn_online_1var", _patch_conn_online_1var),
    "coarse_conn_online_1var_mip": (_T, "conn_online_1var_mip", _patch_conn_online_1var_mip),
    "coarse_conn_reserve_exact": (_T, "conn_reserve_exact", _patch_conn_reserve_exact),
    "coarse_piecewise_multi_line": (_T, "piecewise_multi_line", _patch_piecewise_multi_line),
    "coarse_negcap_indirect": (_T, "negcap_indirect", _patch_negcap_indirect),
    "coarse_ramp_chp_integer": (_T, "ramp_chp_integer", _patch_ramp_chp_integer),
    "coarse_ramp_chp_linear": (_T, "ramp_chp_linear", _patch_ramp_chp_linear),
    "coarse_reserve_floors": (_T, "reserve_floors", _patch_reserve_floors),
    "coarse_invest_limits": (_T, "invest_limits", _patch_invest_limits),
    "coarse_reserve_storage_duration": (_T, "reserve_storage_duration", _patch_reserve_storage_duration),
    "coarse_nonsync_internal_dc": (_T, "nonsync_internal_dc", _patch_nonsync_internal_dc),
    "coarse_user_constraint_senses": (_T, "user_constraint_senses", _patch_user_constraint_senses),
    "coarse_dc_opf": ("tests/fixtures/case14_dc_power_flow.json", "dc_opf_test", None),
    "coarse_dc_n_1": ("tests/fixtures/case14_dc_power_flow.json", "dc_n_1", _patch_dc_n_1),
    "coarse_profiles": (_T, "profiles", _patch_profiles),
    "coarse_ramp_reserve_online": (_T, "ramp_reserve_source", _ramp_reserve_source),
    "coarse_wind_battery_round_trip": (_T, "wind_battery_round_trip", None),
    "coarse_uc_midhorizon_input": ("tests/fixtures/stoch_two_period_midhorizon_nreal0.json", "uc_midhorizon_input",
                                   _patch_uc_midhorizon_input),
    "coarse_stoch_na_reserve": ("tests/fixtures/stochastics.json", "stoch_na_reserve", _patch_stoch_na_reserve),
}

COARSE_PATCHES: dict[str, Callable[[dict], dict]] = {
    name: _coarsened(name, base, patch) for name, (_json, base, patch) in COARSE_TWINS.items()}
