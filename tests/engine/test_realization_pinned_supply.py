"""The supply bound of ``check_pinned_realization_feasible`` follows the LP: availability derates the built
capacity (maxFlow: v_flow ≤ κ · availability · existing).

Hand-built data: node ``elec`` with ``penalty_method = off`` fed only by unit ``u``, 4 units of 125 MW (existing 4
units), availability 0.75, one 1-h step: the unit can give 0.75 · 4 · 125 = 375 MWh.  (A realization solve pins no
units online since data version 88: the bound is the built capacity.)
"""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl
import pytest
from polar_high import Param

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.solve._realization import check_pinned_realization_feasible


def _data(need: float) -> SimpleNamespace:
    one = {"d": ["p"], "t": ["t1"]}
    return SimpleNamespace(
        nodeBalance_penalty_off=pl.DataFrame({"n": ["elec"]}),
        flow_to_n=pl.DataFrame({"p": ["u"], "source": ["fuel"], "sink": ["elec"], "n": ["elec"]}),
        flow_from_n=None,
        p_inflow=Param(("n", "d", "t"), pl.DataFrame({"n": ["elec"], **one, "value": [-need]})),
        nodeState=None, nodeStateBlock=None, nodeCoarse=None,
        process_unit=pl.DataFrame({"p": ["u"]}),
        process_source_sink_uncapped=None,
        dt=pl.DataFrame(one),
        p_unitsize=Param(("p",), pl.DataFrame({"p": ["u"], "value": [125.0]})),
        p_process_availability=Param(("p",), pl.DataFrame({"p": ["u"], "value": [0.75]})),
        p_step_duration=Param(("d", "t"), pl.DataFrame({**one, "value": [1.0]})),
        p_process_sink_max_share_of_capacity=None,
        p_arc_max_cap_coef=None,
        p_flow_upper_existing=Param(("p", "source", "sink", "d"), pl.DataFrame(
            {"p": ["u"], "source": ["fuel"], "sink": ["elec"], "d": ["p"], "value": [4.0]})),
        p_profile_value=None, process_profile_upper=None, process_profile_fixed=None,
    )


def test_the_derated_built_capacity_bounds_the_supply() -> None:
    check_pinned_realization_feasible(_data(375.0), "rlz")
    with pytest.raises(FlexToolConfigError, match=r"cannot balance node 'elec'.*at most 375 MWh"):
        check_pinned_realization_feasible(_data(376.0), "rlz")
