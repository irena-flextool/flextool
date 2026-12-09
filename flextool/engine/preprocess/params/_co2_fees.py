"""Compliance fees on the CO2 caps (priced limits): ``group.fee_above_co2_max_period`` / ``fee_above_co2_max_total``.

Each is read with :func:`params._fees.fee_from_source` (a constant is a one-tier ladder; no time series: the rows
are per period, or one over all periods):

    p_co2_fee_above_max_period[g, d, tier]            CUR/tCO2
    p_co2_fee_above_max_period_quantity[g, d, tier]   tCO2/a of the part of the period reached, inf = unlimited
    p_co2_fee_above_max_total[g, tier]                CUR/tCO2 (a constant or a tier ladder: the same in every period)
    p_co2_fee_above_max_total_quantity[g, tier]       tCO2 over the horizon, inf = unlimited

None without a fee.  The caps' above side is hard, so a fee of 0 on an unlimited tier makes the cap free there:
warning W-0656.  A fee on a group without the matching cap prices nothing (``model/core/_co2``).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polar_high import Param

from flextool.engine.preprocess.params._fees import TIER, fee_from_source, free_tier_keys

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

#: ``parameter -> FlexData field`` of the CO2-cap fees (the quantity field adds ``_quantity``).
CO2_FEE_FIELDS: dict[str, str] = {
    "fee_above_co2_max_period": "p_co2_fee_above_max_period",
    "fee_above_co2_max_total": "p_co2_fee_above_max_total",
}


def _without_period(param: Param) -> Param:
    """``param`` (g, d, tier) as (g, tier): a total fee is a constant or a ladder, the same in every period."""
    frame = param.frame.collect() if isinstance(param.frame, pl.LazyFrame) else param.frame
    frame = frame.sort("d").unique(subset=["g", TIER], keep="first", maintain_order=True)
    return Param(("g", TIER), frame.select("g", TIER, "value").sort("g", TIER))


def apply_co2_fees(source: "InputSource", flex_data: object, dt: "pl.DataFrame | None") -> None:
    """The fee fields of the CO2 caps (module docstring) on ``flex_data``."""
    free: list[tuple[str, str]] = []
    for name, field in CO2_FEE_FIELDS.items():
        fee = fee_from_source(source, "group", name, "g", dt, allow_time=False)
        if fee is not None:
            free += [(g, name) for g in free_tier_keys(fee, ["g"]).get_column("g").to_list()]
            if name.endswith("_total"):
                fee = (_without_period(fee[0]), _without_period(fee[1]))
        setattr(flex_data, field, None if fee is None else fee[0])
        setattr(flex_data, f"{field}_quantity", None if fee is None else fee[1])
    if free:
        from flextool import run_warnings
        run_warnings.warn_grouped("W-0656", sorted({g for g, _name in free}), per_run=True,
                                  details={g: f"{name} 0" for g, name in free})
