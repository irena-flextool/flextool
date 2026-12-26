"""``group.co2_method`` values per CO2 term: the price, the annual cap and the cumulative cap.

A group gets every term its method names (``price_annual`` → price and annual cap, ``price_annual_cumulative`` →
all three, ``none`` → none).  Shared by the solve_data CSV producer (``emit/_leaf_sets.derive_group_co2``),
the DB projection (``params/_projection.group_co2_max_annual``) and the input check
(``input_derivation/_validators.validate_group_limit_flags``) so all three read a method the same way.
"""
from __future__ import annotations

CO2_PRICE_METHODS: frozenset[str] = frozenset((
    "price", "price_annual", "price_cumulative", "price_annual_cumulative",
))
CO2_MAX_ANNUAL_METHODS: frozenset[str] = frozenset((
    "annual", "price_annual", "annual_cumulative", "price_annual_cumulative",
))
CO2_MAX_CUMULATIVE_METHODS: frozenset[str] = frozenset((
    "cumulative", "price_cumulative", "annual_cumulative", "price_annual_cumulative",
))
