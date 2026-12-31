"""Commodity ladder input-derivation — cumulative + annual tabular emission.

Two ladder writers:

* :func:`derive_commodity_ladder_cumulative`
* :func:`derive_commodity_ladder_annual`

Both emit one canonical frame to the :class:`FlexDataProvider`:

* ``input/commodity_ladder_cumulative``  ``(commodity, period, tier, price, quantity)``
* ``input/commodity_ladder_annual``      ``(commodity, period, tier, price, quantity)``

Both ladders take a 2d Spine map (``tier -> {price, quantity}``) or a 3d one (``period -> tier -> {price,
quantity}``), told apart by their depth.  The period of a 2d cumulative ladder is null: its quantity is one total over
the periods of the run, which only the run knows.  The annual derivation expands a 2d
map across the model period list (:func:`_model_periods`).

Tier labels are kept as written (text: ``01``, ``1`` and ``a`` are three tiers).  A tier without a price gets a
null price here; the engine's ladder reader (``_direct._commodity_co2._ladder_split``) reports it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.engine.input._timeline_rules import solve_period_timesets
from flextool.input_data import MapValue
from flextool.input_derivation._validators._time_facts import rows

if TYPE_CHECKING:
    from collections.abc import Iterator

    from flextool.input_data import InputData
    from flextool.input_derivation._validators import TimeFacts


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tier_sort_key(t: str) -> tuple[int, str]:
    """Stable sort by integer tier when possible, else by string."""
    try:
        return (0, f"{int(t):020d}")
    except ValueError:
        return (1, t)


def tier_label_read_differently_before(label: str) -> bool:
    """Whether a tier label was read as another tier before labels were kept as written: earlier releases
    read a label as a whole number (``01`` became ``1``) and dropped labels that were not whole numbers."""
    try:
        return str(int(label)) != label
    except ValueError:
        return True


def _notice_relabelled_tiers(commodity: str, labels) -> None:
    if any(tier_label_read_differently_before(str(t)) for t in labels):
        from flextool.engine import _behaviour_changes
        _behaviour_changes.notice("ladder_tier_labels_as_written", "commodities", [commodity])


def _quantity_sentinel(quantity: str) -> str:
    """Convert user-facing infinite quantities into the 1e30 sentinel
    interpreted as the unbounded tail tier
    (see ``ladder_tier_cap_infinite_cum`` / ``_ann``).
    """
    try:
        q_float = float(quantity)
    except ValueError:
        q_float = float("inf")
    if q_float == float("inf") or q_float >= 1e30:
        return "1e30"
    return quantity


#: How a price ladder is given (the end of the error of a ladder that cannot be read).
_LADDER_SHAPE = "Give the ladder as a map tier → {price, quantity} or period → tier → {price, quantity}."


def _unreadable_ladder(commodity: str, what: str) -> FlexToolConfigError:
    """The error of a price ladder that cannot be read as written."""
    return FlexToolConfigError(f"The price ladder of commodity '{commodity}' cannot be read: {what}.  {_LADDER_SHAPE}")


def _leaf_rows(value: MapValue) -> "list[tuple]":
    """``(key, ..., leaf)`` of each leaf of a map, in its order; an empty map in it has none."""
    return [(key, *row) for key, under in zip(value.indexes, value.values)
            for row in (_leaf_rows(under) if isinstance(under, MapValue) else ((under,),))]


def _ladders(data: InputData, parameter: str) -> "Iterator[tuple[str, dict[tuple[str | None, str], dict[str, str]]]]":
    """``(commodity, {(period, tier): {"price" | "quantity": value}})`` of each value of the ladder *parameter*, the
    periods in the order of the map and the tiers of each sorted; the period is None for a ladder without a period level.
    An empty map, the whole ladder's or one inside it, holds no tier.  A value that is no ladder map stops the run (the
    check of the value types has told of it already, and of a map whose branches differ in depth)."""
    table = data.values("commodity", parameter)
    for ((commodity,), _, value), kind in zip(rows(table), filter(None, table.types)):
        if not isinstance(value, MapValue):
            raise _unreadable_ladder(commodity, f"{parameter} is a {kind}, not a nested map")
        leaves = _leaf_rows(value)
        # The row length is the depth: [tier, facet, value] (2d) or [period, tier, facet, value] (3d).
        if leaves and len(leaves[0]) < 3:
            raise _unreadable_ladder(commodity, f"{parameter} is a {len(leaves[0]) - 1}-level map")
        tiers: dict[tuple[str | None, str], dict[str, str]] = {}
        for *period, tier, facet, leaf in leaves:
            tiers.setdefault((str(period[0]) if period else None, str(tier)), {})[str(facet)] = str(leaf)
        _notice_relabelled_tiers(commodity, {tier for _period, tier in tiers})
        rank = {period: k for k, period in enumerate(dict.fromkeys(period for period, _tier in tiers))}
        yield commodity, dict(sorted(tiers.items(), key=lambda kv: (rank[kv[0][0]], _tier_sort_key(kv[0][1]))))


def _put_ladder(provider, key: str, rows: "list[tuple[str, str | None, str, dict[str, str]]]") -> None:
    """The Provider frame *key* ``(commodity, period, tier, price, quantity)``, all Utf8, of *rows* ``(commodity,
    period, tier, facets)``: a tier without a quantity is unlimited."""
    provider.put(key, pl.DataFrame(
        [(c, d, i, facets.get("price"), _quantity_sentinel(facets.get("quantity", "inf"))) for c, d, i, facets in rows],
        schema=dict.fromkeys(("commodity", "period", "tier", "price", "quantity"), pl.Utf8), orient="row"))


def _model_periods(data: InputData, facts: TimeFacts, provider) -> tuple[list[str], bool]:
    """The model's periods, over which a ``price_ladder_annual`` without a period level is spread, and whether they came
    only from the solves without a ``period_timeset``.

    ``model.periods_available`` (the Provider's ``input/periods_available``) when it names any; else the periods of
    ``solve.period_timeset``, and for a solve without one those that the engine takes for it, from its invest and realized
    periods (Rules 1 and 5b, :func:`solve_period_timesets`)."""
    if provider.has("input/periods_available"):
        available = provider.get("input/periods_available").get_column("period_from_model").to_list()
        periods = list(dict.fromkeys(period.strip() for period in available if period.strip()))
        if periods:
            return periods, False
    authored = [str(period) for _, _, value in rows(data.values("solve", "period_timeset")) if isinstance(value, MapValue)
                for period in value.indexes]
    structure = facts.structure
    ruled = [period for solve in structure.solves if solve not in structure.period_timeset
             for period, _timeset in solve_period_timesets(solve, structure) or []]
    periods = [period for period in dict.fromkeys(authored + ruled) if period]
    return periods, bool(periods) and not any(authored)


# ---------------------------------------------------------------------------
# commodity_ladder_cumulative
# ---------------------------------------------------------------------------


def derive_commodity_ladder_cumulative(data: InputData, provider) -> None:
    """Run the cumulative-ladder derivation: ``commodity.price_ladder_cumulative`` as the Provider frame
    ``input/commodity_ladder_cumulative`` ``(commodity, period, tier, price, quantity)``, the period null for a ladder
    without a period level.  The ``price_method`` filter happens through the ``commodity_with_ladder_cumulative``
    set.
    """
    _put_ladder(provider, "input/commodity_ladder_cumulative", [
        (commodity, period, tier, facets) for commodity, tiers in _ladders(data, "price_ladder_cumulative")
        for (period, tier), facets in tiers.items()])


# ---------------------------------------------------------------------------
# commodity_ladder_annual (2d / 3d auto-detect + period expand)
# ---------------------------------------------------------------------------


def derive_commodity_ladder_annual(data: InputData, facts: TimeFacts, provider) -> None:
    """Run the annual-ladder derivation.

    Emits the Provider frame ``input/commodity_ladder_annual`` with
    columns ``(commodity, period, tier, price, quantity)`` — one row
    per (commodity, period, tier).

    Reads ``commodity.price_ladder_annual``.  Auto-detects the map depth:

    * 2d form (Spine 2d_map): ``Map(tier -> {price, quantity})`` — the
      same (price, quantity) is expanded across every model period.
    * 3d form (Spine 3d_map): ``Map(period -> Map(tier -> {price,
      quantity}))`` — per-period rows are kept as-is.
    """
    out = []
    model_periods: tuple[list[str], bool] | None = None
    for commodity, tiers in _ladders(data, "price_ladder_annual"):
        if any(period is not None for period, _tier in tiers):
            out += [(commodity, period, tier, facets) for (period, tier), facets in tiers.items()]
            continue
        if not tiers:
            continue
        # The same ladder in every period of the model.
        if model_periods is None:
            model_periods = _model_periods(data, facts, provider)
        periods, from_solves = model_periods
        if from_solves:
            # Before, these periods were not found and the ladder was skipped.
            from flextool.engine import _behaviour_changes
            _behaviour_changes.notice("price_ladder_periods_from_solve_periods", "commodities", [commodity])
        if not periods:
            raise _unreadable_ladder(commodity, "price_ladder_annual is a 2-level map but the model has no "
                                                "periods to spread it over")
        out += [(commodity, period, tier, facets) for period in periods for (_none, tier), facets in tiers.items()]
    _put_ladder(provider, "input/commodity_ladder_annual", out)


__all__ = [
    "derive_commodity_ladder_cumulative",
    "derive_commodity_ladder_annual",
]
