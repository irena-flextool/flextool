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
map across the model period list (sourced from the Provider's
``input/periods_available`` key — populated by the
``_PARAMETER_SPECS`` loop — with DB fallbacks for setups that supply
periods only through ``solve.period_timeset``).

Tier labels are kept as written (text: ``01``, ``1`` and ``a`` are three tiers).  A tier without a price gets a
null price here; the engine's ladder reader (``_direct._commodity_co2._ladder_split``) reports it.
"""
from __future__ import annotations

import logging

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError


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


def _ladder_tiers(api, pv, parameter: str) -> "dict[tuple[str | None, str], dict[str, str]]":
    """``{(period, tier): {"price" | "quantity": value}}`` of the ladder value *pv*, the periods in the order of the
    map and the tiers of each sorted; the period is None for a ladder without a period level.  An empty map, the whole ladder's or one inside it, holds no
    tier.  A value that is no ladder map stops the run."""
    commodity = pv["entity_byname"][0]
    if pv["type"] != "map":
        raise _unreadable_ladder(commodity, f"{parameter} is a {pv['type']}, not a nested map")
    try:
        flat = api.convert_map_to_table(pv["parsed_value"])
    except Exception as exc:
        raise _unreadable_ladder(commodity, f"{parameter} cannot be flattened ({exc})") from exc
    if not flat:
        return {}
    # The row length is the depth: [tier, facet, value] (2d) or [period, tier, facet, value] (3d).
    length = max(len(row) for row in flat)
    if length < 3:
        raise _unreadable_ladder(commodity, f"{parameter} is a {length - 1}-level map")
    tiers: dict[tuple[str | None, str], dict[str, str]] = {}
    for row in flat:
        if len(row) == length:
            period, tier, facet = (None, *row[:2]) if length == 3 else row[:3]
            tiers.setdefault((None if period is None else str(period), str(tier)), {})[str(facet)] = str(row[-1])
    _notice_relabelled_tiers(commodity, {tier for _period, tier in tiers})
    rank = {period: k for k, period in enumerate(dict.fromkeys(period for period, _tier in tiers))}
    return dict(sorted(tiers.items(), key=lambda kv: (rank[kv[0][0]], _tier_sort_key(kv[0][1]))))


def _put_ladder(provider, key: str, rows: "list[tuple[str, str | None, str, dict[str, str]]]") -> None:
    """The Provider frame *key* ``(commodity, period, tier, price, quantity)``, all Utf8, of *rows* ``(commodity,
    period, tier, facets)``: a tier without a quantity is unlimited."""
    provider.put(key, pl.DataFrame(
        [(c, d, i, facets.get("price"), _quantity_sentinel(facets.get("quantity", "inf"))) for c, d, i, facets in rows],
        schema=dict.fromkeys(("commodity", "period", "tier", "price", "quantity"), pl.Utf8), orient="row"))


def _collect_periods(backend, provider, api) -> tuple[list[str], bool]:
    """Return the model's period list (for 1d-map → per-period expansion
    of ``price_ladder_annual``), and whether it came only from the solve
    periods of the Rule 1 / 5b default (fallback 3).

    Sources
    -------

    Provider-first: the ``input/periods_available`` key is populated by
    :meth:`~flextool.input_derivation._input_frames.InputFrames.values`
    during the ``_PARAMETER_SPECS`` pass for ``model.periods_available``.  DB
    fallbacks (in order) cover the case where the parameter is set as a
    raw map or where periods come exclusively from
    ``solve.period_timeset`` -- or, for a solve without one, from its
    invest / realized periods (the Rule 1 / 5b default).
    """
    periods: list[str] = []
    seen: set[str] = set()

    # Provider arm — frame layout: "model,period_from_model" (the legacy
    # input/periods_available.csv schema).  Take the rightmost column.
    if provider is not None and provider.has("input/periods_available"):
        df = provider.get("input/periods_available")
        if df is not None and df.height > 0:
            col = df.columns[-1]
            for value in df.get_column(col).to_list():
                v = str(value).strip()
                if v and v not in seen:
                    periods.append(v)
                    seen.add(v)
    if periods:
        return periods, False

    # Fallback 1: raw map on model.periods_available.
    for pv in backend.find_parameter_values(
        entity_class_name="model",
        parameter_definition_name="periods_available",
    ):
        if pv["type"] is None:
            continue
        val = pv["parsed_value"]
        try:
            flat = api.convert_map_to_table(val)
        except Exception:
            flat = []
        for entry in flat:
            for c in (str(x) for x in entry):
                if c and c not in seen:
                    periods.append(c)
                    seen.add(c)
    if periods:
        return periods, False

    # Fallback 2: scan solve.period_timeset map indexes.
    for pv in backend.find_parameter_values(
        entity_class_name="solve",
        parameter_definition_name="period_timeset",
    ):
        if pv["type"] is None:
            continue
        val = pv["parsed_value"]
        try:
            flat = api.convert_map_to_table(val)
        except Exception:
            flat = []
        for entry in flat:
            if len(entry) >= 1:
                p = str(entry[0])
                if p and p not in seen:
                    periods.append(p)
                    seen.add(p)

    # Fallback 3: the periods of the solves without ``period_timeset`` that
    # the Rule 1 / 5b default of ``create_assumptive_parts`` maps to a
    # timeset (item #175).  Imported here so that importing this module does
    # not initialise the ``flextool.engine`` package.
    from flextool.engine.input._timeline_rules import solve_period_timesets
    from flextool.spinedb_backend import time_structure_from_backend

    authored_only = len(periods)
    time_structure = time_structure_from_backend(backend)
    for solve in time_structure.solves:
        if solve in time_structure.period_timeset:
            continue
        for p, _ts in solve_period_timesets(solve, time_structure) or []:
            if p not in seen:
                periods.append(p)
                seen.add(p)
    return periods, authored_only == 0 and len(periods) > 0


# ---------------------------------------------------------------------------
# commodity_ladder_cumulative
# ---------------------------------------------------------------------------


def derive_commodity_ladder_cumulative(
    backend, provider, logger: logging.Logger,
) -> None:
    """Run the cumulative-ladder derivation: ``commodity.price_ladder_cumulative`` as the Provider frame
    ``input/commodity_ladder_cumulative`` ``(commodity, period, tier, price, quantity)``, the period null for a ladder
    without a period level.  The ``price_method`` filter happens through the ``commodity_with_ladder_cumulative``
    set.
    """
    rows = []
    for pv in backend.find_parameter_values(
        entity_class_name="commodity",
        parameter_definition_name="price_ladder_cumulative",
    ):
        if pv["type"] is not None:
            rows += [(pv["entity_byname"][0], period, tier, facets) for (period, tier), facets
                     in _ladder_tiers(backend.api, pv, "price_ladder_cumulative").items()]
    _put_ladder(provider, "input/commodity_ladder_cumulative", rows)


# ---------------------------------------------------------------------------
# commodity_ladder_annual (2d / 3d auto-detect + period expand)
# ---------------------------------------------------------------------------


def derive_commodity_ladder_annual(
    backend, provider, logger: logging.Logger,
) -> None:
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
    rows = []
    periods_cache: list[str] | None = None
    periods_from_solves = False

    for pv in backend.find_parameter_values(
        entity_class_name="commodity",
        parameter_definition_name="price_ladder_annual",
    ):
        if pv["type"] is None:
            continue
        commodity = pv["entity_byname"][0]
        tiers = _ladder_tiers(backend.api, pv, "price_ladder_annual")
        if any(period is not None for period, _tier in tiers):
            rows += [(commodity, period, tier, facets) for (period, tier), facets in tiers.items()]
            continue
        if not tiers:
            continue
        # The same ladder in every period of the model.
        if periods_cache is None:
            periods_cache, periods_from_solves = _collect_periods(backend, provider, backend.api)
        if periods_from_solves:
            # Before, these periods were not found and the ladder was skipped.
            from flextool.engine import _behaviour_changes
            _behaviour_changes.notice("price_ladder_periods_from_solve_periods", "commodities", [commodity])
        if not periods_cache:
            raise _unreadable_ladder(commodity, "price_ladder_annual is a 2-level map but the model has no "
                                                "periods to spread it over")
        rows += [(commodity, period, tier, facets) for period in periods_cache
                 for (_none, tier), facets in tiers.items()]
    _put_ladder(provider, "input/commodity_ladder_annual", rows)


__all__ = [
    "derive_commodity_ladder_cumulative",
    "derive_commodity_ladder_annual",
]
