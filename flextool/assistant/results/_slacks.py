"""Where a run used its slacks: the penalised slack variables (``vq_*``, ``docs/dev/slack_convention.md``) as
the result tables write them, with the inputs that decide them and, for a node, the units and connections that
feed it.

Each slack has its period table (in absolute units): the node balance slacks
``vq_state_up`` / ``vq_state_down`` (``node_slack_up_d_e`` / ``node_slack_down_d_e``), the group slacks of the
non-synchronous limit, the inertia limit, the reserve requirement and the capacity margin.  Their costs are the
penalty categories of ``annualized_costs_d_p``.

Compliance fees (the priced limits: user constraints, flow groups, profiles, CO2 caps) are kept apart: a fee is a
cost the modelled actor would pay, not an artificial slack.  ``compliance_fees`` lists the fee each family's period
table (:data:`FEE_TABLES`) reports, by entity, and the fee lines of ``annualized_costs_d_p``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flextool.assistant.context import AssistantContext
from flextool.assistant.results import _query, _runs
from flextool.assistant.unit_wording import scaled, shown_unit, table_scaling
from flextool.lean_parquet import to_long

COSTS_TABLE = "annualized_costs_d_p"
DOCS = [{"doc": "results.md", "section": "Slack and penalty values"}, {"doc": "dev/slack_convention.md"}]
FEE_DOCS = [{"doc": "results.md", "section": "Compliance fees"}, {"doc": "compliance_fees.md"}]
#: The per-period fee table of each priced-limit family (``process_outputs.out_fees``) and what it holds.
FEE_TABLES: tuple[tuple[str, str], ...] = (
    ("constraint_fee_d_cstp", "user constraints with fee_above / fee_below"),
    ("flowGroup_fee_d_glstp", "flow-group flow limits with a fee"),
    ("profile_fee_d_eefstp", "profiles with fee_above / fee_below"),
    ("group_fee_d_glstp", "CO2 caps with fee_above_co2_max_annual / fee_above_co2_max_cumulative"),
)
#: The cost lines of the compliance fees in ``annualized_costs_d_p`` (``out_fees.fee_cost_lines``).
FEE_LINE_MARK = " fee"
_FEEDING_CLASSES = ("unit", "connection")


@dataclass(frozen=True)
class Slack:
    slack: str
    table: str
    meaning: str
    related_inputs: tuple[str, ...]
    node_level: str | None = None          # the column level that names a node (for feeding_entities)
    detail_tables: tuple[str, ...] = ()    # the tables that break the slack down (listed when present)
    # (table, {key in the entry: quantity}): values of a period table with the slack's column levels plus a
    # ``quantity`` level, shown in each entry next to the slack (the requirement the slack falls short of).
    beside: tuple[str, dict[str, str]] | None = None
    parameter: str | None = None           # the one parameter of the table (its level ``parameter``) that is the slack


SLACKS: tuple[Slack, ...] = (
    Slack("vq_state_up", "node_slack_up_d_e",
          "Upward slack of the node's energy balance: demand the node could not meet (loss of load), annualized.",
          ("node.penalty_up", "node.inflow", "the capacities of the units and connections feeding the node "
           "(unit.existing, connection.existing and what investments allow)"), "node"),
    Slack("vq_state_down", "node_slack_down_d_e",
          "Downward slack of the node's energy balance: energy the node had to get rid of (excess load), "
          "annualized.",
          ("node.penalty_down", "node.inflow", "the capacities of the units and connections feeding the node "
           "(unit.existing, connection.existing and what investments allow)"), "node"),
    Slack("vq_non_synchronous", "nodeGroup_slack_nonsync_d_g",
          "Non-synchronous generation above the group's limit, annualized.",
          ("group.non_synchronous_limit", "group.penalty_non_synchronous")),
    Slack("vq_inertia", "nodeGroup_slack_inertia_d_g",
          "Inertia the group lacked against its requirement, annualized.",
          ("group.inertia_limit", "group.penalty_inertia")),
    Slack("vq_reserve", "nodeGroup_slack_reserve_d_eeg",
          "Reserve requirement the group did not meet, annualized. Each entry also gives the period's "
          "requirement and shortfall in MW (time-step-weighted averages, nodeGroup_reserve_d_eegp); "
          "nodeGroup_reserve_dt_eegp has them per step with the need of each method (timeseries, dynamic, n-1) and "
          "the reserve counted, and nodeGroup_reserve_provider_dt_eegee what each unit and connection counts.",
          ("reserve__upDown__group.reservation", "reserve__upDown__group.reserve_method",
           "reserve__upDown__group.penalty_reserve"),
          detail_tables=("nodeGroup_reserve_d_eegp", "nodeGroup_reserve_dt_eegp",
                         "nodeGroup_reserve_provider_dt_eegee"),
          beside=("nodeGroup_reserve_d_eegp", {"requirement_avg_MW": "requirement_avg",
                                               "shortfall_avg_MW": "shortfall_avg"})),
    Slack("vq_capacity_margin", "nodeGroup_slack_capacity_margin_d_g",
          "Capacity the group lacked against its capacity margin in the period (not annualized). An investment "
          "solve's shortfall is shown under the solve that realizes the period; nodeGroup_capacity_margin_d_g has "
          "it per solve, with the requirement and what each class of units and connections counts at the binding "
          "step, and nodeGroup_capacity_margin_entity_d_g what each unit, connection and node counts.",
          ("group.capacity_margin_absolute", "group.capacity_margin_relative", "group.penalty_capacity_margin"),
          detail_tables=("nodeGroup_capacity_margin_d_g", "nodeGroup_capacity_margin_entity_d_g")),
    Slack("vq_n_1_overload", "n_1_loading_d_e",
          "Flow of a line above its rating after an outage (N-1 security), as priced by the model, annualized. "
          "n_1_worst_outage_d_e names the outage (overload_outage) and the time step (overload_time) of the largest overload; "
          "n_1_loading_dt_e and n_1_worst_outage_dt_e have the overload and its outage per step.",
          ("group.penalty_n_1_overload", "connection.post_outage_rating_ratio", "connection.existing"),
          detail_tables=("n_1_worst_outage_d_e", "n_1_loading_dt_e", "n_1_worst_outage_dt_e"), parameter="overload_energy"),
)


def _long(table: _query.Table):
    """Every value of a period table as rows ``period, <column levels>, value`` (these tables are small: one
    row per period)."""
    wide = _query.read_wide(table, list(table.layout.physical))
    long = to_long(wide, table.layout)
    return long.drop(_query.SCENARIO_LEVEL) if _query.SCENARIO_LEVEL in long.columns else long


def _totals(table: _query.Table, long, levels: list[str], max_rows: int) -> dict[str, Any]:
    """``total`` (and ``total_by``) of a slack: the sum per period over the levels that add up (entities, such as
    nodes), kept apart by the others (groups can share members; reserves and their directions are different
    requirements).  Without a level that adds up the entries are the totals already: ``total`` is ``None``."""
    import polars as pl

    if "period" not in long.columns:
        return {"total": None}
    kinds = {level: _query.level_kind(table.stem, level) for level in levels}
    additive = [level for level in levels if kinds[level] in ("entity", "part")]
    by = [level for level in levels if level not in additive]
    if not additive:
        return {"total": None,
                "total_note": (f"No total: the values of {', '.join(by)} are not added up (groups can share "
                               "members; reserves and their directions are separate requirements). Each entry is "
                               f"one {', '.join(by)}.")}
    totals = long.group_by([*by, "period"], maintain_order=True).agg(pl.col("value").sum())
    if not by:
        return {"total": {str(p): _query._number(v) for p, v in totals.sort("period").iter_rows()}}
    totals = totals.sort("value", descending=True, maintain_order=True)
    rows = [{"key": [row[c] for c in by], "period": row["period"], "value": _query._number(row["value"])}
            for row in totals.head(max_rows).iter_rows(named=True)]
    return {"total": rows, "total_by": by, "totals_shown": f"{len(rows)} of {totals.height}"}


def _add_scaled(entries: list[dict], totals: dict[str, Any], unit: str, carrier: bool) -> None:
    """A rounded copy in a larger unit (``scaled``, :func:`~flextool.assistant.unit_wording.scaled`) beside each
    entry's and total's value that gets one; a total per period gets ``total_scaled`` by period."""
    for entry in entries:
        copy = scaled(entry["value"], unit, carrier=carrier)
        if copy:
            entry["scaled"] = copy
    total = totals.get("total")
    if isinstance(total, dict):
        copies = {p: c for p, v in total.items() if (c := scaled(v, unit, carrier=carrier))}
        if copies:
            totals["total_scaled"] = copies
    elif isinstance(total, list):
        for row in total:
            copy = scaled(row["value"], unit, carrier=carrier)
            if copy:
                row["scaled"] = copy


def _feeding(ctx: AssistantContext, rr: _runs.ResolvedRun, nodes: list[str]) -> tuple[dict | None, str | None]:
    """``{node: [{entity_class, entity}]}``: the units and connections that have the node as a dimension and are
    active in the run's scenario of its input source (:func:`~flextool.assistant.results._runs.run_inputs`)."""
    db, view, note = _runs.run_inputs(ctx, rr, not_shown="its units and connections are not listed",
                                      current="the units and connections are those of the current data")
    if view is None:
        return None, note
    out: dict[str, list[dict]] = {}
    for node in nodes:
        found: set[tuple[str, tuple[str, ...]]] = set()
        for e in db.relationships_of("node", node):
            dims = db.classes[e.entity_class].dimensions
            if dims and dims[0] in _FEEDING_CLASSES and view.active(e.entity_class, e.byname)[0]:
                found.add((e.entity_class, tuple(e.byname)))
        out[node] = [{"entity_class": cls, "entity": list(byname)} for cls, byname in sorted(found)]
    return out, note


def _add_beside(rr: _runs.ResolvedRun, beside: tuple[str, dict[str, str]], entity_levels: list[str],
                entries: list[dict]) -> None:
    """Add to each entry the values of ``beside`` (:attr:`Slack.beside`) at its entity and period (None where the
    table has none); nothing when the table is not there."""
    import polars as pl

    stem, keys = beside
    if not (rr.folder / f"{stem}.parquet").is_file():
        return
    long = _long(_query.open_table(rr.folder, stem, where=rr.folder.name))
    if "quantity" not in long.columns or any(c not in long.columns for c in entity_levels):
        return
    long = long.filter(pl.col("quantity").is_in(list(keys.values())))
    found = {(tuple(row[c] for c in entity_levels), row.get("period"), row["quantity"]): row["value"]
             for row in long.iter_rows(named=True)}
    for entry in entries:
        for key, quantity in keys.items():
            value = found.get((tuple(entry["entity"]), entry["period"], quantity))
            entry[key] = None if value is None else _query._number(value)


def _kept(value, min_value: float):
    """The rows a summary keeps: nonzero (solver noise is exactly 0 in the results) and at least *min_value*."""
    return (value.abs() > 0.0) & (value.abs() >= min_value)


def slack_summary(ctx: AssistantContext, run: str, *, min_value: float, max_rows: int) -> dict:
    import polars as pl

    rr = _runs.resolve_run(ctx, run)
    slacks: list[dict] = []
    notes: list[str] = []
    for spec in SLACKS:
        if not (rr.folder / f"{spec.table}.parquet").is_file():
            continue
        table = _query.open_table(rr.folder, spec.table, where=rr.folder.name)
        if not table.layout.physical:
            continue
        columns = [p for p, label in zip(table.layout.physical, table.layout.columns)
                   if spec.parameter is None or label[-1] == spec.parameter]
        measures = [table.measure_of()[p] for p in columns]
        long = _long(table)
        if spec.parameter is not None:
            long = long.filter(pl.col("parameter") == spec.parameter).drop("parameter")
        long = long.filter(_kept(pl.col("value"), min_value))
        if long.height == 0:
            continue
        entity_levels = [c for c in long.columns if c not in ("period", "value")]
        long = long.sort("value", descending=True, maintain_order=True)
        entries = [{"entity": [row[c] for c in entity_levels], "period": row.get("period"),
                    "value": _query._number(row["value"])} for row in long.head(max_rows).iter_rows(named=True)]
        scaling = table_scaling(_query._units(table, columns), measures, table.row_units)
        totals = _totals(table, long, entity_levels, max_rows)
        if scaling is not None:
            _add_scaled(entries, totals, *scaling)
        if spec.beside is not None:
            _add_beside(rr, spec.beside, entity_levels, entries)
        record: dict[str, Any] = {
            "slack": spec.slack,
            "table": spec.table,
            "meaning": spec.meaning,
            "unit": shown_unit(measures[0].unit) if measures else None,
            **totals,
            "entries": entries,
            "entries_shown": f"{len(entries)} of {long.height}",
            "related_inputs": list(spec.related_inputs),
            "feeding_entities": None,
            "docs": DOCS,
        }
        details = [t for t in spec.detail_tables if (rr.folder / f"{t}.parquet").is_file()]
        if details:
            record["detail_tables"] = details
        if spec.node_level is not None and spec.node_level in entity_levels:
            nodes = list(dict.fromkeys(e["entity"][entity_levels.index(spec.node_level)] for e in entries))
            feeding, note = _feeding(ctx, rr, nodes)
            record["feeding_entities"] = feeding
            if note and note not in notes:
                notes.append(note)
        slacks.append(record)

    penalty_costs = None
    if (rr.folder / f"{COSTS_TABLE}.parquet").is_file():
        costs = _query.open_table(rr.folder, COSTS_TABLE, where=rr.folder.name)
        long = _long(costs)
        category = next((c for c in long.columns if c not in ("period", "value")), None)
        if category is not None:
            long = long.filter(pl.col(category).str.contains("penalty") & _kept(pl.col("value"), min_value))
            penalty_costs = {
                "table": COSTS_TABLE,
                "unit": shown_unit(costs.measures[0].unit) if costs.measures else None,
                "entries": [{"category": row[category], "period": row.get("period"),
                             "value": _query._number(row["value"])} for row in long.iter_rows(named=True)],
            }
    fees = _compliance_fees(rr, min_value, max_rows)
    none_found = not slacks and not (penalty_costs and penalty_costs["entries"])
    notes.append(("Zero values are left out" if min_value <= 0 else f"Values below {min_value:g} are left out")
                 + ". A slack is used when meeting the constraint costs "
                 "more than its penalty, or is impossible with the capacities the model has.")
    out = {"run": rr.folder.name, "slacks": slacks, "penalty_costs": penalty_costs, "compliance_fees": fees,
           "none_found": none_found, "notes": notes, "run_notes": rr.run_notes}
    if not rr.verified:
        out["verified"] = False
    return out


def _compliance_fees(rr: _runs.ResolvedRun, min_value: float, max_rows: int) -> "dict | None":
    """The compliance fees of the run, apart from the slack penalties (module docstring): per fee table the largest
    yearly fees (``cost``) by entity, side and tier, and the fee lines of ``annualized_costs_d_p``; None when the run
    has no fee."""
    import polars as pl

    tables: list[dict] = []
    for stem, meaning in FEE_TABLES:
        if not (rr.folder / f"{stem}.parquet").is_file():
            continue
        table = _query.open_table(rr.folder, stem, where=rr.folder.name)
        long = _long(table)
        if "quantity" not in long.columns:
            continue
        long = (long.filter((pl.col("quantity") == "cost") & _kept(pl.col("value"), min_value)).drop("quantity")
                .sort("value", descending=True, maintain_order=True))
        if long.height == 0:
            continue
        levels = [c for c in long.columns if c not in ("period", "value")]
        tables.append({
            "table": stem, "meaning": f"Compliance fee per year of the {meaning}.",
            "unit": "CUR/a", "levels": levels,
            "entries": [{"entity": [row[c] for c in levels], "period": row.get("period"),
                         "value": _query._number(row["value"])} for row in long.head(max_rows).iter_rows(named=True)],
            "entries_shown": f"{min(max_rows, long.height)} of {long.height}",
        })
    costs = None
    if (rr.folder / f"{COSTS_TABLE}.parquet").is_file():
        table = _query.open_table(rr.folder, COSTS_TABLE, where=rr.folder.name)
        long = _long(table)
        category = next((c for c in long.columns if c not in ("period", "value")), None)
        if category is not None:
            long = long.filter(pl.col(category).str.ends_with(FEE_LINE_MARK) & _kept(pl.col("value"), min_value))
            if long.height > 0:
                costs = {"table": COSTS_TABLE,
                         "unit": shown_unit(table.measures[0].unit) if table.measures else None,
                         "entries": [{"category": row[category], "period": row.get("period"),
                                      "value": _query._number(row["value"])} for row in long.iter_rows(named=True)]}
    if not tables and costs is None:
        return None
    return {"tables": tables, "costs": costs, "docs": FEE_DOCS,
            "note": ("A compliance fee is a cost the modelled actor pays for going beyond a limit (an alternative "
                     "compliance payment, a take-or-pay shortfall, an excess-emission penalty, a curtailment "
                     "compensation): part of the total cost, not a slack penalty. A limit carried over the rolls of "
                     "a run (cumulative flow, CO2 caps) is settled once from the realized amounts.")}
