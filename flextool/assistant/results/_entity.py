"""explain_entity's readers: one unit, connection, node or storage of one run, its inputs beside its results, and the
hints the two give together (item 209).

**Inputs** are those of the run's scenario in the run's own input source
(:func:`~flextool.assistant.results._runs.run_inputs`): each parameter the scenario sets as get_entity lists it
(``[parameter, value, unit, from_alternative]``, a short map as its table, a longer one summarised), with
``invest_method`` and ``existing`` always shown (``"default"`` / ``"not set"`` when no alternative sets them), the
parameters of its flow and profile links (:data:`LINK_CLASSES`) and the names of its other memberships (groups,
reserves, flowGroups).  A node lists only its own links (groups, its storage with the storage's parameters and
profiles), not the units and connections that feed it.  A storage's results are the ``storage_*`` tables under
the storage's name; a node shows those of its storage too.

**Results** are read per period, each block naming its table and unit: capacity (existing, invested, divested,
in construction, total, never summed over periods), the flows per connected node (never summed over nodes; the
``_d_`` flow tables are annualized), capacity factor, curtailment (VRE units), storage state and prices at the
entity's nodes (mean, minimum and maximum over the period's time steps, unweighted), the non-zero discounted cost
categories (with their totals over the periods) and the investment value.  A table the run lacks, or that has no
values of the entity, is named in ``not_in_run``.

**Hints** are deterministic and worded "consistent with": they compare a result with the input that may explain
it (:func:`hints`), and name both.  The result is cut by :data:`CUT_STEPS` until it fits the call's characters;
the last step always fits: the header, notes, capacity and hints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flextool.assistant.caps import dumps, sent_payload
from flextool.assistant.errors import ToolError
from flextool.assistant.inputs import _notes
from flextool.assistant.results import _query
from flextool.assistant.unit_wording import scaled, shown_unit
from flextool.lean_parquet import damage_is_an_error, scan_lean_parquet_wide, to_long

#: The classes with result tables of their own (a storage's are the storage_* tables, under its name).
CLASSES = ("unit", "connection", "node", "storage")
#: The classes explain_entity explains.
INPUT_CLASSES = CLASSES
#: The link classes whose parameters are inputs of the entity (the others are listed by name only).
LINK_CLASSES = ("unit__inputNode", "unit__outputNode", "unit__node__profile", "connection__node__node",
                "storage__profile", "connection__profile")
#: The links of a node that are its own (a node's flow links are the inputs of its units and connections).
NODE_LINK_PREFIXES = ("node__", "group__node", "storage__node")
#: Parameters shown also when no alternative sets them (when the class has them).
ALWAYS_SHOWN = ("invest_method", "existing", "number_of_existing_storages", "unit_size_energy")
NOT_SET = "not set"
DEFAULT = "default"
#: The parameters kept by the cut step "investment-relevant inputs only".
INVESTMENT_PREFIXES = ("invest", "retire", "existing", "lifetime", "payback", "cumulative", "net_salvage",
                       "fixed_cost", "discount_rate", "unitsize", "virtual_unitsize", "unit_size_energy",
                       "number_of_existing_storages", "construction", "age_at_model_start", "build_year",
                       "end_of_life", "capacity_integrality_method")
#: |value| at or below this is zero (slack and investment-value readings): the results hold solver noise as exactly
#: 0 (``process_outputs._solver_noise``).
ZERO = 0.0
#: Relative tolerance of a hint's equality (a result equal to its limit): a comparison of a result with an input
#: limit for a hint, not a noise floor of a value.
REL_TOL = 1e-6

#: The texts explain_entity adds (hints and notes), checked by the plain-English test.
TEXTS: dict[str, str] = {
    "hint_unused_limit": ("{limit} is set ({value}) but not used: invest_method is {method}, and only {users} use "
                          "it."),
    "hint_not_allowed": "Nothing was invested: invest_method is {method}, which allows no investment.",
    "hint_retire_only": "Nothing was invested: invest_method is {method}, which allows retirement only.",
    "hint_total": ("Invested {invested}{unit} over the periods, equal to invest_max_total ({limit}): consistent "
                   "with the total investment limit binding."),
    "hint_period": ("In {period} invested {invested}{unit}, equal to invest_max_period ({limit}): consistent "
                    "with the period investment limit binding."),
    "hint_period_zero": "In {period} invest_max_period is 0: investment is not allowed in that period.",
    "hint_cumulative": ("In {period} the total capacity is {total}{unit}, equal to cumulative_max_capacity "
                        "({limit}): consistent with the cumulative capacity limit binding."),
    "hint_min_total": ("Invested {invested}{unit} over the periods, equal to invest_min_total ({limit}): "
                       "consistent with the minimum investment forcing it."),
    "hint_min_period": ("In {period} invested {invested}{unit}, equal to invest_min_period ({limit}): consistent "
                        "with the minimum investment forcing it."),
    "hint_retire_total": ("Retired {divested}{unit} over the periods, equal to retire_max_total ({limit}): "
                          "consistent with the total retirement limit binding."),
    "hint_retire_period": ("In {period} retired {divested}{unit}, equal to retire_max_period ({limit}): "
                           "consistent with the period retirement limit binding."),
    "hint_value_positive": ("The investment value is positive in {periods} ({table}): consistent with an upper "
                            "limit holding the investment back (the entity's own, a group's{groups} or a "
                            "cumulative one)."),
    "hint_value_negative": ("The investment value is negative in {periods} ({table}): consistent with more "
                            "capacity not paying off (or a minimum investment forcing more than pays off)."),
    "hint_value_empty": ("The investment value is empty in {periods} ({table}): it is not known, which is not the same as 0. "
                         "This is so for a unit or connection with startup_method integer, a connection with "
                         "exclusive_mip and a storage with round_trip_exclusive_mip; for a connection in whole units "
                         "that is not built and would pay at some size; and in a solve without prices."),
    "hint_whole_positive": ("The investment value is positive in {periods} ({table}): consistent with a size above the "
                            "chosen one being the best, but not by a whole unit, or with an upper limit holding the "
                            "investment back (the entity's own, a group's{groups} or a cumulative one). With "
                            "capacity_integrality_method integer the value is not expected to be 0."),
    "hint_whole_negative": ("The investment value is negative in {periods} ({table}): consistent with a smaller size "
                            "than the chosen one being enough, or with no size paying off where nothing is built (or a "
                            "minimum investment forcing more than pays off). With capacity_integrality_method integer "
                            "the value is not expected to be 0."),
    "costs_note": ("Discounted costs, total over the periods and per period; the annualized costs per period are "
                   "in {table}."),
    "prices_note": ("Mean, minimum and maximum of the price over each period's time steps (every solve), "
                    "unweighted over time steps."),
    "state_note": "Mean, minimum and maximum of the storage state over each period's time steps, unweighted.",
    "annualized_note": "The flows and curtailment per period are annualized (scaled to a full year).",
    "periods_cut": "Only the first and last periods are shown; query_result on each table gives the others.",
    "rows_cut": "{shown} of {total} rows; query_result on {table} gives them all.",
    "inputs_cut": ("Only the investment-relevant inputs are shown; get_entity or get_parameter gives the "
                   "others."),
    "final_cut": ("The result was shortened to fit: {blocks} left out. Ask with a larger max_chars; get_entity "
                  "gives the inputs and query_result each table."),
    "final_cut_short": ("The result was shortened to fit: {n} parts left out. Ask with a larger max_chars; "
                        "get_entity gives the inputs and query_result each table."),
    "hints_cut": "{n} more hints; a larger max_chars shows them.",
    "no_values": "not_in_run: tables of this run without values of {entity}.",
    "too_large": ("too_large: tables of this run with too many values to summarise in one call; query_result on "
                  "each, filtered to a period, gives them."),
    "several_runs": ("The scenario also has the result folders {folders}; this is the newest. Name one in run to "
                     "explain the entity there."),
}


# ---------------------------------------------------------------------------------------------------------
# Result tables


@dataclass(frozen=True)
class Block:
    """One result block: *key* in the payload, *table*, the *level* that names the entity, the level kept beside
    the period (*by*: node, sink), and how it is read: ``"series"`` (a value per period), ``"capacity"``,
    ``"costs"`` or ``"steps"`` (mean, minimum, maximum of the time steps per period).  *optional*: not named in
    ``not_in_run`` when the run has no values of the entity (curtailment of a unit that is not VRE)."""

    key: str
    table: str
    level: str
    kind: str = "series"
    by: str | None = None
    optional: bool = False


BLOCKS: dict[str, tuple[Block, ...]] = {
    "unit": (
        Block("capacity", "unit_capacity_ed_p", "unit", "capacity"),
        Block("output_flows", "unit_outputNode_d_ee", "unit", by="node"),
        Block("input_flows", "unit_inputNode_d_ee", "unit", by="node", optional=True),
        Block("capacity_factor", "unit_outputs_cf_d_ee", "unit", by="sink"),
        Block("curtailment", "unit_curtailment_outputNode_d_ee", "unit", by="sink", optional=True),
        Block("costs", "cost_unit_discounted_d_ec", "unit", "costs"),
        Block("investment_value", "dual_invest_effective_unit_d_e", "entity", optional=True),
    ),
    "connection": (
        Block("capacity", "connection_capacity_ed_p", "connection", "capacity"),
        Block("net_flow", "connection_d_eee", "process"),
        Block("flow_to_first_node", "connection_leftward_d_eee", "process", by="node"),
        Block("flow_to_second_node", "connection_rightward_d_eee", "process", by="node"),
        Block("losses", "connection_losses_d_eee", "process", optional=True),
        Block("capacity_factor", "connection_cf_d_e", "connection"),
        Block("costs", "cost_connection_discounted_d_ec", "connection", "costs"),
        Block("investment_value", "dual_invest_effective_connection_d_e", "entity", optional=True),
    ),
    "node": (
        Block("slack_up", "node_slack_up_d_e", "node"),
        Block("slack_down", "node_slack_down_d_e", "node"),
        Block("costs", "cost_node_discounted_d_ec", "node", "costs"),
    ),
    "storage": (
        Block("capacity", "storage_capacity_ed_p", "storage", "capacity"),
        Block("storage_state", "storage_state_dt_e", "storage", "steps"),
        Block("costs", "cost_storage_discounted_d_ec", "storage", "costs", optional=True),
        Block("investment_value", "dual_invest_effective_storage_d_e", "storage", optional=True),
    ),
}
PRICES_TABLE = "node_prices_dt_e"
ANNUALIZED_COSTS = {"unit": "cost_unit_annualized_d_ec", "connection": "cost_connection_annualized_d_ec",
                    "node": "cost_node_annualized_d_ec", "storage": "cost_storage_annualized_d_ec"}
#: The tables with time steps a further question about the entity reads (listed when the run has them).
RELATED_TABLES = {
    "unit": ("unit_outputNode_dt_ee", "unit_inputNode_dt_ee", "unit_online_dt_e",
             "unit_curtailment_outputNode_dt_ee", "cost_unit_annualized_d_ec"),
    "connection": ("connection_dt_eee", "connection_leftward_dt_eee", "connection_rightward_dt_eee",
                   "connection_losses_dt_eee", "cost_connection_annualized_d_ec"),
    "node": ("node_d_ep", "node_dt_ep", "node_prices_dt_e", "node_prices_d_e", "node_slack_up_dt_e",
             "node_slack_down_dt_e", "cost_node_annualized_d_ec"),
    "storage": ("storage_state_dt_e", "storage_usage_dt_e", "cost_storage_annualized_d_ec"),
}
CAPACITY_PARTS = ("existing", "invested", "divested", "in_construction", "total")
#: The blocks whose values add up to "annualized" (the annualized_note).
ANNUALIZED_BLOCKS = frozenset({"output_flows", "input_flows", "curtailment", "net_flow", "flow_to_first_node",
                               "flow_to_second_node", "losses", "slack_up", "slack_down"})


def _finite(value: Any) -> float | None:
    return float(value) if value is not None and math.isfinite(float(value)) else None


def _open(folder: Path, stem: str) -> _query.Table | None:
    if not (folder / f"{stem}.parquet").is_file():
        return None
    try:
        return _query.open_table(folder, stem, where=folder.name)
    except ToolError:
        return None


def _entity_columns(table: _query.Table, level: str, name: str) -> list[tuple[str, dict[str, str]]]:
    """``(physical column, {column level: value})`` of the columns whose *level* is *name*."""
    names = list(table.layout.col)
    if level not in names:
        return []
    at = names.index(level)
    out = []
    for physical, key in zip(table.layout.physical, table.layout.columns):
        if str(key[at]) == name:
            out.append((physical, {n: str(v) for n, v in zip(names, key)}))
    return out


def _period_rows(table: _query.Table, columns: list[str]) -> tuple[list[str], dict[str, list[float | None]]]:
    """``(periods in order, {physical column: value per period})`` of a table with ``period`` as its row."""
    wide = _query.read_wide(table, columns)
    periods = [str(p) for p in wide.get_column("period").to_list()]
    return periods, {c: [_finite(v) for v in wide.get_column(c).to_list()] for c in columns}


def _unit_of(table: _query.Table, physical: str) -> str | None:
    unit = table.measure_of()[physical].unit
    return shown_unit(unit) if unit else None


def _with_units(rows: list[list], units: list[str | None]) -> tuple[Any, list[list]]:
    """The block's ``unit`` and its rows: one unit for the block, or each row's unit appended (a block of several
    units: nodes with their own unit_of_measure)."""
    distinct = set(units)
    if len(distinct) <= 1:
        return (distinct.pop() if distinct else None), rows
    return None, [[*row, unit] for row, unit in zip(rows, units)]


def read_series(folder: Path, block: Block, name: str) -> dict | None:
    """A value per period (and per *block.by*) of the entity, or ``None`` when the run has none."""
    table = _open(folder, block.table)
    if table is None or "period" not in table.row_levels:
        return None
    found = _entity_columns(table, block.level, name)
    if not found:
        return None
    periods, values = _period_rows(table, [p for p, _ in found])
    measure_of = table.measure_of()
    rows, units, copies = [], [], []
    for i, period in enumerate(periods):
        for physical, labels in found:
            value = values[physical][i]
            if value is None:
                continue
            rows.append([period, labels[block.by], _query._number(value)] if block.by else
                        [period, _query._number(value)])
            units.append(_unit_of(table, physical))
            # A rounded copy in a larger unit, by the row's own unit (a node's unit_of_measure may differ).
            copies.append(scaled(_query._number(value), units[-1], carrier=measure_of[physical].carrier))
    if not rows:
        return None
    columns = ["period", "node" if block.by else None, "value"]
    columns = [c for c in columns if c]
    unit, rows = _with_units(rows, units)
    if unit is None and any(u for u in units):
        columns.append("unit")
    if any(copies):
        columns.append("scaled")
        rows = [[*row, copy] for row, copy in zip(rows, copies)]
    return {"table": block.table, "unit": unit, "columns": columns, "rows": rows}


def _capacity_unit(table: _query.Table, name: str, physical: list[str]) -> str | None:
    for p in physical:
        unit = table.row_unit(name, p)
        if unit:
            return shown_unit(unit)
    return shown_unit(table.measures[0].unit) if table.measures and table.measures[0].unit else None


def read_capacity(folder: Path, block: Block, name: str) -> dict | None:
    """The entity's capacity per period: ``[period, existing, invested, divested, in_construction, total]`` (the
    parts the table has; an empty cell is a period with no such decision)."""
    import polars as pl

    table = _open(folder, block.table)
    if table is None or block.level not in table.row_levels:
        return None
    labels = {p: str(key[-1]) for p, key in zip(table.layout.physical, table.layout.columns)}
    parts = [part for part in CAPACITY_PARTS if part in labels.values()]
    physical = {labels[p]: p for p in table.layout.physical if labels[p] in parts}
    wide = _query.read_wide(table, list(physical.values())).filter(pl.col(block.level) == name)
    if wide.height == 0:
        return None
    rows = []
    for row in wide.iter_rows(named=True):
        rows.append([row["period"], *(_query._number(_finite(row[physical[part]])) for part in parts)])
    return {"table": block.table, "unit": _capacity_unit(table, name, list(physical.values())),
            "columns": ["period", *parts], "rows": rows}


def read_costs(folder: Path, block: Block, name: str) -> dict | None:
    """The entity's non-zero discounted cost categories: ``[category, total, <one column per period>]``, the total
    over the periods first (a discounted cost adds up over periods), largest total first."""
    import polars as pl

    table = _open(folder, block.table)
    if table is None or block.level not in table.row_levels:
        return None
    wide = _query.read_wide(table, list(table.layout.physical)).filter(pl.col(block.level) == name)
    if wide.height == 0:
        return None
    long = to_long(wide, table.layout)
    if _query.SCENARIO_LEVEL in long.columns:
        long = long.drop(_query.SCENARIO_LEVEL)
    category = next((c for c in long.columns if c not in ("period", block.level, "value")), None)
    if category is None:
        return None
    periods = list(dict.fromkeys(str(p) for p in long.get_column("period").to_list()))
    cells: dict[str, dict[str, float]] = {}
    for cat, period, value in long.select(category, "period", "value").iter_rows():
        if value is not None and math.isfinite(value):
            cells.setdefault(str(cat), {})[str(period)] = float(value)
    rows = []
    for cat, by_period in cells.items():
        if not any(abs(v) > 0 for v in by_period.values()):
            continue
        rows.append([cat, sum(by_period.values()), *(by_period.get(p) for p in periods)])
    rows.sort(key=lambda r: (-r[1], r[0]))
    rows = [[r[0], *(_query._number(v) for v in r[1:])] for r in rows]
    unit = shown_unit(table.measures[0].unit) if table.measures and table.measures[0].unit else None
    return {"table": block.table, "unit": unit, "columns": ["category", "total", *periods], "rows": rows}


@dataclass(frozen=True)
class TooLarge:
    """A time-step block left out: summarising it would read *cells* values, more than query_result reads in one
    call (:data:`~flextool.assistant.results._query.LONG_CELLS_MAX`)."""

    table: str
    cells: int


def _step_stats(table: _query.Table, columns: list[str]) -> dict[str, list[list]] | TooLarge:
    """``{physical column: [[period, mean, min, max], …]}`` over each period's time steps (every solve), empty
    cells left out; :class:`TooLarge` when the columns hold more values than query_result reads.

    Read lazily (a large project's ``_dt_`` tables): only the period and the entity's columns are
    scanned and reduced to one row per period before anything is collected, so neither the table nor its other
    row levels (solve, time) are held in memory."""
    import polars as pl

    cells = table.layout.num_rows * len(columns)
    if cells > _query.LONG_CELLS_MAX:
        return TooLarge(table.stem, cells)
    values = [pl.col(c).cast(pl.Float64, strict=False).fill_nan(None).alias(f"v{i}") for i, c in enumerate(columns)]
    try:
        with damage_is_an_error(table.path):
            reduced = (scan_lean_parquet_wide(table.path, keep=columns, layout=table.layout)
                       .select(pl.col("period").cast(pl.String), *values)
                       .group_by("period", maintain_order=True)
                       .agg(*(agg for i in range(len(columns)) for agg in (
                           pl.col(f"v{i}").mean().alias(f"mean{i}"), pl.col(f"v{i}").min().alias(f"min{i}"),
                           pl.col(f"v{i}").max().alias(f"max{i}"))))
                       .collect())
    except OSError:
        raise _query._damaged() from None
    except pl.exceptions.PolarsError:
        raise _query._damaged() from None
    out: dict[str, list[list]] = {}
    for i, c in enumerate(columns):
        rows = reduced.select("period", f"mean{i}", f"min{i}", f"max{i}").filter(pl.col(f"mean{i}").is_not_null())
        out[c] = [[str(p), _query._number(a), _query._number(b), _query._number(m)] for p, a, b, m in rows.iter_rows()]
    return out


def read_steps(folder: Path, block: Block, name: str) -> dict | TooLarge | None:
    """The entity's mean, minimum and maximum over each period's time steps (storage state)."""
    table = _open(folder, block.table)
    if table is None or "period" not in table.row_levels:
        return None
    found = _entity_columns(table, block.level, name)
    if not found:
        return None
    physical = found[0][0]
    stats = _step_stats(table, [physical])
    if isinstance(stats, TooLarge):
        return stats
    rows = stats[physical]
    if not rows:
        return None
    return {"table": block.table, "unit": _unit_of(table, physical), "columns": ["period", "mean", "min", "max"],
            "rows": rows, "note": TEXTS["state_note"]}


def read_prices(folder: Path, nodes: list[str]) -> dict | TooLarge | None:
    """The prices at *nodes*, per node and period: ``[node, period, mean, min, max]``."""
    table = _open(folder, PRICES_TABLE)
    if table is None or "period" not in table.row_levels or not nodes:
        return None
    found = [(node, p) for node in nodes for p, _ in _entity_columns(table, "node", node)[:1]]
    if not found:
        return None
    stats = _step_stats(table, [p for _, p in found])
    if isinstance(stats, TooLarge):
        return stats
    rows, units = [], []
    for node, physical in found:
        for period, mean, low, high in stats[physical]:
            rows.append([node, period, mean, low, high])
            units.append(_unit_of(table, physical))
    if not rows:
        return None
    columns = ["node", "period", "mean", "min", "max"]
    unit, rows = _with_units(rows, units)
    if unit is None and any(units):
        columns.append("unit")
    return {"table": PRICES_TABLE, "unit": unit, "columns": columns, "rows": rows, "note": TEXTS["prices_note"]}


READERS = {"series": read_series, "capacity": read_capacity, "costs": read_costs, "steps": read_steps}


def classes_in_results(folder: Path, name: str) -> list[str]:
    """The classes (unit, connection, node, storage) whose result tables of the run have *name*: the entity's class when
    the input data cannot be read."""
    import polars as pl

    out = []
    for cls in CLASSES:
        for block in BLOCKS[cls][:2]:
            table = _open(folder, block.table)
            if table is None:
                continue
            if block.level in table.row_levels:
                if _query.read_wide(table, []).filter(pl.col(block.level) == name).height:
                    out.append(cls)
                    break
            elif _entity_columns(table, block.level, name):
                out.append(cls)
                break
    return out


def read_results(folder: Path, entity_class: str, name: str
                 ) -> tuple[dict[str, dict], list[str], list[TooLarge]]:
    """``({block key: block}, tables without values of the entity, blocks too large to summarise)`` of the
    entity's class."""
    blocks: dict[str, dict] = {}
    missing: list[str] = []
    large: list[TooLarge] = []
    for block in BLOCKS[entity_class]:
        read = READERS[block.kind](folder, block, name)
        if isinstance(read, TooLarge):
            large.append(read)
            continue
        if read is None:
            if not block.optional:
                missing.append(block.table)
            continue
        blocks[block.key] = read
    return blocks, missing, large


def related_tables(folder: Path, entity_class: str) -> list[str]:
    return [t for t in RELATED_TABLES[entity_class] if (folder / f"{t}.parquet").is_file()]


# ---------------------------------------------------------------------------------------------------------
# Hints


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= REL_TOL * max(abs(a), abs(b), 1.0)


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return _finite(value)


def _shown_number(value: float) -> str:
    return f"{_query._number(value):g}"


def _by_period(value: Any, periods: list[str]) -> dict[str, float]:
    """A period limit as ``{period: value}``: a constant for every period, a one-level map by its rows."""
    from flextool.assistant.inputs import _values

    constant = _num(value)
    if constant is not None:
        return {p: constant for p in periods}
    if not _values.is_indexed(value):
        return {}
    out: dict[str, float] = {}
    for row in _values.rows_of(value):
        if len(row) == 2 and _num(row[1]) is not None:
            out[str(row[0])] = float(row[1])
    return out


def _capacity_cells(capacity: dict | None) -> tuple[list[str], dict[str, dict[str, float | None]]]:
    if capacity is None:
        return [], {}
    columns = capacity["columns"]
    cells = {row[0]: dict(zip(columns[1:], row[1:])) for row in capacity["rows"]}
    return list(cells), cells


def _summed(cells: dict[str, dict[str, float | None]], part: str) -> float | None:
    values = [c.get(part) for c in cells.values() if c.get(part) is not None]
    return sum(values) if values else None


#: The limits checked for :data:`TEXTS` ``hint_unused_limit``, in this order.
UNUSED_CHECKED = tuple(_notes.LIMIT_USERS)


def _limit_shown(value: Any) -> str:
    """A limit's value in a hint: the number, or the kind of an indexed value."""
    from flextool.assistant.inputs import _values

    number = _num(value)
    if number is not None:
        return _shown_number(number)
    return "a map" if _values.is_indexed(value) else "a value"


def hints(inputs: dict[str, Any], blocks: dict[str, dict], groups: list[str]) -> list[str]:
    """The hints of the entity's inputs (*inputs*: the value each hint parameter has in the scenario, its default
    for invest_method) and its results (*blocks*); *groups*: the groups it is a member of."""
    out: list[str] = []
    capacity = blocks.get("capacity")
    periods, cells = _capacity_cells(capacity)
    unit = (capacity or {}).get("unit")
    unit = f" {unit}" if unit else ""          # the hint texts put the unit right after the number
    method = inputs.get("invest_method")
    method = method if isinstance(method, str) else None
    invested = _summed(cells, "invested")
    divested = _summed(cells, "divested")
    constructing = any((c.get("in_construction") or 0) > ZERO for c in cells.values())
    m = _notes.methods()
    # First: a limit the entity sets that its invest_method does not use (small models take it as binding).
    if method in m.known:
        for limit in UNUSED_CHECKED:
            users = _notes.users_of(limit)
            value = inputs.get(limit)
            if value is not None and users is not None and method not in users:
                out.append(TEXTS["hint_unused_limit"].format(limit=limit, value=_limit_shown(value), method=method,
                                                             users=_notes.listed(users)))
    if method in m.no_invest and capacity is not None and not (invested and invested > ZERO):
        key = "hint_retire_only" if method in m.retire_only else "hint_not_allowed"
        out.append(TEXTS[key].format(method=method))

    def total_hint(key: str, part_sum: float | None, limit_name: str, applies: bool, word: str) -> None:
        limit = _num(inputs.get(limit_name))
        if (applies and limit is not None and part_sum is not None and part_sum > ZERO
                and _close(part_sum, limit)):
            out.append(TEXTS[key].format(**{word: _shown_number(part_sum)}, unit=unit,
                                         limit=_shown_number(limit)))

    def period_hints(key: str, part: str, limit_name: str, applies: bool, word: str, zero: bool) -> None:
        if not applies:
            return
        limits = _by_period(inputs.get(limit_name), periods)
        for period in periods:
            limit = limits.get(period)
            value = cells[period].get(part)
            if limit is None:
                continue
            if zero and limit == 0:
                out.append(TEXTS["hint_period_zero"].format(period=period))
            elif value is not None and value > ZERO and _close(value, limit):
                out.append(TEXTS[key].format(period=period, **{word: _shown_number(value)}, unit=unit,
                                             limit=_shown_number(limit)))

    # Capacity in construction is not yet in "invested" but counts towards invest_max_total: no total hint then.
    total_hint("hint_total", invested, "invest_max_total", method in m.invest_total and not constructing, "invested")
    period_hints("hint_period", "invested", "invest_max_period", method in m.invest_period, "invested", zero=True)
    if method in m.cumulative:
        limits = _by_period(inputs.get("cumulative_max_capacity"), periods)
        for period in periods:
            total, limit = cells[period].get("total"), limits.get(period)
            if total is not None and limit is not None and limit > ZERO and _close(total, limit):
                out.append(TEXTS["hint_cumulative"].format(period=period, total=_shown_number(total), unit=unit,
                                                           limit=_shown_number(limit)))
    # A minimum binds under the methods that use the limit of its kind, as the engine builds them
    # (engine/model/_cumulative_invest.py: minInvest_entity_total over e_invest_total, minInvest_entity_period
    # over ed_invest_period_set; the method sets in engine/preprocess/params/_derived/_invest_sets.py): never under *_no_limit.
    total_hint("hint_min_total", invested, "invest_min_total", method in m.invest_total, "invested")
    period_hints("hint_min_period", "invested", "invest_min_period", method in m.invest_period, "invested",
                 zero=False)
    total_hint("hint_retire_total", divested, "retire_max_total", method in m.retire_total, "divested")
    period_hints("hint_retire_period", "divested", "retire_max_period", method in m.retire_period, "divested",
                 zero=False)

    value = blocks.get("investment_value")
    if value is not None:
        positive = [r[0] for r in value["rows"] if r[1] is not None and r[1] > ZERO]
        # Capacity in whole units: any value is an ordinary one, built or not.  Else negative is the ordinary reading
        # only where nothing is built (docs/results.md, invest_marginal): a non-zero value on a built entity may be a
        # numerical artefact, so no hint there.
        whole = inputs.get("capacity_integrality_method") == "integer"
        kind = "whole" if whole else "value"
        negative = [r[0] for r in value["rows"] if r[1] is not None and r[1] < -ZERO
                    and (whole or (r[0] in cells and (cells[r[0]].get("invested") or 0) <= ZERO))]
        if positive:
            named = f" ({', '.join(groups)})" if groups else ""
            out.append(TEXTS[f"hint_{kind}_positive"].format(periods=", ".join(positive), table=value["table"],
                                                             groups=named))
        if negative:
            out.append(TEXTS[f"hint_{kind}_negative"].format(periods=", ".join(negative), table=value["table"]))
        if empty := [r[0] for r in value["rows"] if r[1] is None]:
            out.append(TEXTS["hint_value_empty"].format(periods=", ".join(empty), table=value["table"]))
    return out


# ---------------------------------------------------------------------------------------------------------
# Cutting

#: The cut, in this order, until the result fits (each step keeps the earlier ones' cuts): drop related_tables;
#: costs as totals only (no columns per period); cost categories under 1 % of the entity's costs dropped; maps
#: summarised; investment-relevant inputs only; the first and last periods only.  Then the final steps, which
#: shrink themselves until the result fits: header, notes, capacity and hints (``final``); the capacity's total
#: only, with only the note on what was left out (``final_total``); the hints capped, saying how many more there
#: are (``final_hints``, tried with one hint fewer at a time); the header with only that note (``final_note``);
#: and last that note counting the parts instead of naming them (``final_count``).
FINAL_STEPS = ("final", "final_total", "final_hints", "final_note", "final_count")
CUT_STEPS = ("full", "related", "cost_totals", "cost_1%", "maps", "inputs", "periods", *FINAL_STEPS)


def capped_hints(hints: list[str], keep: int | None) -> list[str]:
    """The first *keep* of *hints* and how many more there are (all of them when *keep* is ``None``)."""
    if keep is None or keep >= len(hints):
        return list(hints)
    return [*hints[:keep], TEXTS["hints_cut"].format(n=len(hints) - keep)]


def capacity_total(capacity: dict) -> dict:
    """*capacity* with its ``period`` and ``total`` columns only (the final step ``final_total``)."""
    columns = capacity["columns"]
    if "total" not in columns:
        return capacity
    at = columns.index("total")
    return {**capacity, "columns": ["period", "total"], "rows": [[r[0], r[at]] for r in capacity["rows"]]}


def _cost_totals(costs: dict) -> dict:
    out = dict(costs)
    out["columns"] = costs["columns"][:2]
    out["rows"] = [row[:2] for row in costs["rows"]]
    return out


def _cost_share(costs: dict) -> dict:
    scale = sum(abs(r[1] or 0) for r in costs["rows"])
    kept = [r for r in costs["rows"] if abs(r[1] or 0) >= 0.01 * scale]
    out = dict(costs)
    if len(kept) < len(costs["rows"]):
        out["rows"] = kept
        out["shown"] = f"{len(kept)} of {len(costs['rows'])} categories (those of at least 1 % of the costs)"
    return out


def _first_last(block: dict) -> dict:
    """*block* with the rows (a cost block: the columns) of its first and last periods only."""
    columns = block.get("columns") or []
    if "period" not in columns:
        if columns[:2] == ["category", "total"] and len(columns) > 4:
            return {**block, "columns": [*columns[:3], columns[-1]],
                    "rows": [[*r[:3], r[-1]] for r in block["rows"]]}
        return block
    at = columns.index("period")
    periods = list(dict.fromkeys(r[at] for r in block["rows"]))
    if len(periods) <= 2:
        return block
    keep = {periods[0], periods[-1]}
    return {**block, "rows": [r for r in block["rows"] if r[at] in keep]}


def _cap_rows(block: dict, max_rows: int) -> dict:
    rows = block.get("rows") or []
    if len(rows) <= max_rows:
        return block
    return {**block, "rows": rows[:max_rows],
            "shown": TEXTS["rows_cut"].format(shown=max_rows, total=len(rows), table=block["table"])}


def fitted(build, n_hints: int, max_chars: int, redact) -> tuple[dict, str]:
    """``(payload, step)``: the sent payload of the first :data:`CUT_STEPS` step whose text fits *max_chars*
    (``build(step, keep)``, *keep* the hints kept: ``None`` for all, at ``final_hints`` one fewer each try); the
    last try's when none does."""
    last: dict = {}
    for step in CUT_STEPS:
        tries: list[int | None] = list(range(n_hints - 1, -1, -1)) if step == "final_hints" else [None]
        for keep in tries:
            last = sent_payload(build(step, keep), redact)
            if len(dumps(last)) <= max_chars:
                return last, step
    return last, CUT_STEPS[-1]


def steps_from(step: str) -> set[str]:
    """The cuts in force at *step* (it and every earlier one)."""
    return set(CUT_STEPS[1: CUT_STEPS.index(step) + 1])


def cut_blocks(blocks: dict[str, dict], cuts: set[str], max_rows: int) -> dict[str, dict]:
    out = {}
    for key, block in blocks.items():
        if key == "costs":
            if "cost_totals" in cuts:
                block = _cost_totals(block)
            if "cost_1%" in cuts:
                block = _cost_share(block)
        if "periods" in cuts:
            block = _first_last(block)
        out[key] = _cap_rows(block, max_rows)
    return out
