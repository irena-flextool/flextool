"""The transform catalog: :class:`Semantics`, :class:`Transform` and its named entries, :class:`ColumnMeta`, the
per-output declaration :data:`OUTPUT_TRANSFORM`, the formula overrides and the documentation anchors.

Part of :mod:`flextool.process_outputs._output_meta` (see the package docstring).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Semantics(str, Enum):
    """The kind of quantity a column holds — the field that disambiguates
    a per-timestep rate from a full-year-annualized total."""

    INSTANTANEOUS = "instantaneous"  # a rate at the timestep (MW). Integrate for energy.
    PER_STEP = "per_step"            # already integrated over the step's duration (cost_dt).
    PER_PERIOD = "per_period"        # summed over the period, as-sampled (NOT scaled to a year).
    ANNUALIZED = "annualized"        # scaled to a full-year equivalent (÷ period_share_of_year).
    HORIZON = "horizon"              # undiscounted total over the represented horizon (×years_represented).
    DISCOUNTED = "discounted"        # NPV over the horizon (discount factor + years_represented).
    AVERAGE = "average"              # time-average over the period (÷ period_hours).
    RATIO = "ratio"                  # dimensionless (share, capacity factor).
    COUNT = "count"                  # event count (e.g. start-ups), annualized.
    LEVEL = "level"                  # a stock/snapshot (capacity, storage state) — not summed.
    PRICE = "price"                  # marginal value / shadow price (dual).
    DIMENSION = "dimension"          # index/key column, not a measure.


# Column names that are always index/key dimensions, never measures.
DIMENSION_COLUMNS: frozenset[str] = frozenset(
    {"solve", "period", "time", "scenario", "step", "year", "group", "node",
     "unit", "connection", "process", "source", "sink", "commodity", "reserve",
     "upDown", "category", "band"}
)


@dataclass(frozen=True)
class Transform:
    """A named output transform → the (unit, semantics) it yields.

    ``unit`` is the *displayed* unit string (already including ``/a`` where the
    quantity is annualized), derived by the simple algebra noted in ``algebra``
    (e.g. MW · h / period_share → MWh/a).  Keeping the algebra in a comment
    rather than a full dimensional-analysis engine is deliberate: the transform
    set is tiny and stable, so an explicit table is clearer and just as safe.
    """

    unit: str
    semantics: Semantics
    tooltip: str               # short, one-line (plot/CSV/hover).
    description: str = ""       # optional longer form (docs/datapackage); falls back to tooltip.
    algebra: str = ""
    #: The unit as a template of the node's unit of measure (``{A}``, ``{R}``, ``{kR}``, ``{kA}``, see
    #: :mod:`flextool.units_of_measure`); ``""`` for a unit that never follows the nodes (costs, CO2, counts,
    #: reserves, inertia).  ``fill(template, "MWh") == unit`` for every transform (a registry test).
    template: str = ""
    #: The template when the column's entity is a node (``entity_annuity_d_p`` holds units, connections and
    #: storage nodes in one table: per MW of capacity, per MWh of storage); ``""`` = :attr:`template`.
    node_template: str = ""


# The transform catalog.  Each entry is the result of applying one output-stage
# transform to its base quantity.  Names mirror the code paths in out_*/calc_*.
RATE = Transform(
    "MW", Semantics.INSTANTANEOUS,
    "Power at the timestep (a rate). Multiply by step_duration for energy.",
    algebra="v_flow",
    template="{R}",
)
ENERGY_ANNUAL = Transform(
    "MWh/a", Semantics.ANNUALIZED,
    "Energy, scaled from the sampled timeline to a full-year equivalent.",
    algebra="MW · step_duration · timestep_weight / period_share",
    template="{A}/a",
)
ENERGY_PERIOD = Transform(
    "MWh", Semantics.PER_PERIOD,
    "Energy summed over the sampled timeline (NOT scaled to a full year).",
    algebra="MW · step_duration · timestep_weight  (no /period_share)",
    template="{A}",
)
PREENERGY_ANNUAL = Transform(
    "MWh/a", Semantics.ANNUALIZED,
    "Energy (already per-step MWh), scaled to a full-year equivalent.",
    algebra="MWh_step · timestep_weight / period_share",
    template="{A}/a",
)
MONEY_PERSTEP = Transform(
    "CUR", Semantics.PER_STEP,
    "Cost incurred during the timestep (step_duration and weight already applied).",
    algebra="price · flow · step_duration · timestep_weight",
)
MONEY_ANNUAL = Transform(
    "M CUR/a", Semantics.ANNUALIZED,
    "Cost, scaled from the sampled timeline to a full-year equivalent; an investment-type category is its "
    "discounted event divided by the period's investment discount factor (the event spread evenly over the "
    "period's years).",
    algebra="Σ cost_dt / period_share / 1e6;  investment-type: discounted / investment_discount_factor",
)
MONEY_DISCOUNTED = Transform(
    "M CUR", Semantics.DISCOUNTED,
    "Net present cost over the horizon (discount factor × years_represented applied); the investment-type "
    "categories in the period the event happens, at the amount the objective charges.",
    algebra="annual_cost · discount_factor · years_represented",
)
COST_ENTITY_ANNUAL = Transform(
    "M CUR/a", Semantics.ANNUALIZED,
    "Per-entity annualized cost for this category (full-year equivalent).",
    description="Annualized cost of one (entity, period) cell for this "
                "category — the system annualized cost collapsed per entity "
                "rather than summed system-wide. Fuel/commodity cost is "
                "attributed to the consuming process (the unit/connection that "
                "draws the commodity, not the source node); CO2 cost is summed "
                "over every priced group the process touches. The "
                "investment-type categories are events (in the period they "
                "happen), annualized as the discounted value divided by the "
                "period's investment discount factor. Summing a "
                "category over all entities reproduces the system summary "
                "(annualized_costs_d_p).",
    algebra="Σ entity_cost_dt / period_share / 1e6",
)
COST_ENTITY_DISCOUNTED = Transform(
    "M CUR", Semantics.DISCOUNTED,
    "Per-entity net present cost for this category over the horizon.",
    description="Net present (discounted) cost of one (entity, period) cell "
                "for this category — the system discounted cost collapsed per "
                "entity rather than summed system-wide. Fuel/commodity cost is "
                "attributed to the consuming process (the unit/connection that "
                "draws the commodity, not the source node); CO2 cost is summed "
                "over every priced group the process touches. The "
                "investment-type categories are reported in the period the "
                "event happens, at the amount the objective charges. Summing a "
                "category over all entities reproduces the system summary "
                "(costs_discounted_d_p).",
    algebra="annual_entity_cost · discount_factor · years_represented",
)
EMISSION_ANNUAL = Transform(
    "t/a", Semantics.ANNUALIZED,
    "Emissions, scaled from the sampled timeline to a full-year equivalent.",
    algebra="t_step · timestep_weight / period_share",
)
EMISSION_CUMULATIVE = Transform(
    "t", Semantics.LEVEL,
    "CO2 from the start of the period to the end of the step (a running total, not summed).",
    algebra="Σ t_step · timestep_weight from the period's first step",
)
COUNT_ANNUAL = Transform(
    "units/a", Semantics.COUNT,
    "Event count (e.g. start-ups), scaled to a full-year equivalent.",
    algebra="count_step · timestep_weight / period_share",
)
AVERAGE_MW = Transform(
    "MW", Semantics.AVERAGE,
    "Time-average power held over the period.",
    algebra="Σ(MW · step_duration) / period_hours",
    template="{R}",
)
RATIO = Transform(
    "", Semantics.RATIO,
    "Dimensionless ratio (share / capacity factor).",
)
ENERGY_PERSTEP = Transform(
    "MWh", Semantics.PER_STEP,
    "Energy within the timestep (already per-step MWh, not a rate).",
    template="{A}",
)
RAMP = Transform(
    "MW", Semantics.INSTANTANEOUS,
    "Change in flow between consecutive timesteps (a ramp).",
    algebra="flow[t] − flow[t-1]",
    template="{R}",
)
RAMP_ROOM = Transform(
    "MW", Semantics.INSTANTANEOUS,
    "Ramp envelope: the change toward the next step of the net load and the demand, and the room the units, "
    "storages, VRE and connections have to move the supply up and down (down bands negative).",
    description="Row t is the transition from step t to the next realized step t+ (the change toward the next "
                "step); a row without exactly one next step (the last step, a block end before a gap, a branch "
                "point) is empty.  ramp_net_load = net load(t+) - net load(t), net load = demand - VRE potential "
                "(positive: more supply needed; a VRE unit that also touches a storage node is in the storage "
                "band and its potential is left out of the net load); ramp_demand the same for the demand alone.  units_up / "
                "units_down: the room of the unit flows at the node (units online in both steps; the output of "
                "units starting or stopping at t+ is forced movement, in no band); storage_up / storage_down: "
                "the flows between a storage node and the node, also limited by the state of charge; vre_up "
                "(curtailment release: curtailed energy that can be taken back at t+) / vre_down (extra "
                "curtailment: how much less than the weather-followed output the VRE can give at t+), both "
                "measured against the potential, so vre_up is 0 on every uncurtailed step however much the "
                "weather rises (the rise is in the net-load line) and vre_down can exceed the VRE's own output; "
                "connections_up / connections_down: the room of the connection flows into the node within their "
                "capacity at t+.  Every band subtracts the reserve held at t+ and the ramp limits of the solve "
                "that realized t+, and is clipped at 0 per flow (a forced movement shows 0, never a negative "
                "room), so the up bands summed, plus the change of the slack, bound the net-load ramp from above "
                "and the down bands from below except at a start-up or shut-down at t+.",
    algebra="per flow: min(capacity(t+) - flow(t), ramp room) - reserve(t+), clipped at 0, summed per band",
    template="{R}",
)
TIMESTEP_HOURS = Transform(
    "h/a", Semantics.ANNUALIZED,
    "Hours a year each time step stands for: the step duration times the timestep weight divided by the "
    "period's share of a year (the weight of the ramp histogram).",
    algebra="step_duration · timestep_weight / period_share",
)
TRANSITION_HOURS = Transform(
    "h", Semantics.LEVEL,
    "Length of the transition from each time step to the next realized step: the mean of the two step "
    "durations (the ramp histogram's rate is the change toward the next step divided by it).",
    algebra="(step_duration[t] + step_duration[t+]) / 2",
)
CAPACITY_FACTOR = Transform(
    "", Semantics.RATIO,
    "Capacity factor (a fraction): the energy of a year divided by the capacity and the hours of a year.",
    algebra="Σₜ(MW · step_duration · timestep_weight) / period_share / (capacity · 8760)",
)
CAPACITY_MW = Transform(
    "MW", Semantics.LEVEL,
    "Installed/usable capacity (a stock that holds over the period, not a flow).",
    description="Capacity by period: existing, invested (capacity that comes online in the period), "
                "in_construction (capacity decided but not yet operating; empty without a construction lead "
                "time), divested and total (capacity in service). Capacity in construction is not in the total.",
    algebra="total = existing + invested − divested (cumulative; in_construction excluded)",
    template="{R}",
)
CAPACITY_MWH = Transform(
    "MWh", Semantics.LEVEL,
    "Storage energy capacity (a stock).",
    description="Storage capacity by period: existing, invested (capacity that comes online in the period), "
                "in_construction (capacity decided but not yet operating; empty without a construction lead "
                "time), divested and total (capacity in service). Capacity in construction is not in the total.",
    algebra="total = existing + invested − divested (cumulative; in_construction excluded)",
    template="{A}",
)
COHORT_CAPACITY_MW = Transform(
    "MW", Semantics.LEVEL,
    "Capacity of one cohort in service in the period (a stock that holds over the period).",
    description="Capacity of each block of capacity that came into service together (a cohort: the existing "
                "capacity, an investment decision, a later plant of a reinvest_automatic chain, a life extension) "
                "in each period it is in service, net of its retirements so far; kind says which, period_online the "
                "period it started to operate in and period_end_of_life the period its life ends at (empty at or "
                "past the end of the horizon). Summed over the cohorts of an entity it is the capacity table's "
                "total.",
    algebra="capacity[c,d] = size[c,d] − retired so far[c,d]",
    template="{R}",
)
COHORT_CAPACITY_MWH = Transform(
    "MWh", Semantics.LEVEL,
    "Storage capacity of one cohort in service in the period (a stock).",
    description="Storage capacity of each cohort of a storage in each period it is in service, net of its "
                "retirements so far (see the unit table).",
    algebra="capacity[c,d] = size[c,d] − retired so far[c,d]",
    template="{A}",
)
RETIRED_CAPACITY_MW = Transform(
    "MW", Semantics.PER_PERIOD,
    "Capacity leaving service at the start of the period, by cause; sums over periods.",
    description="Capacity leaving service at the start of each period: end_of_life (a cohort reaching the end "
                "of its lifetime, or a fall of a period-varying existing capacity), economic (retired by the "
                "model), replaced (a reinvest_automatic plant taken over by its replacement: the capacity "
                "stays) and extended (kept in service by a life extension: the capacity stays, as an extension "
                "cohort).",
    algebra="end_of_life = Σ capacity leaving − extended; economic = Σ retired in the period",
    template="{R}",
)
RETIRED_CAPACITY_MWH = Transform(
    "MWh", Semantics.PER_PERIOD,
    "Storage capacity leaving service at the start of the period, by cause; sums over periods.",
    description="Storage capacity leaving service at the start of each period, by cause (see the unit table).",
    algebra="end_of_life = Σ capacity leaving − extended; economic = Σ retired in the period",
    template="{A}",
)
STORAGE_STATE = Transform(
    "MWh", Semantics.LEVEL,
    "Stored energy at the timestep (state of charge).",
    algebra="v_state · unitsize",
    template="{A}",
)
PRICE_ENERGY = Transform(
    "CUR/MWh", Semantics.PRICE,
    "Nodal energy price (shadow price of the node balance constraint).",
    description="Nodal energy price — the shadow price (dual) of the node "
                "balance constraint: the marginal system cost of one more unit "
                "of the commodity at that node and timestep, in CUR/MWh in the "
                "price base of the cost inputs (the operational discount factor and the years the "
                "period represents removed; not weighted by timestep weight or "
                "branch probability; empty where the objective does not weigh "
                "the step). For a storage "
                "node this is the marginal value of stored energy (the "
                "\"water value\"): a well-defined intertemporal price, but "
                "treat it with care — it can be non-unique when storage sits "
                "at the margin (indifferent between charging and discharging), "
                "spike at empty/full state of charge, differ between the "
                "charge and discharge sides by the round-trip efficiency, and "
                "be shifted by end-of-horizon, rolling and inter-period "
                "(blended-weight) storage linking.",
    algebra="σ·dual(node_balance) / s / (timestep_weight · operational_discount_factor / period_share · branch_weight)",
    template="CUR/{A}",
)
ENERGY_HORIZON = Transform(
    "MWh", Semantics.HORIZON,
    "Energy over the represented horizon: each period's energy per year times its years represented, summed.",
    algebra="Σ_d years_represented · MWh_step · timestep_weight / period_share",
    template="{A}",
)
EMISSION_MT = Transform(
    "Mt", Semantics.HORIZON,
    "System CO2 emissions, total over the represented horizon (NOT per year).",
    description="System CO2 emissions summed across all periods, each scaled "
                "by its years_represented and converted tonnes→megatonnes — an "
                "undiscounted horizon total, not an annual rate.",
    algebra="Σ_periods(t/a · years_represented) / 1e6",
)
FACTOR = Transform(
    "", Semantics.RATIO,
    "Dimensionless discount factor (operational or investment).",
)
INVEST_COST_DISCOUNTED = Transform(
    "CUR/MW", Semantics.DISCOUNTED,
    "Discounted investment cost per MW of capacity (per MWh for storage nodes): the yearly annuity summed "
    "with the investment discount factors over the years of the lifetime inside the horizon.",
    algebra="annuity · Σ investment_discount_factor over the lifetime window",
    template="CUR/{R}", node_template="CUR/{A}",
)
YEARS = Transform(
    "a", Semantics.COUNT,
    "Calendar years the period represents (annualisation weight).",
)
SHARE_OF_YEAR = Transform(
    "", Semantics.RATIO,
    "Share of a year the realised period covers (the divisor that scales the per-period tables to a year).",
    algebra="complete hours of the period in the realising solve / 8760",
)
PRICE_RESERVE = Transform(
    "CUR/MWh", Semantics.PRICE,
    "Reserve price (dual of the reserve balance) — CUR per MW of reserve held "
    "for one hour.",
    algebra="dual(reserve_balance) / s / (step_duration · timestep_weight · operational_discount_factor / period_share "
            "· branch_weight)",
)
PRICE_CO2 = Transform(
    "CUR/t", Semantics.PRICE,
    "CO2 price (shadow price of the CO2 cap).",
    algebra="−dual(co2_max_annual) / s / operational_discount_factor",
)
# Investment duals carry the same convention as invest_cost: CUR/kW for
# units & connections (CUR/kWh for storage nodes).
DUAL_INVEST_KW = Transform(
    "CUR/kW", Semantics.PRICE,
    "Effective marginal system value of +1 unit of capacity "
    "(same convention as invest_cost).",
    algebra="dual(invest constraint) / entity_unitsize",
    template="CUR/{kR}",
)
DUAL_INVEST_KWH = Transform(
    "CUR/kWh", Semantics.PRICE,
    "Effective marginal system value of +1 unit of storage capacity "
    "(same convention as invest_cost).",
    template="CUR/{kA}",
)
INERTIA = Transform(
    "MW·s", Semantics.LEVEL,
    "Inertia provided (rotational energy) at the timestep.",
    algebra="online · unitsize · inertia_constant",
)
INERTIA_ANNUAL = Transform(
    "MW·s/a", Semantics.ANNUALIZED,
    "Inertia-constraint slack, scaled to a full-year equivalent.",
)
ONLINE_COUNT = Transform(
    "units", Semantics.LEVEL,
    "Number of online units at the timestep.",
)
ONLINE_AVG = Transform(
    "units", Semantics.AVERAGE,
    "Average number of online units over the period, weighted by what each time step stands for.",
    algebra="Σₜ(units · step_duration · timestep_weight) / period_share / 8760",
)
RESERVE_AVG = Transform(
    "MW", Semantics.AVERAGE,
    "Time-step-weighted average MW held over the period's realized steps.",
    algebra="Σₜ w·Δt·MW / Σₜ w·Δt over the realized steps where reserves were modelled (w = timestep_weight)",
)
RESERVE_REQUIREMENT_MW = Transform(
    "MW", Semantics.LEVEL,
    "Reserve requirement term of the group at the time step (MW held, not an energy).",
    algebra="the group's reserveBalance rows evaluated at the solution: need, counted reserve, shortfall",
)
RESERVE_REQUIREMENT_AVG = Transform(
    "MW", Semantics.AVERAGE,
    "Time-step-weighted average over the period's realized steps where reserves were modelled.",
    algebra="Σₜ w·Δt·X / Σₜ w·Δt (w = timestep_weight)",
)
RESERVE_REQUIREMENT_MAX = Transform(
    "MW", Semantics.LEVEL,
    "Largest value of the period's time steps (not weighted).",
    algebra="maxₜ X",
)
RESERVE_PROVIDER_MW = Transform(
    "MW", Semantics.LEVEL,
    "Counted reserve (× reliability) of the provider for the group at the time step.",
    algebra="v_reserve · unitsize · reliability",
)
ANGLE = Transform(
    "rad", Semantics.LEVEL,
    "DC voltage angle (Bθ formulation; reference node pinned to 0). Radians — "
    "flow = susceptance · Δangle with susceptance = base_MVA / reactance.",
)
SLACK_CAP_MARGIN = Transform(
    "MW", Semantics.LEVEL,
    "Capacity-margin slack — per-period MW shortfall (not annualized).",
)
CAPACITY_MARGIN_MW = Transform(
    "MW", Semantics.LEVEL,
    "Capacity-margin term of the group at its binding step (MW, not annualized).",
    algebra="the capacityMargin row's terms at the step with the largest deficit (requirement − counted)",
)
CAPACITY_MARGIN_PENALTY = Transform(
    "M CUR", Semantics.DISCOUNTED,
    "Penalty of the capacity-margin shortfall: shortfall · penalty_capacity_margin · 1000 · operational discount factor / 1e6, "
    "priced once per period.",
    algebra="shortfall · penalty_capacity_margin · 1000 · operational_discount_factor / 1e6",
)
CAPACITY_MARGIN_PRICE = Transform(
    "CUR/kW/a", Semantics.PRICE,
    "Shadow price of the capacity margin (equals penalty_capacity_margin while there is a shortfall).",
    algebra="Σₜ dual(capacityMargin) / s / (1000 · operational_discount_factor · branch_weight)",
)
# Sentinel: an output that is a pure membership/index set (no measures).
DIMENSION_TABLE = Transform(
    "", Semantics.DIMENSION,
    "Membership / index set — no measure columns.",
)


@dataclass(frozen=True)
class ColumnMeta:
    """Derived metadata for one output column."""

    name: str
    unit: str
    semantics: Semantics
    tooltip: str               # short, one-line.
    long: str = ""             # optional longer description (falls back to tooltip).
    formula: str = ""
    docs: str = ""

    def as_dict(self) -> dict[str, str]:
        return {
            "unit": self.unit,
            "semantics": self.semantics.value,
            "tooltip": self.tooltip,
            "long": self.long,
            "formula": self.formula,
            "docs": self.docs,
        }


# ── Per-column transform maps (for mixed-unit tables) ───────────────────────
# Some outputs hold columns of different units in one frame.  Their
# OUTPUT_TRANSFORM value is a {column_label: Transform} map instead of a single
# Transform; derive_column_meta applies the per-column entry (columns absent
# from the map fall back to a '*' default if present, else dimension).
_NODEGROUP_GDT_P = {
    '1. Loss of load': ENERGY_PERSTEP,
    '2. VRE generation': ENERGY_PERSTEP,
    '3. Excess load': ENERGY_PERSTEP,
    '4. Curtailed VRE': ENERGY_PERSTEP,
    # The inflow as given: already MWh per time step (inflow is an energy per
    # step), like the slack/VRE columns above, which are integrated to MWh/step.
    '5. Timestep inflow': ENERGY_PERSTEP,
    '6. Curtailed VRE of potential VRE': RATIO,
    '7. Annualized inflow': PREENERGY_ANNUAL,
    '8. VRE share of demand': RATIO,
}
_NODEGROUP_GD_P = {
    '1. Loss of load share': RATIO,
    '2. VRE share of demand': RATIO,
    '3. Excess load share': RATIO,
    '4. Curtailed VRE of demand': RATIO,
    '5. Annualized inflow': PREENERGY_ANNUAL,
    '6. Curtailed VRE of potential VRE': RATIO,
}
_NODEGROUP_G_P = {
    '1. Loss of load share': RATIO,
    '2. VRE share of demand': RATIO,
    '3. Excess load share': RATIO,
    '4. Curtailed VRE of demand': RATIO,
    '5. Inflow (horizon total)': ENERGY_HORIZON,
    '6. Curtailed VRE of potential VRE': RATIO,
}
#: The compliance fees of the user constraints (out_fees): the deviation in the constraint's own unit and its fee.
FEE_DEVIATION = Transform(
    "unit of the constraint", Semantics.LEVEL,
    "Deviation of the user constraint's left side from its constant on the side and tier (the constraint's unit).",
    algebra="vq_constraint_<side>",
)
FEE_DEVIATION_ANNUAL = Transform(
    "unit of the constraint/a", Semantics.ANNUALIZED,
    "Deviation of the user constraint over the period: a row per time step Σ deviation · step_duration · weight / "
    "period share (per year); a period row its own deviation (per year for period_total, else the constraint's "
    "unit).",
    algebra="Σₜ vq · Δt · w / period_share;  period row: vq",
)
FEE_COST_ANNUAL = Transform(
    "CUR/a", Semantics.ANNUALIZED,
    "Compliance fee of the deviation, per year (not discounted).",
    algebra="Σₜ deviation · fee · Δt · w / period_share;  period row: deviation · fee",
)
_FEE_DT = {'deviation': FEE_DEVIATION, 'cost': MONEY_PERSTEP}
_FEE_D = {'deviation': FEE_DEVIATION_ANNUAL, 'cost': FEE_COST_ANNUAL}
#: The compliance fees of the flow-group limits (out_fees): the deviation of the net flow into the group.
FLOWGROUP_FEE_DEVIATION = Transform(
    "MW", Semantics.LEVEL,
    "Net flow into the flow group above its max_instant_flow / below its min_instant_flow on the fee tier.",
    algebra="vq_instant_flow_<side>",
)
FLOWGROUP_FEE_DEVIATION_ANNUAL = Transform(
    "MWh/a", Semantics.ANNUALIZED,
    "Violation of the flow-group limit on the fee tier over the period, per year: an instant-flow row Σ deviation · "
    "step_duration · weight / period share; a cumulative-flow row the settled violation of the realized flow over "
    "the realized hours / period share.",
    algebra="Σₜ vq · Δt · w / period_share;  cumulative: settled MWh / period_share",
)
FLOWGROUP_FEE_COST_ANNUAL = Transform(
    "CUR/a", Semantics.ANNUALIZED,
    "Compliance fee of the violation, per year (not discounted).",
    algebra="Σₜ deviation · fee · Δt · w / period_share;  cumulative: settled MWh · fee / period_share",
)
_FLOWGROUP_FEE_DT = {'deviation': FLOWGROUP_FEE_DEVIATION, 'cost': MONEY_PERSTEP}
_FLOWGROUP_FEE_D = {'deviation': FLOWGROUP_FEE_DEVIATION_ANNUAL, 'cost': FLOWGROUP_FEE_COST_ANNUAL}
#: The compliance fees of the CO2 caps (out_fees): the settled excess emissions of the group.
CO2_FEE_DEVIATION_ANNUAL = Transform(
    "t/a", Semantics.ANNUALIZED,
    "CO2 emissions of the group above its cap on the fee tier, per year, settled from the realized emissions: "
    "co2_max_annual the excess over the realized part of the period / period share; co2_max_cumulative the excess over "
    "the horizon spread over the realized periods by their represented years, / years_represented.",
    algebra="annual: settled t / period_share;  cumulative: settled represented t / years_represented",
)
CO2_FEE_COST_ANNUAL = Transform(
    "CUR/a", Semantics.ANNUALIZED,
    "Compliance fee of the excess emissions, per year (not discounted).",
    algebra="settled t · fee / period_share;  cumulative: settled represented t · fee / years_represented",
)
_CO2_FEE_D = {'deviation': CO2_FEE_DEVIATION_ANNUAL, 'cost': CO2_FEE_COST_ANNUAL}
#: The compliance fees of the profiles (out_fees): the flow's deviation from its profile in MW (a storage state's in
#: MWh of level), and its fee.
PROFILE_FEE_DEVIATION = Transform(
    "MW (MWh on a state profile)", Semantics.LEVEL,
    "Deviation of the flow (storage level) from its profile × availability × capacity on the side and tier.",
    algebra="vq_profile_<flow|state>_<side> · unitsize;  determined: ±(PK − v_flow) · unitsize",
)
PROFILE_FEE_DEVIATION_ANNUAL = Transform(
    "MWh/a (MWh·h/a on a state profile)", Semantics.ANNUALIZED,
    "Deviation from the profile over the period: Σ deviation · step_duration · weight / period share (per year).",
    algebra="Σₜ deviation · Δt · w / period_share",
)
#: The reserve's part of both, where the fee also counts the reserve that the flow holds beyond its profile.
PROFILE_FEE_RESERVE = Transform(
    "MW", Semantics.LEVEL,
    "The part of the deviation that is reserve held beyond the profile (the flow's own deviation takes the cheapest tiers).",
    algebra="deviation − max(0, ±(v_flow − PK)) · unitsize, filled over the tiers",
)
PROFILE_FEE_RESERVE_ANNUAL = Transform(
    "MWh/a", Semantics.ANNUALIZED,
    "The part of the deviation that is reserve held beyond the profile, over the period (per year).",
    algebra="Σₜ reserve_deviation · Δt · w / period_share",
)
_PROFILE_FEE_DT = {'deviation': PROFILE_FEE_DEVIATION, 'cost': MONEY_PERSTEP, 'reserve_deviation': PROFILE_FEE_RESERVE,
                   'reserve_cost': MONEY_PERSTEP}
_PROFILE_FEE_D = {'deviation': PROFILE_FEE_DEVIATION_ANNUAL, 'cost': FEE_COST_ANNUAL,
                  'reserve_deviation': PROFILE_FEE_RESERVE_ANNUAL, 'reserve_cost': FEE_COST_ANNUAL}
_RESERVE_REQUIREMENT_D = {
    'requirement_avg': RESERVE_REQUIREMENT_AVG,
    'provided_avg': RESERVE_REQUIREMENT_AVG,
    'counted_avg': RESERVE_REQUIREMENT_AVG,
    'shortfall_avg': RESERVE_REQUIREMENT_AVG,
    'requirement_max': RESERVE_REQUIREMENT_MAX,
    'shortfall_max': RESERVE_REQUIREMENT_MAX,
}
#: N-1 security (out_n_1_security): the lines after their worst outage.
N_1_LOADING = Transform(
    "-", Semantics.RATIO,
    "Flow of the line after its worst outage divided by its rating after that outage; above 1 the network is not N-1 secure.",
    algebra="|flow_after| / rating_after",
)
N_1_AFTER_OUTAGE = Transform(
    "MW", Semantics.LEVEL,
    "Of the outage after which the line is fullest: the flow after it (from the first node to the second) and the rating after it.",
    algebra="own · flow + factor · flow of what fails;  share · post_outage_rating_ratio · availability · capacity",
)
N_1_OVERLOAD = Transform(
    "MW", Semantics.LEVEL,
    "Largest flow of the line above its rating after any one outage, which need not be the outage after which it is fullest.",
    algebra="max(0, max over outages of |flow_after| - rating_after)",
)
N_1_LOADING_MAX = Transform(
    "-", Semantics.RATIO,
    "Largest loading after an outage of the period's time steps.",
    algebra="maxₜ loading",
)
N_1_OVERLOAD_HOURS = Transform(
    "h/a", Semantics.ANNUALIZED,
    "Hours a year in which an outage would overload the line.",
    algebra="Σₜ (overload > 0) · step_duration · timestep_weight / period_share",
)
N_1_OVERLOAD_ENERGY = Transform(
    "MWh/a", Semantics.ANNUALIZED,
    "Overload that the model priced, summed over the period and scaled to a full year.",
    algebra="Σₜ (vq_n_1_overload_forward + vq_n_1_overload_back) · step_duration · timestep_weight / period_share",
)
N_1_WORST_OUTAGE = Transform(
    "-", Semantics.LEVEL,
    "The outage after which the line is fullest, and the outage with the largest overload (text).",
)
N_1_LOST = Transform(
    "MW", Semantics.LEVEL,
    "Power lost when the outage splits the network: the flow of what fails.",
)
N_1_LOST_MAX = Transform(
    "MW", Semantics.LEVEL,
    "Largest power lost by the outage in the period's time steps (not a sum).",
    algebra="maxₜ lost",
)
_N_1_LOADING_DT = {'*': N_1_AFTER_OUTAGE, 'loading': N_1_LOADING, 'overload': N_1_OVERLOAD}
_N_1_LOADING_D = {'loading_max': N_1_LOADING_MAX, 'overload_hours': N_1_OVERLOAD_HOURS, 'overload_energy': N_1_OVERLOAD_ENERGY}
_CAPACITY_MARGIN_D_G = {
    '*': CAPACITY_MARGIN_MW,
    'penalty_cost': CAPACITY_MARGIN_PENALTY,
    'capacity_price': CAPACITY_MARGIN_PRICE,
}
_FLOWGROUP_GD_P = {
    'cumulative_flow': ENERGY_ANNUAL,   # MWh/a: the period's energy scaled to a full year
    'average_flow': AVERAGE_MW,         # MW: the weighted time-average
}


# ── Per-output declaration ──────────────────────────────────────────────────
# Map each output key to the transform its measure columns underwent.  One line
# per output; the per-column expansion + tooltips are generated.  Seeded with
# the high-traffic outputs; extend as coverage grows (the CI ratchet enforces
# that no NEW output lands here undocumented).
OUTPUT_TRANSFORM: "dict[str, Transform | dict[str, Transform]]" = {
    # Costs
    "costs_dt_p": MONEY_PERSTEP,
    "annualized_costs_d_p": MONEY_ANNUAL,
    "costs_discounted_d_p": MONEY_DISCOUNTED,
    # Per-entity cost break-down (period level).  Category column VALUES are
    # the measures; the entity/period index levels auto-resolve to dimension.
    "cost_unit_annualized_d_ec": COST_ENTITY_ANNUAL,
    "cost_connection_annualized_d_ec": COST_ENTITY_ANNUAL,
    "cost_node_annualized_d_ec": COST_ENTITY_ANNUAL,
    "cost_storage_annualized_d_ec": COST_ENTITY_ANNUAL,
    "cost_group_annualized_d_ec": COST_ENTITY_ANNUAL,
    "cost_unit_discounted_d_ec": COST_ENTITY_DISCOUNTED,
    "cost_connection_discounted_d_ec": COST_ENTITY_DISCOUNTED,
    "cost_node_discounted_d_ec": COST_ENTITY_DISCOUNTED,
    "cost_storage_discounted_d_ec": COST_ENTITY_DISCOUNTED,
    "cost_group_discounted_d_ec": COST_ENTITY_DISCOUNTED,
    # Unit / connection flows
    "unit_outputNode_dt_ee": RATE,
    "unit_inputNode_dt_ee": RATE,
    "unit_outputNode_d_ee": ENERGY_ANNUAL,
    "unit_inputNode_d_ee": ENERGY_ANNUAL,
    "unit_outputs_cf_d_ee": CAPACITY_FACTOR,
    "unit_inputs_cf_d_ee": CAPACITY_FACTOR,
    "connection_cf_d_e": CAPACITY_FACTOR,
    "connection_dt_eee": RATE,
    "connection_d_eee": ENERGY_ANNUAL,
    "connection_leftward_dt_eee": RATE,
    "connection_rightward_dt_eee": RATE,
    "connection_losses_dt_eee": RATE,
    "connection_leftward_d_eee": ENERGY_ANNUAL,
    "connection_rightward_d_eee": ENERGY_ANNUAL,
    "connection_losses_d_eee": ENERGY_ANNUAL,
    # CO2
    "CO2_d": EMISSION_ANNUAL,
    "CO2_d_g": EMISSION_ANNUAL,
    "process_co2_d_eee": EMISSION_ANNUAL,
    "CO2__": EMISSION_MT,
    # Node / group flows
    "nodeGroup_flows_d_g": PREENERGY_ANNUAL,
    "nodeGroup_flows_d_gpe": PREENERGY_ANNUAL,
    # Inflow is an energy per time step (MWh per step, not a rate): the group
    # inflow sum and the node inflow are written as given.  sum_flow_t (gpe)
    # integrates its flow columns to MWh/step as well.
    "nodeGroup_flows_dt_g": ENERGY_PERSTEP,
    "nodeGroup_flows_dt_gpe": ENERGY_PERSTEP,
    "node_inflow__dt": ENERGY_PERSTEP,
    "storage_state_dt_e": STORAGE_STATE,
    "storage_state_rp_dt_e": STORAGE_STATE,
    "storage_plan_dt_ep": STORAGE_STATE,
    "storage_usage_dt_e": ENERGY_PERSTEP,
    "storage_flow_dt_ep": RATE,
    "storage_flow_d_ep": ENERGY_ANNUAL,
    "storage_node_flow_dt_ee": RATE,
    "storage_node_flow_d_eep": ENERGY_ANNUAL,
    "storage_slack_up_dt_e": RATE,
    "storage_slack_down_dt_e": RATE,
    "storage_slack_up_d_e": ENERGY_ANNUAL,
    "storage_slack_down_d_e": ENERGY_ANNUAL,
    # VRE shares + curtailment/potential.  NOTE: the *_d_ee curtailment and
    # potential are SUM-ONLY over the sample (per_period), NOT annualized —
    # unlike unit_outputNode_d_ee (see Task #4 / Stage-1 finding).
    "nodeGroup_VRE_share_d_g": RATIO,
    "nodeGroup_VRE_share_g": RATIO,
    "nodeGroup_VRE_share_dt_g": RATIO,
    "unit_VRE_potential_outputNode_dt_ee": RATE,
    "unit_curtailment_outputNode_dt_ee": RATE,
    "unit_VRE_potential_outputNode_d_ee": ENERGY_ANNUAL,
    "unit_curtailment_outputNode_d_ee": ENERGY_ANNUAL,
    "unit_curtailment_share_outputNode_dt_ee": RATIO,
    "unit_curtailment_share_outputNode_d_ee": RATIO,
    # Ramps
    "unit_ramp_inputs_dt_ee": RAMP,
    "unit_ramp_outputs_dt_ee": RAMP,
    # Node slacks (dt = MW at the timestep; d = annualized MWh/a — out_node:120-126)
    "node_slack_up_dt_e": RATE,
    "node_slack_down_dt_e": RATE,
    "node_slack_up_d_e": ENERGY_ANNUAL,
    "node_slack_down_d_e": ENERGY_ANNUAL,
    "nodeGroup_slack_nonsync_dt_g": RATE,
    "nodeGroup_slack_nonsync_d_g": ENERGY_ANNUAL,
    # Capacity (a stock, not a flow)
    "unit_capacity_ed_p": CAPACITY_MW,
    "connection_capacity_ed_p": CAPACITY_MW,
    "storage_capacity_ed_p": CAPACITY_MWH,
    "storage_flow_capacity_ed_p": CAPACITY_MW,
    "unit_cohort_capacity_ed_p": COHORT_CAPACITY_MW,
    "connection_cohort_capacity_ed_p": COHORT_CAPACITY_MW,
    "storage_cohort_capacity_ed_p": COHORT_CAPACITY_MWH,
    "unit_retirement_ed_p": RETIRED_CAPACITY_MW,
    "connection_retirement_ed_p": RETIRED_CAPACITY_MW,
    "storage_retirement_ed_p": RETIRED_CAPACITY_MWH,
    # Costs / factors
    "costs_discounted_p_": MONEY_DISCOUNTED,
    "discountFactors_d_p": FACTOR,
    "entity_annuity_d_p": INVEST_COST_DISCOUNTED,
    "years_represented__d": YEARS,
    "period_share_of_year__d": SHARE_OF_YEAR,
    # Start-ups
    "unit_startup_d_e": COUNT_ANNUAL,
    "connection_startup_d_e": COUNT_ANNUAL,
    "unit_startup_energy_dt_ee": ENERGY_PERSTEP,
    "unit_startup_energy_d_ee": PREENERGY_ANNUAL,
    # Prices / duals
    "node_prices_dt_e": PRICE_ENERGY,
    "node_prices_d_e": PRICE_ENERGY,
    "reserve_prices_dt_ppg": PRICE_RESERVE,
    "co2_price_annual_d_g": PRICE_CO2,
    "co2_price_cumulative_d_g": PRICE_CO2,
    "dual_invest_effective_unit_d_e": DUAL_INVEST_KW,
    "dual_invest_effective_connection_d_e": DUAL_INVEST_KW,
    "dual_invest_effective_storage_d_e": DUAL_INVEST_KWH,
    # Inertia (MW·s) + reserve provision + online counts
    "nodeGroup_inertia_dt_g": INERTIA,
    "nodeGroup_unit_node_inertia_dt_gee": INERTIA,
    "nodeGroup_inertia_largest_flow_dt_g": RATE,
    "nodeGroup_slack_inertia_dt_g": INERTIA,
    "nodeGroup_slack_inertia_d_g": INERTIA_ANNUAL,
    "process_reserve_upDown_node_dt_eppe": RATE,
    "process_reserve_average_d_eppe": RESERVE_AVG,
    "dc_angle_dt_e": ANGLE,
    "dc_angle_diff_dt_e": ANGLE,
    "n_1_loading_dt_e": _N_1_LOADING_DT,
    "n_1_loading_d_e": _N_1_LOADING_D,
    "n_1_worst_outage_dt_e": N_1_WORST_OUTAGE,
    "n_1_worst_outage_d_e": N_1_WORST_OUTAGE,
    "n_1_lost_dt_e": N_1_LOST,
    "n_1_lost_d_e": N_1_LOST_MAX,
    "unit_online_dt_e": ONLINE_COUNT,
    # The stages of a market design (out_market): what each stage fixed, its prices, the realization's deviation.
    "market_online_dt_e": ONLINE_COUNT,
    "market_flow_dt_eee": RATE,
    "market_reserve_dt_eppe": RATE,
    "market_prices_dt_e": PRICE_ENERGY,
    "market_imbalance_online_dt_e": ONLINE_COUNT,
    "market_imbalance_flow_dt_eee": RATE,
    "market_imbalance_reserve_dt_eppe": RATE,
    "unit_online_average_d_e": ONLINE_AVG,
    "connection_online_dt_e": ONLINE_COUNT,
    "connection_online_average_d_e": ONLINE_AVG,
    "flowGroup_gd_t": RATE,
    "nodeGroup_slack_reserve_dt_eeg": RATE,
    "nodeGroup_slack_reserve_d_eeg": ENERGY_ANNUAL,
    "nodeGroup_reserve_dt_eegp": RESERVE_REQUIREMENT_MW,
    "nodeGroup_reserve_d_eegp": _RESERVE_REQUIREMENT_D,
    "constraint_fee_dt_cstp": _FEE_DT,
    "constraint_fee_d_cstp": _FEE_D,
    "flowGroup_fee_dt_glstp": _FLOWGROUP_FEE_DT,
    "flowGroup_fee_d_glstp": _FLOWGROUP_FEE_D,
    "group_fee_d_glstp": _CO2_FEE_D,
    "profile_fee_dt_eefstp": _PROFILE_FEE_DT,
    "profile_fee_d_eefstp": _PROFILE_FEE_D,
    "nodeGroup_reserve_provider_dt_eegee": RESERVE_PROVIDER_MW,
    "nodeGroup_slack_capacity_margin_d_g": SLACK_CAP_MARGIN,
    "nodeGroup_capacity_margin_d_g": _CAPACITY_MARGIN_D_G,
    "nodeGroup_capacity_margin_entity_d_g": CAPACITY_MARGIN_MW,
    "group_co2_plan_dt_gp": EMISSION_CUMULATIVE,
    # Node balance tables.  _dt_ep is the un-integrated MW level (assembled
    # from raw flow_dt / inflow / slacks with no step_duration, like the dt
    # group flows); _d_ep integrates + annualizes to MWh/a.
    "node_dt_ep": RATE,
    "node_d_ep": ENERGY_ANNUAL,
    # Ramp envelope (calc_ramp_envelope) and the hours a year of each step (the ramp histogram weight).
    "node_ramp_envelope_dt_ep": RAMP_ROOM,
    "nodeGroup_ramp_envelope_dt_gp": RAMP_ROOM,
    "timestep_hours_dt": TIMESTEP_HOURS,
    "transition_hours_dt": TRANSITION_HOURS,
    # Mixed-unit tables — per-column transform maps.
    "nodeGroup_gdt_p": _NODEGROUP_GDT_P,
    "nodeGroup_gd_p": _NODEGROUP_GD_P,
    "nodeGroup_g_p": _NODEGROUP_G_P,
    "flowGroup_gd_p": _FLOWGROUP_GD_P,
    # Pure membership / index sets (no measure columns)
    "group_node": DIMENSION_TABLE,
    "group_process": DIMENSION_TABLE,
    "group_process_node": DIMENSION_TABLE,
    "timeline_breaks": DIMENSION_TABLE,
    "nodeGroupDispatch": DIMENSION_TABLE,
    "nodeGroupIndicators": DIMENSION_TABLE,
    "flowGroupIndicators": DIMENSION_TABLE,
    "connection_dc_power_flow": DIMENSION_TABLE,
    "node_dc_power_flow": DIMENSION_TABLE,
}

# Per-(output, column) formula overrides — only where a bespoke derivation
# string helps more than the transform's generic tooltip.
#: The event each investment-type cost line reports (per MW of the decision, × its MW; @ the period it is reported in).
_COST_LINE_FORMULAS: dict[str, str] = {
    "investment": "a_cap · Σ_service investment_discount_factor  @ start of operation",
    "replacement": "a_cap[g] · Σ_service(g) investment_discount_factor of a later reinvest_automatic plant  "
                   "@ its online period",
    "extension": "extension cost part of a_cap[x] · Σ_service(x) investment_discount_factor  @ the extension's start",
    "retirement": "pay · Σ paid years + D(d) · loan balance − a_cap · Σ_service investment_discount_factor  "
                  "@ retirement period d",
    "salvage": "−a_salv · Σ_service investment_discount_factor @ end of life (last period past the horizon; a "
               "reinvest_automatic plant's at its replacement; with the credits a retirement gives back) "
               "+ the salvage part of an extension's price @ its start − D(d) · net_salvage_value[d] · 1000 "
               "@ retirement period d",
    "investment pre-existing": "existing · a_cap[g] · investment_discount_factor of the replacement of existing "
                               "capacity  @ its online period",
    "salvage pre-existing": "−existing · a_salv · investment_discount_factor of existing capacity  @ its end of life",
}
FORMULA_OVERRIDE: dict[tuple[str, str], str] = {
    ("annualized_costs_d_p", "commodity_cost"):
        "Σₜ(costs__dt.commodity_cost) / complete_period_share_of_year / 1e6",
    **{("costs_discounted_d_p", line): formula + " / 1e6" for line, formula in _COST_LINE_FORMULAS.items()},
    **{("annualized_costs_d_p", line): "(" + formula + ") / investment_discount_factor[d] / 1e6"
       for line, formula in _COST_LINE_FORMULAS.items()},
}

DOCS_ANCHOR: dict[str, str] = {
    **{key: "results.html#n-1-security" for key in (
        "n_1_loading_dt_e", "n_1_loading_d_e", "n_1_worst_outage_dt_e", "n_1_worst_outage_d_e", "n_1_lost_dt_e", "n_1_lost_d_e")},
    **{f"{c}_{t}_ed_p": "results.html#capacity-by-cohort-and-retirements"
       for c in ("unit", "connection", "storage") for t in ("cohort_capacity", "retirement")},
    "annualized_costs_d_p": "results.html#costs",
    "costs_dt_p": "results.html#costs",
    "constraint_fee_dt_cstp": "results.html#compliance-fees",
    "constraint_fee_d_cstp": "results.html#compliance-fees",
    "flowGroup_fee_dt_glstp": "results.html#compliance-fees",
    "flowGroup_fee_d_glstp": "results.html#compliance-fees",
    "group_fee_d_glstp": "results.html#compliance-fees",
    "profile_fee_dt_eefstp": "results.html#compliance-fees",
    "profile_fee_d_eefstp": "results.html#compliance-fees",
    "cost_unit_annualized_d_ec": "results.html#cost-by-entity",
    "cost_connection_annualized_d_ec": "results.html#cost-by-entity",
    "cost_node_annualized_d_ec": "results.html#cost-by-entity",
    "cost_storage_annualized_d_ec": "results.html#cost-by-entity",
    "cost_group_annualized_d_ec": "results.html#cost-by-entity",
    "cost_unit_discounted_d_ec": "results.html#cost-by-entity",
    "cost_connection_discounted_d_ec": "results.html#cost-by-entity",
    "cost_node_discounted_d_ec": "results.html#cost-by-entity",
    "cost_storage_discounted_d_ec": "results.html#cost-by-entity",
    "cost_group_discounted_d_ec": "results.html#cost-by-entity",
    **{key: "results.html#storage-results" for key in (
        "storage_flow_dt_ep", "storage_flow_d_ep", "storage_node_flow_dt_ee", "storage_node_flow_d_eep",
        "storage_flow_capacity_ed_p", "storage_slack_up_dt_e",
        "storage_slack_down_dt_e", "storage_slack_up_d_e", "storage_slack_down_d_e")},
}
