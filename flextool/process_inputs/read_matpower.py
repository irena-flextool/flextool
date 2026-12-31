"""Parse MATPOWER .m case files and convert to FlexTool Spine DB.

This module provides:
- Dataclasses for MATPOWER bus, generator, branch and case data
- ``read_matpower(filepath)`` — parse a .m file into a ``MatpowerCase``
- ``create_flextool_db_from_matpower(case, db_path)`` — build a ready-to-solve
  FlexTool Spine DB from parsed MATPOWER data

The converter creates a DC-OPF-ready FlexTool database with:
- One commodity node per generator.  Its price is the linear cost coefficient of a polynomial ``gencost``
  (a quadratic term is dropped, with a warning) or the average slope of a piecewise-linear one (a warning
  names the generators).
- One unit per online generator with Pmax above 0 (constant_efficiency, efficiency=1.0, ``existing`` = Pmax);
  a ``Pmin`` above 0 becomes a lower-limit profile Pmin / Pmax on its output (MATPOWER's OPF keeps an online
  generator at or above Pmin); a negative ``Pmin`` is not imported, nor a dispatchable load (Pmax 0, Pmin below
  0): a warning names them.
- One node per bus (demand as negative inflow)
- One connection per in-service branch, ``line_<from>_<to>`` (a parallel branch ``line_<from>_<to>_2``, ...):
  ``existing`` = rateA, or for rateA 0 (MATPOWER: unlimited) the total of the generators' Pmax and the absolute
  demands, which no flow can reach; ``post_outage_rating_ratio`` = rateB / rateA where rateB is larger; ``reactance`` = x times the tap ratio (MATPOWER's DC model, ratio 0 = 1).
  FlexTool has no phase shifter: a branch with a phase shift angle is imported without it (a warning).
- A single AC network group with dc_power_flow_n_0
- A minimal single-timestep timeline for dispatch
"""
from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from spinedb_api import Array, DatabaseMapping, Map, import_data
from flextool.update_flextool.db_handle import open_database_mapping

from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.initialize_database import initialize_database
from flextool.sqlite_url import sqlite_url_string

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MATPOWER data structures
# ---------------------------------------------------------------------------

@dataclass
class MatpowerBus:
    """Single bus from mpc.bus matrix."""
    bus_id: int
    bus_type: int   # 1=PQ, 2=PV, 3=ref (slack)
    pd: float       # real power demand (MW)
    qd: float       # reactive power demand (MVAr) — unused for DC


@dataclass
class MatpowerGen:
    """Single generator from mpc.gen + mpc.gencost matrices."""
    bus: int
    pmax: float     # MW
    pmin: float     # MW
    status: int     # 1=online, 0=offline
    cost_coeffs: list[float] = field(default_factory=list)
    # Polynomial cost coefficients [c2, c1, c0] where cost = c2*P^2 + c1*P + c0
    cost_points: list[tuple[float, float]] = field(default_factory=list)
    # Piecewise-linear cost (gencost type 1): (P in MW, cost in CUR/h) points


@dataclass
class MatpowerBranch:
    """Single branch from mpc.branch matrix."""
    fbus: int
    tbus: int
    r: float        # resistance (p.u.)
    x: float        # reactance (p.u.)
    rate_a: float   # thermal limit (MVA), 0 = unlimited
    ratio: float    # transformer tap ratio (0 = line, nonzero = transformer)
    status: int     # 1=online
    shift: float = 0.0  # transformer phase shift angle (degrees)
    rate_b: float = 0.0   # short-term limit (MVA), 0 = not given


@dataclass
class MatpowerCase:
    """Complete parsed MATPOWER case."""
    name: str
    base_mva: float
    buses: list[MatpowerBus]
    generators: list[MatpowerGen]
    branches: list[MatpowerBranch]


# ---------------------------------------------------------------------------
# MATPOWER parser
# ---------------------------------------------------------------------------

def _strip_comments(text: str) -> str:
    """Remove MATLAB line comments (% ...) and inline comments."""
    lines = []
    for line in text.splitlines():
        # Remove everything after the first % that's not inside a string
        idx = line.find('%')
        if idx >= 0:
            line = line[:idx]
        lines.append(line)
    return '\n'.join(lines)


def _extract_matrix(text: str, name: str) -> list[list[float]]:
    """Extract a matrix block ``mpc.<name> = [ ... ];`` and parse rows.

    Each row is semicolon-terminated within the brackets.
    """
    # Match mpc.<name> = [ ... ];
    pattern = rf'mpc\.{name}\s*=\s*\[(.*?)\];'
    match = re.search(pattern, text, re.DOTALL)
    if not match:
        return []
    block = match.group(1)
    rows: list[list[float]] = []
    for row_str in block.split(';'):
        row_str = row_str.strip()
        if not row_str:
            continue
        values = row_str.split()
        rows.append([float(v) for v in values])
    return rows


def _extract_scalar(text: str, name: str) -> float | None:
    """Extract ``mpc.<name> = <value>;``."""
    pattern = rf'mpc\.{name}\s*=\s*([\d.eE+-]+)\s*;'
    match = re.search(pattern, text)
    if match:
        return float(match.group(1))
    return None


def _extract_function_name(text: str) -> str:
    """Extract the function name from ``function mpc = <name>``."""
    match = re.search(r'function\s+mpc\s*=\s*(\w+)', text)
    if match:
        return match.group(1)
    return "unknown_case"


def read_matpower(filepath: str | Path) -> MatpowerCase:
    """Parse a MATPOWER .m file and return a ``MatpowerCase``.

    Parameters
    ----------
    filepath : str or Path
        Path to the .m file.

    Returns
    -------
    MatpowerCase
        Parsed case with buses, generators, branches and cost data.
    """
    filepath = Path(filepath)
    raw_text = filepath.read_text(encoding='utf-8')
    text = _strip_comments(raw_text)

    case_name = _extract_function_name(text)
    base_mva = _extract_scalar(text, 'baseMVA')
    if base_mva is None:
        base_mva = 100.0

    # Parse bus data
    # Columns: bus_i, type, Pd, Qd, Gs, Bs, area, Vm, Va, baseKV, zone, Vmax, Vmin
    bus_rows = _extract_matrix(text, 'bus')
    buses = [
        MatpowerBus(
            bus_id=int(row[0]),
            bus_type=int(row[1]),
            pd=row[2],
            qd=row[3],
        )
        for row in bus_rows
    ]

    # Parse generator data
    # Columns: bus, Pg, Qg, Qmax, Qmin, Vg, mBase, status, Pmax, Pmin
    gen_rows = _extract_matrix(text, 'gen')
    generators = [
        MatpowerGen(
            bus=int(row[0]),
            pmax=row[8],     # Pmax is column 9 (0-indexed: 8)
            pmin=row[9],     # Pmin is column 10 (0-indexed: 9)
            status=int(row[7]),
        )
        for row in gen_rows
    ]

    # Parse generator cost data
    # Type 1 (piecewise linear): type, startup, shutdown, n, x1, y1, ..., xn, yn
    # Type 2 (polynomial): type, startup, shutdown, n, c(n-1), ..., c0
    gencost_rows = _extract_matrix(text, 'gencost')
    for i, row in enumerate(gencost_rows):
        if i < len(generators):
            cost_type = int(row[0])
            n = int(row[3])
            if cost_type == 2:
                generators[i].cost_coeffs = row[4:4 + n]  # c(n-1), c(n-2), ..., c0
            elif cost_type == 1:
                values = row[4:4 + 2 * n]
                generators[i].cost_points = list(zip(values[0::2], values[1::2]))
            else:
                raise ValueError(f"{filepath.name}: generator {i + 1} has gencost type {cost_type}; MATPOWER "
                                 "defines type 1 (piecewise linear) and 2 (polynomial)")

    # Parse branch data
    # Columns: fbus, tbus, r, x, b, rateA, rateB, rateC, ratio, angle, status, angmin, angmax
    branch_rows = _extract_matrix(text, 'branch')
    branches = [
        MatpowerBranch(
            fbus=int(row[0]),
            tbus=int(row[1]),
            r=row[2],
            x=row[3],
            rate_a=row[5],   # rateA is column 6 (0-indexed: 5)
            rate_b=row[6],
            ratio=row[8],    # ratio is column 9 (0-indexed: 8)
            status=int(row[10]),
            shift=row[9],    # angle is column 10 (0-indexed: 9)
        )
        for row in branch_rows
    ]

    return MatpowerCase(
        name=case_name,
        base_mva=base_mva,
        buses=buses,
        generators=generators,
        branches=branches,
    )


# ---------------------------------------------------------------------------
# FlexTool DB creation from MATPOWER data
# ---------------------------------------------------------------------------

def create_flextool_db_from_matpower(
    case: MatpowerCase,
    db_path: str,
    *,
    scenario_name: str = "dc_opf_test",
    alternative_name: str = "base",
    template_json: str | None = None,
    extensions: tuple[str, ...] | None = None,
) -> str:
    """Create a FlexTool Spine DB from parsed MATPOWER data.

    The DB is initialized from the FlexTool master template and then
    populated with entities/parameters for a single-timestep DC-OPF
    dispatch problem.

    Parameters
    ----------
    case : MatpowerCase
        Parsed MATPOWER case.
    db_path : str
        File path for the output .sqlite DB.  The database is built in ``<name>.import.sqlite`` next to it and
        replaces it only when every step succeeded: a failed import leaves *db_path* as it was.  A frozen
        database at *db_path* is refused (``FrozenTarget``).
    scenario_name : str
        Name for the scenario (default ``dc_opf_test``).
    alternative_name : str
        Name for the alternative (default ``base``).
    template_json : str or None
        Path to the FlexTool template JSON. If None, uses the default
        ``schemas/spinedb_schema.json`` relative to the project root.
    extensions : tuple of str or None
        The database extensions of the new database (``initialize_database``):
        ``None`` every extension, ``()`` core only.  Transfer physics is
        always installed: the case is a DC power flow.

    Returns
    -------
    str
        The ``sqlite:///`` URL for the created database.
    """
    from flextool.process_inputs.workbook_import import refuse_frozen_target

    if template_json is None:
        from flextool._resources import package_data_path
        template_json = str(package_data_path("schemas/spinedb_schema.json"))

    target = Path(db_path)
    refuse_frozen_target(target, "the MATPOWER case")
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.with_name(f"{target.stem}.import.sqlite")
    work.unlink(missing_ok=True)        # a leftover of an earlier failed import
    try:
        # Step 1: Initialize from template and migrate to latest schema
        if extensions is not None:
            extensions = tuple(sorted(set(extensions) | {"transfer_physics"}))
        initialize_database(template_json, str(work), extensions=extensions, verbose=False)
        migrate_database(str(work), keep_copy=False)

        work_url = sqlite_url_string(work)
        # Step 2: Add MATPOWER data and the scenario (the template already has the 'base' alternative)
        with open_database_mapping(work_url) as db:
            _add_matpower_data(db, case, alternative_name)
            _import_or_raise(
                db, "the scenario",
                scenarios=[(scenario_name, True)],
                scenario_alternatives=[(scenario_name, alternative_name)],
            )
            db.commit_session("Add MATPOWER case data")
        os.replace(work, target)
    finally:
        work.unlink(missing_ok=True)
    return sqlite_url_string(target)


def _import_or_raise(db: DatabaseMapping, what: str, **items: list) -> int:
    """``import_data`` of *items*; any error the database reports stops the import (``RuntimeError`` listing
    them: the case would be solved without the refused items)."""
    count, errors = import_data(db, **items)
    if errors:
        listed = "; ".join(str(err) for err in errors)
        raise RuntimeError(f"Failed to import {what} of the MATPOWER case ({len(errors)} errors): {listed}")
    return count


def _price(gen: MatpowerGen) -> float:
    """The marginal cost [CUR/MWh] of *gen*: the linear coefficient of a polynomial cost, the average slope of a
    piecewise-linear one (0 without a cost)."""
    if gen.cost_points:
        (x_first, y_first), (x_last, y_last) = gen.cost_points[0], gen.cost_points[-1]
        return (y_last - y_first) / (x_last - x_first) if x_last != x_first else 0.0
    if len(gen.cost_coeffs) >= 2:
        return gen.cost_coeffs[-2]  # [..., c1, c0]
    return 0.0


def _connection_names(branches: list[MatpowerBranch]) -> list[str]:
    """``line_<from>_<to>`` per branch; a later branch between the same buses (same direction) gets ``_2``,
    ``_3``, ... ."""
    seen: dict[tuple[int, int], int] = {}
    names = []
    for branch in branches:
        pair = (branch.fbus, branch.tbus)
        seen[pair] = seen.get(pair, 0) + 1
        base = f"line_{branch.fbus}_{branch.tbus}"
        names.append(base if seen[pair] == 1 else f"{base}_{seen[pair]}")
    return names


def _add_matpower_data(
    db: DatabaseMapping,
    case: MatpowerCase,
    alternative: str,
) -> None:
    """Populate a FlexTool DB with MATPOWER case entities and parameters."""
    entities: list[tuple] = []
    entity_alternatives: list[tuple] = []
    parameter_values: list[tuple] = []

    def add_entity(class_name: str, name: str | tuple) -> None:
        """Add an entity and its entity_alternative in one call."""
        entities.append((class_name, name))
        entity_alternatives.append((class_name, name, alternative, True))

    # Find the reference (slack) bus
    ref_bus_id: int | None = None
    for bus in case.buses:
        if bus.bus_type == 3:
            ref_bus_id = bus.bus_id
            break
    if ref_bus_id is None:
        # Fallback: use bus 1
        ref_bus_id = case.buses[0].bus_id if case.buses else 1

    # --- Bus nodes ---
    for bus in case.buses:
        node_name = f"bus_{bus.bus_id}"
        add_entity("node", node_name)

        # Enable node balance constraint
        parameter_values.append(("node", node_name, "node_type", "balance", alternative))

        if bus.pd != 0.0:
            # Negative inflow = demand in FlexTool
            parameter_values.append(("node", node_name, "inflow", -bus.pd, alternative))

        # Large penalties to avoid slack usage
        parameter_values.append(("node", node_name, "penalty_up", 100000.0, alternative))
        parameter_values.append(("node", node_name, "penalty_down", 100000.0, alternative))

    # --- Generators (only those with Pmax > 0 and status=1) ---
    averaged: list[str] = []
    quadratic: list[str] = []
    negative_pmin: list[str] = []
    loads: list[str] = []
    gen_index = 0
    for gen in case.generators:
        gen_index += 1
        if gen.pmax <= 0 or gen.status == 0:
            if gen.status != 0 and gen.pmin < 0.0:
                loads.append(f"gen {gen_index}")
            continue

        gen_name = f"gen_{gen_index}"
        commodity_node_name = f"commodity_gen{gen_index}"
        commodity_name = f"fuel_gen{gen_index}"
        bus_node_name = f"bus_{gen.bus}"

        price = _price(gen)
        if gen.cost_points:
            averaged.append(f"{gen_name} ({price:g} CUR/MWh)")
        if len(gen.cost_coeffs) >= 3 and any(c != 0.0 for c in gen.cost_coeffs[:-2]):
            quadratic.append(gen_name)

        # Commodity and commodity node.  The node must declare
        # ``node_type = "commodity"`` — otherwise FlexTool treats it as a
        # default ``none`` balance node with no source of inflow, and the
        # unit's input flow ends up served by ``vq_state_up`` slack at
        # the bus's ``penalty_up``.  See LATENT BUG B2.
        add_entity("commodity", commodity_name)
        add_entity("node", commodity_node_name)
        add_entity("commodity__node", (commodity_name, commodity_node_name))

        parameter_values.append((
            "node", commodity_node_name, "node_type", "commodity", alternative,
        ))

        # Set commodity price = marginal cost
        parameter_values.append(("commodity", commodity_name, "price", price, alternative))

        # Unit
        add_entity("unit", gen_name)
        add_entity("unit__inputNode", (gen_name, commodity_node_name))
        add_entity("unit__outputNode", (gen_name, bus_node_name))

        # Unit parameters
        parameter_values.append(("unit", gen_name, "existing", gen.pmax, alternative))
        parameter_values.append(("unit", gen_name, "conversion_method", "constant_efficiency", alternative))
        parameter_values.append(("unit", gen_name, "efficiency", 1.0, alternative))

        # Pmin: an online MATPOWER generator runs at or above it (no commitment), a floor on the output
        if gen.pmin > 0.0:
            profile_name = f"{gen_name}_pmin"
            add_entity("profile", profile_name)
            parameter_values.append(("profile", profile_name, "profile", min(gen.pmin / gen.pmax, 1.0), alternative))
            link = (gen_name, bus_node_name, profile_name)
            add_entity("unit__node__profile", link)
            parameter_values.append(("unit__node__profile", link, "profile_method", "lower_limit", alternative))
        elif gen.pmin < 0.0:
            negative_pmin.append(gen_name)

    if averaged:
        logger.warning("Piecewise-linear generator costs are imported as their average slope (FlexTool has a "
                       "constant marginal cost per generator): %s", ", ".join(averaged))
    if quadratic:
        logger.warning("The quadratic cost terms of %s are not imported (the price is the linear "
                       "coefficient)", ", ".join(quadratic))
    if loads:
        logger.warning("Generators with Pmax 0 and a negative Pmin (dispatchable loads) are not imported: %s",
                       ", ".join(loads))
    if negative_pmin:
        logger.warning("The negative Pmin of %s is not imported (the generators cannot consume)",
                       ", ".join(negative_pmin))

    # --- Branches / connections ---
    # rateA 0 is "unlimited" in MATPOWER.  FlexTool needs a capacity: no DC flow can exceed the total injection,
    # at most every generator's Pmax plus every demand.
    unlimited = (sum(g.pmax for g in case.generators if g.status != 0 and g.pmax > 0)
                 + sum(abs(b.pd) for b in case.buses))
    unrated: list[str] = []
    shifted: list[str] = []
    lower_rate_b: list[str] = []
    in_service = [b for b in case.branches if b.status == 1]
    for branch, conn_name in zip(in_service, _connection_names(in_service)):
        if branch.x == 0.0:
            # Zero reactance means infinite susceptance — skip
            logger.warning("Skipping branch %d-%d with zero reactance", branch.fbus, branch.tbus)
            continue

        from_node = f"bus_{branch.fbus}"
        to_node = f"bus_{branch.tbus}"

        add_entity("connection", conn_name)
        add_entity("connection__node__node", (conn_name, from_node, to_node))

        if branch.rate_a == 0.0:
            unrated.append(conn_name)
        capacity = branch.rate_a if branch.rate_a != 0.0 else unlimited
        # MATPOWER's DC model (makeBdc): susceptance 1 / (x * tap), tap = ratio (0 for a line: 1)
        reactance = branch.x * (branch.ratio if branch.ratio != 0.0 else 1.0)
        if branch.shift != 0.0:
            shifted.append(f"{conn_name} ({branch.shift:g} degrees)")
        parameter_values.append(("connection", conn_name, "existing", capacity, alternative))
        parameter_values.append(("connection", conn_name, "reactance", reactance, alternative))
        parameter_values.append(("connection", conn_name, "transfer_method", "regular", alternative))
        if branch.rate_b > branch.rate_a > 0.0:
            parameter_values.append(("connection", conn_name, "post_outage_rating_ratio", branch.rate_b / branch.rate_a,
                                     alternative))
        elif 0.0 < branch.rate_b < branch.rate_a:
            lower_rate_b.append(conn_name)
    if unrated:
        logger.warning("Branches with rateA 0 (unlimited in MATPOWER) get a capacity of %g MW, the total generation "
                    "capacity and demand, which no flow can reach: %s", unlimited, ", ".join(unrated))
    if lower_rate_b:
        logger.warning("The rateB of %s is below its rateA and is not imported (post_outage_rating_ratio is at least 1)",
                       ", ".join(lower_rate_b))
    if shifted:
        logger.warning("FlexTool has no phase shifter: the phase shift of %s is not imported (the DC flow is "
                       "computed without it)", ", ".join(shifted))

    # --- DC power flow group ---
    group_name = "ac_network"
    add_entity("group", group_name)

    for bus in case.buses:
        add_entity("group__node", (group_name, f"bus_{bus.bus_id}"))

    parameter_values.append(("group", group_name, "transfer_method", "dc_power_flow_n_0", alternative))
    parameter_values.append(("group", group_name, "base_MVA", case.base_mva, alternative))
    parameter_values.append(("group", group_name, "reference_node", f"bus_{ref_bus_id}", alternative))

    # --- Timeline / timeset / solve / model ---
    timeline_name = "tl_dispatch"
    timeset_name = "ts_dispatch"
    solve_name = "dispatch"
    model_name = "flexTool"
    period_name = "p1"

    # Timeline entity with a single 1-hour timestep
    add_entity("timeline", timeline_name)
    timestep_duration_map = Map(["t0001"], [1.0])
    parameter_values.append(("timeline", timeline_name, "timestep_duration", timestep_duration_map, alternative))

    # Timeset entity linking to the timeline
    add_entity("timeset", timeset_name)
    parameter_values.append(("timeset", timeset_name, "timeline", timeline_name, alternative))
    # timeset_duration: map from first timestep to count of steps
    timeset_duration_map = Map(["t0001"], [1.0])
    parameter_values.append(("timeset", timeset_name, "timeset_duration", timeset_duration_map, alternative))

    # Solve entity
    add_entity("solve", solve_name)
    # period_timeset: map period -> timeset
    period_timeset_map = Map([period_name], [timeset_name])
    parameter_values.append(("solve", solve_name, "period_timeset", period_timeset_map, alternative))
    parameter_values.append(("solve", solve_name, "solve_mode", "single_solve", alternative))
    # realized_periods
    realized_periods = Array([period_name])
    parameter_values.append(("solve", solve_name, "realized_periods", realized_periods, alternative))

    # Model entity
    add_entity("model", model_name)
    parameter_values.append(("model", model_name, "social_discount_rate", 0.0, alternative))
    # model.solves
    solves_array = Array([solve_name])
    parameter_values.append(("model", model_name, "solves", solves_array, alternative))

    # --- Import everything ---
    count = _import_or_raise(
        db, "the data",
        alternatives=[(alternative,)],
        entities=entities,
        entity_alternatives=entity_alternatives,
        parameter_values=parameter_values,
    )
    logger.info("Imported %d items into FlexTool DB", count)
