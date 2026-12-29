"""Ramp envelope: the room each node / dispatch node group has to change its supply toward the next step.

Row t of the tables is the transition t → t⁺ (t⁺ the unique realized successor of t, the inverse of
``s.ramp_link`` incl. the roll carry).  Per row and entity, in MW (``specs/ramp_envelope_final_spec.md`` §2):

* ``ramp_net_load`` = N(t⁺) − N(t), N = demand − Σ VRE potential (+ = more supply needed; the potential of a VRE
  unit that touches a storage node is left out, as its arcs are storage arcs); ``ramp_demand`` the same for the
  demand alone (demand = −inflow);
* ``units_up`` / ``units_down``, ``storage_up`` / ``storage_down``, ``vre_up`` / ``vre_down``,
  ``connections_up`` / ``connections_down``: the room toward t⁺ of the arcs at the entity in entity-supply MW,
  every band ≥ 0 and the down bands stored negative.

Every arc's room is computed raw first (may be negative: a forced movement), converted to the node's MW, and
clipped at 0 per arc last, before the arcs are summed into a band (§2.0): a forced movement of one arc never eats
another arc's room.  Rows without exactly one realized successor (the last step, a block end before a gap, a
branch point with several visible successors) are empty (NaN).

Unit arcs (§2.1-§2.2), in v_flow space then node MW::

    U   = (online(t⁺) − startup(t⁺)) · unitsize      units online in both steps (online processes)
        = capacity(d⁺)                                otherwise (incl. a solve that left online out), floor 0
    C   = κ(t⁺) · U    (κ the arc's maxFlow multiplier, capacity coefficient × availability)
        = min(κ_on(t⁺) · U, κ(t⁺) · capacity(d⁺))    online processes: κ_on the multiplier of the online rows
                                                     (maxFlow_online: capacity coefficient, no availability)
    L   = F(t⁺) · U    (F the floor per unit online)
    f₂  = f(t) − F(t) · unitsize · shutdown(t⁺)      (the stopping units' output is forced movement; on a link
                                                     carried from the previous roll f₂ = f: the model's carried
                                                     ramp row has no shut-down floor term)
    up_a   = min(C − f₂, ρ̄↑) − R↑(t⁺),   down_a = min(f₂ − L, ρ̄↓) − R↓(t⁺)
    ρ̄   = speed · 60 · (Δ + Δ⁺)/2 · c(t⁺) · U        for the arcs of the ramp-limit sets of the solve that
                                                     realized t⁺; in one period only where speed·60·(Δ+Δ⁺)/2 < 1
    R↑  = Σ_r reserve_up(sink) + φ · Σ_r reserve_down(source),  R↓ the mirror,  φ = 1/slope(t⁺) on a direct arc

Node conversion: an output arc counts ×1; an indirect unit's input arc flips direction (up_n = down_a, down_n =
up_a); a direct unit's input arc converts each step with its own slope and section (CHG-12)::

    up_n   = (slope(t) − slope(t⁺)) · f₂ + slope(t⁺) · down_a + (section(t) − section(t⁺)) · U
    down_n = (slope(t⁺) − slope(t)) · f₂ + slope(t⁺) · up_a  + (section(t⁺) − section(t)) · U

VRE arcs (an output with an ``upper_limit`` profile, §2.3) take C = pot(t⁺) and are measured against the
potential: vre_up = clip0(up_a − ΔP), vre_down = clip0(down_a + ΔP), ΔP = pot(t⁺) − pot(t); a VRE unit that touches
a storage node is in the storage band, without the potential shift.  Storage arcs (§2.4, processes between a
storage node S and the entity) are capped per S by the state of charge::

    up ≤ clip0(state⁻(t⁺)/Δ⁺ − D(t)) · η_out,   down ≤ clip0((capacity_S(d⁺) − state⁻(t⁺))/Δ⁺ + D(t)) / η_in

(state⁻(t⁺) the state that the storage balance starts t⁺ from, ``s.node_state_prev``: the end-of-step state of t,
or the step a binding method relinks t⁺ to, e.g. bind_within_timeblock at a timeblock's first step; the state of t
where t⁺ has no such link; D the net draw from S at t, η = 1/slope(t⁺) of the processes delivering from / to S).
Connections (§2.5) use the node-side range of their flow at t⁺, losses on the drawing side, with the reserve they
hold at the node::

    up = cap′ − f_in(t) − R↑_c,n(t⁺),   down = f_in(t) + cap′·slope(t⁺) − R↓_c,n(t⁺)
    cap′ = capacity(d⁺)·avail(t⁺), or min(units online in both steps · unitsize, capacity(d⁺)·avail(t⁺)) for an
    online connection

A coarse process (``processCoarse``) has one flow per coarse step: its room is 0 on the rows inside a coarse step,
and at a coarse step's last fine row ρ̄ uses the coarse step durations (the fine Δt⁺ when t⁺ is in no coarse step
of the process), and κ, F and c are the coarse steps' means
(``_ramp_inputs`` writes them to every fine step of the coarse step).  Node groups (``print_dispatch``) sum the arcs
at their non-storage members; a process with every node in the group is internal and counts 0; member storage
nodes count as outside (§2.7).  The arcs are summed into the entities with one membership-map sum (``np.add.at``)
per band and direction.

The arcs with ``conversion_flow_coeff = 0`` (``process_source_sink_uncapped``: outside every per-arc capacity and
ramp row) have no room of their own and are left out; a process that touches more than one storage node is in the
storage band without a state-of-charge cap (the cap is per storage node).

The rows are computed in blocks (the rows of a period, at most :data:`_BLOCK_ROWS` at a time): every row reads only
its own step and t⁺, so the blocks are independent and only block-size arrays of rows × arcs are held.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from flextool.process_outputs._solver_noise import snap_within
from flextool.result_table import ResultTable, labels_of_both, places_of

#: The bands of the envelope tables, in table order.
UP_BANDS = ("units_up", "storage_up", "vre_up", "connections_up")
DOWN_BANDS = ("units_down", "storage_down", "vre_down", "connections_down")
BANDS = ("ramp_net_load", "ramp_demand", *UP_BANDS, *DOWN_BANDS)
#: The ramp-limit sets (``_ramp_inputs.RAMP_LIMITS`` labels) per direction.
_LIMITS = {"up": ("sink_up", "source_up"), "down": ("sink_down", "source_down")}
#: The "storage node" of a process that touches several (no state-of-charge cap).
_SEVERAL = "\x00multi"
#: The most rows computed at a time.
_BLOCK_ROWS = 2048
_ARC = ["process", "source", "sink"]


class _Next:
    """The realized successor t⁺ of every row (spec §2.8): the inverse of ``s.ramp_link``; a row with no or with several successors
    has none."""

    def __init__(self, rows: pl.DataFrame, ramp_link: pl.DataFrame, ramp_carry: pl.DataFrame):
        self.rows = rows
        step, link = ["period", "time"], ["period", "time", "period_next", "time_next"]

        def links(frame: pl.DataFrame) -> pl.DataFrame:
            return frame.select(pl.col("period_previous").alias("period"), pl.col("time_previous").alias("time"),
                                pl.col("period").alias("period_next"), pl.col("time").alias("time_next"))

        every = links(ramp_link)
        found = rows.join(every.filter(~every.select(step).is_duplicated()), on=step, how="left", maintain_order="left")
        carried = found.join(links(ramp_carry).unique().with_columns(carried=True), on=link, how="left", maintain_order="left")
        #: The labels (period, time) of t⁺, null for a row without one.
        self.next = found.select(pl.col("period_next").alias("period"), pl.col("time_next").alias("time"))
        self.has = found["period_next"].is_not_null().to_numpy()
        #: Rows whose link is carried from the previous roll's last realized step (the model's carried ramp row).
        self.carried = carried["carried"].fill_null(False).to_numpy()
        #: Rows whose link stays inside one period and is not carried from a previous roll: the ramp limit
        #: applies there only where the ramp room per unit of capacity is below 1.
        self.in_period = (found["period_next"] == found["period"]).fill_null(False).to_numpy() & ~self.carried
        self._places: list[tuple[pl.DataFrame, tuple[pl.Series, pl.Series]]] = []

    def places(self, labels: pl.DataFrame) -> tuple[pl.Series, pl.Series]:
        """The places of the step t and of t⁺ of every row in the row labels of a table (by period: of their periods)."""
        for known, places in self._places:
            if known.equals(labels):
                return places
        places = (places_of(self.rows.select(labels.columns), labels), places_of(self.next.select(labels.columns), labels))
        self._places.append((labels, places))
        return places


class _At:
    """The columns *columns* (labels, in the order of the levels) of a table, read for a block of rows: :meth:`now` at the step t of
    each, :meth:`next` at t⁺; for a table by period at their periods.  NaN where the table has no such row, column or value."""

    def __init__(self, nx: _Next, table: ResultTable, columns: pl.DataFrame):
        self._table = table
        self._now, self._next = nx.places(table.rows)
        wanted = columns.rename(dict(zip(columns.columns, table.columns.columns, strict=True)))
        self._columns = places_of(wanted, table.columns)

    def now(self, rows: pl.Series) -> np.ndarray:
        return self._table.numbers(self._now[rows], self._columns)

    def next(self, rows: pl.Series) -> np.ndarray:
        return self._table.numbers(self._next[rows], self._columns)


def _known(nx: _Next, table: ResultTable, labels: pl.DataFrame) -> tuple[np.ndarray, _At]:
    """``(places in labels, those columns of the table)`` for the *labels* that *table* has as columns."""
    places = np.flatnonzero(_among(labels, table.columns))
    return places, _At(nx, table, labels[places])


@dataclass(frozen=True)
class _Block:
    """Rows that are computed together: their places among all rows, and what is known of each."""

    rows: pl.Series
    places: np.ndarray
    dur: np.ndarray
    dur_next: np.ndarray
    carried: np.ndarray
    in_period: np.ndarray


def _blocks(nx: _Next, dur: np.ndarray, dur_next: np.ndarray) -> list[_Block]:
    """The rows in blocks: those of each period (in row order), at most :data:`_BLOCK_ROWS` each."""
    of_periods = nx.rows.with_row_index("__row").group_by("period", maintain_order=True).agg("__row")["__row"]
    out = []
    for of_period in of_periods:
        for start in range(0, len(of_period), _BLOCK_ROWS):
            rows = of_period.slice(start, _BLOCK_ROWS)
            at = rows.to_numpy()
            out.append(_Block(rows, at, dur[at], dur_next[at], nx.carried[at], nx.in_period[at]))
    return out


def _among(labels: pl.DataFrame, known: pl.DataFrame) -> np.ndarray:
    """Per row of *labels* whether *known* has it (levels matched by their order)."""
    known = known.rename(dict(zip(known.columns, labels.columns, strict=True)))
    return labels.join(known.unique().with_columns(__known=True), on=labels.columns, how="left",
                       maintain_order="left")["__known"].is_not_null().to_numpy()


def _places_in(chosen: np.ndarray, wanted: np.ndarray, size: int) -> np.ndarray:
    """For each of the places *wanted* (below *size*) its position in the places *chosen*, −1 where it is not one of them."""
    position = np.full(size, -1)
    position[chosen] = np.arange(len(chosen))
    return position[wanted]


def _number_of(total: ResultTable, labels: pl.Series) -> np.ndarray:
    """The number that the total *total* (one row level) has for each of *labels*, NaN without one."""
    return total.numbers(places_of(labels.to_frame(total.rows.columns[0]), total.rows))[:, 0]


class _LeftOut:
    """Whether the solve that realized t⁺ of a row left the units online of a process out (``reduce_unit_detail_method``,
    ``s.reduced_cells``: the whole feature, or the feature for one process)."""

    def __init__(self, s, nx: _Next, procs: pl.Series):
        cells = getattr(s, "reduced_cells", None)
        self._width = len(procs)
        self._whole = cells.step_mask("online", nx.next).to_numpy() if cells else np.zeros(nx.rows.height, dtype=bool)
        # One mask per marker of a process left without online variables (the markers, not the data).
        self._one = [((procs == key[1]).arg_true().to_numpy(), cells.step_mask(key, nx.next).to_numpy()) for key in (cells.steps if cells else ())
                     if isinstance(key, tuple) and key[0] == "online"]

    def of(self, places: np.ndarray) -> np.ndarray:
        """``(rows, processes)`` for the rows at *places*."""
        out = np.zeros((len(places), self._width), dtype=bool, order="F")
        out |= self._whole[places][:, None]
        for columns, mask in self._one:
            out[:, columns] |= mask[places][:, None]
        return out


def _process_nodes(s) -> pl.DataFrame:
    """``(process, node, side)`` of every arc end that is a node (the process itself is not); side ``source`` /
    ``sink``.  A node on both sides of a process (a connection's ends) has a row per side."""
    return (pl.concat([s.process_source_sink.select("process", pl.col(side).alias("node"), pl.lit(side).alias("side")) for side in ("source", "sink")])
            .filter(pl.col("node") != pl.col("process")).unique(maintain_order=True))


def _clip0(values: np.ndarray) -> np.ndarray:
    """Per arc clip at 0, NaN (an arc missing from a solve: no room) as 0."""
    return np.where(values >= 0.0, values, 0.0)


def compute_ramp_envelope(par, s, v, r) -> None:
    """``r.node_ramp_envelope_dt_ep`` (node, band), ``r.nodeGroup_ramp_envelope_dt_gp`` (group, band),
    ``r.timestep_hours_dt`` (the hours a year each step stands for: Δt · timestep_weight / period share) and
    ``r.transition_hours_dt`` (the length (Δt + Δt⁺)/2 of each row's transition, h; empty without t⁺)."""
    rows = r.flow_dt.rows
    nx = _Next(rows, s.ramp_link, s.ramp_carry)
    now, after = nx.places(par.step_duration.rows)
    dur, dur_next = par.step_duration.numbers(now)[:, 0], par.step_duration.numbers(after)[:, 0]
    storage_nodes = s.node_state["node"].unique().to_list()
    is_store = pl.col("node").is_in(storage_nodes)
    env_nodes = labels_of_both(s.node_balance, s.node_balance_period).filter(~is_store)
    env_nodes = env_nodes.sort("node") if storage_nodes else env_nodes
    groups = s.nodeGroupDispatch
    members = s.group_node.join(groups, on="group", how="semi", maintain_order="left").filter(~is_store)
    entities = {"node": env_nodes["node"].to_list(), "group": groups["group"].to_list()}
    values = {kind: np.full((len(names), len(BANDS), rows.height), np.nan) for kind, names in entities.items()}

    shared = _Shared(par, s, v, r, nx, dur_next)
    ends = (_UnitArcs(par, s, r, nx, shared), _ConnectionEnds(par, s, r, nx, shared))
    meta = pl.concat([part.meta for part in ends])
    # Storage nodes have no envelope of their own: the arc ends at them are dropped.
    kept = np.flatnonzero(~meta["node"].is_in(storage_nodes).to_numpy())
    meta = meta[kept]
    membership = _membership(meta, env_nodes, members, _process_nodes(s))
    maps = {kind: _BandMaps(meta, membership[kind], names, par, s, nx, shared) for kind, names in entities.items() if names}
    for block in _blocks(nx, dur, dur_next):
        both = [part.rooms(block) for part in ends]
        # Clip per arc, last (spec §2.0); an arc missing from a solve has no room.
        up, down = (_clip0(np.concatenate([part[side] for part in both], axis=1)[:, kept]).T for side in (0, 1))
        del both
        for kind, of_kind in maps.items():
            for band, sums in of_kind.sums(up, down, block).items():
                values[kind][:, BANDS.index(band)][:, block.places] = sums
        del up, down

    lines = _lines(par, s, r, nx, dur, env_nodes, members)
    for kind, names in entities.items():
        for name, line in lines[kind].items():
            values[kind][:, BANDS.index(name)] = line.numbers(columns=places_of(pl.DataFrame({kind: names}, schema={kind: pl.String}), line.columns)).T
        values[kind][:, :, ~nx.has] = np.nan
        columns = pl.DataFrame({kind: names}, schema={kind: pl.String}).join(pl.DataFrame({"band": BANDS}), how="cross", maintain_order="left_right")
        out = ResultTable.of_matrix(rows, columns, values.pop(kind).reshape(columns.height, rows.height))
        setattr(r, "node_ramp_envelope_dt_ep" if kind == "node" else "nodeGroup_ramp_envelope_dt_gp", out)

    weight, share = par.timestep_weight, par.complete_period_share_of_year
    hours = dur * weight.numbers(nx.places(weight.rows)[0])[:, 0] / share.numbers(nx.places(share.rows)[0])[:, 0]
    r.timestep_hours_dt = ResultTable.of_matrix(rows, pl.DataFrame({"param": ["timestep_hours"]}), hours[None])
    # The length of each row's transition, (Δt + Δt⁺)/2 (the ramp histogram's rate is the line over it).
    transition = np.where(nx.has, (dur + dur_next) / 2.0, np.nan)
    r.transition_hours_dt = ResultTable.of_matrix(rows, pl.DataFrame({"param": ["transition_hours"]}), transition[None])


class _Shared:
    """What the units, the connections and the storages all read: the reserves at each ``(process, updown, node)``, the ramp
    speeds per ramp-limit set (``par.process_ramp_limit`` at the solve that realized each row's t⁺), the noise thresholds at t⁺ and
    the state-of-charge rooms of the storage nodes."""

    def __init__(self, par, s, v, r, nx: _Next, dur_next: np.ndarray):
        self.reserves = r.reserves_dt.sum_columns(["process", "updown", "node"])
        thresholds = r.step_thresholds_dt.numbers(nx.places(r.step_thresholds_dt.rows)[1])
        #: family -> its threshold at t⁺ of every row (0 where it has none).
        self.thresholds = dict(zip(r.step_thresholds_dt.columns.to_series(), np.nan_to_num(thresholds).T, strict=True))
        self._limits = par.process_ramp_limit
        solve = nx.next.join(s.solve_period_time, on=["period", "time"], how="left", maintain_order="left").select("solve", "period")
        self._limit_rows = places_of(solve, self._limits.rows)
        self.storage = _storage_state(par, s, v, r, nx, dur_next, self.thresholds["v_state"])

    def speeds(self, label: str, arcs: pl.DataFrame):
        """``(places in arcs, block -> rows × those arcs)``: the ramp speeds of the ramp-limit set *label* toward t⁺, NaN where the solve
        that realized t⁺ has no such limit (or no t⁺)."""
        limits = self._limits.where(columns=pl.col("limit") == label).with_levels(**{level: level for level in _ARC})
        places = np.flatnonzero(_among(arcs, limits.columns))
        columns = places_of(arcs[places], limits.columns)
        return places, lambda block: limits.numbers(self._limit_rows[block.rows], columns)


class _UnitArcs:
    """The arcs of the units (labels prepared once) and their raw node rooms per block (:meth:`rooms`).  ``meta``: one row per
    contribution (process, node, band, storage).  Full ``rows × arcs`` arrays only for the flow, the capacity and the two rooms; every
    other attribute on the columns that have it."""

    def __init__(self, par, s, r, nx: _Next, shared: _Shared):
        arcs = (s.process_source_sink.select(_ARC).join(s.process_unit, on="process", how="semi", maintain_order="left")
                .join(s.process_source_sink_uncapped, on=_ARC, how="anti", maintain_order="left"))
        process, source, sink = (arcs[level] for level in _ARC)
        procs = arcs.select("process")
        self.n_arcs = arcs.height
        is_in = (sink == process).to_numpy()
        self.thresholds = shared.thresholds
        self.in_idx, self.sink_idx = np.flatnonzero(is_in), np.flatnonzero(~is_in)
        self.direct = np.flatnonzero(((source != process) & (sink != process)).to_numpy())

        # f: the arc's v_flow in MW — a direct unit's single flow is its output (flow_dt at the sink).
        keys = arcs.select("process", pl.when(pl.col("sink") == pl.col("process")).then("source").otherwise("process").alias("source"), "sink")
        self.flow, self.flow_floor = _At(nx, r.flow_dt, keys), _At(nx, r.flow_floor_dt, keys)
        self.unitsize = _number_of(par.entity_unitsize, process)
        self.built, self.built_floor = _At(nx, r.entity_all_capacity, procs), _At(nx, r.capacity_floor_d, procs)
        self.on_pos = np.flatnonzero(_among(procs, s.process_online))
        on_procs = procs[self.on_pos]
        self.online, self.startup, self.shutdown = (_At(nx, table, on_procs) for table in (r.process_online_dt, r.process_startup_dt, r.process_shutdown_dt))
        self.left_out = _LeftOut(s, nx, on_procs["process"])
        self.fl_pos, self.floor = _known(nx, par.process_arc_floor_share_dt, arcs)
        self.k_pos, self.kappa = _known(nx, par.process_arc_cap_coef_dt, arcs)
        self.ko_pos, self.kappa_on = _known(nx, par.process_arc_online_cap_coef_dt, arcs)

        # The potential frame applies to the VRE arcs of the VRE band only: a VRE unit that touches a storage node is
        # in the storage band.
        arc_storage = _storage_of(s, process)
        to_node = arcs.select("process", pl.col("sink").alias("node"))
        self.vre_pos = np.flatnonzero(_among(to_node, r.potentialVREgen_dt.columns) & ~is_in)
        self.shift_pos = self.vre_pos[(arc_storage == "").to_numpy()[self.vre_pos]]
        self.shift_in_vre = _places_in(self.vre_pos, self.shift_pos, self.n_arcs)
        self.pot, self.pot_floor = (_At(nx, table, to_node[self.vre_pos]) for table in (r.potentialVREgen_dt, r.potentialVREgen_floor_dt))

        # Coarse processes, and the ramp caps of the ramp-limit sets of the solve that realized t⁺.
        coarse = par.process_coarse_step_duration_dt
        self.co_pos = np.flatnonzero(_among(procs, coarse.columns))
        self.coarse_dur, self.coarse_last = (_At(nx, table, procs[self.co_pos]) for table in (coarse, par.process_coarse_step_last_dt))
        self.limits = []
        for direction, labels in _LIMITS.items():
            for label in labels:
                places, speed = shared.speeds(label, arcs)
                if len(places):
                    coef = _At(nx, par.process_ramp_cap_coef_dt, arcs[places].with_columns(limit=pl.lit(label)))
                    self.limits.append((direction, places, speed, coef, _places_in(self.co_pos, places, self.n_arcs)))

        # Reserve held at t⁺ toward each direction of the arc: R↑ = up at the sink + φ · down at the source, R↓ the
        # mirror; φ = 1/slope(t⁺) on a direct arc.
        self.slope = _At(nx, par.process_slope, procs[self.direct])
        self.held = []
        for direction, updown, side in (("up", "up", "sink"), ("up", "down", "source"), ("down", "down", "sink"), ("down", "up", "source")):
            places, held = _known(nx, shared.reserves, arcs.select("process", pl.lit(updown).alias("updown"), pl.col(side).alias("node")))
            if len(places):
                self.held.append((direction, places, held, _places_in(self.direct, places, self.n_arcs) if side == "source" else None))

        # The section of the direct units with a minimum load.
        with_section = s.process__ct_method.filter(pl.col("method") == "min_load_efficiency").select("process")
        self.sec_pos = np.flatnonzero(_among(procs[self.direct], with_section))
        self.sec_on = _places_in(self.on_pos, self.direct[self.sec_pos], self.n_arcs)
        self.section = _At(nx, par.process_section, procs[self.direct[self.sec_pos]])

        end_arc = np.concatenate([self.sink_idx, self.in_idx, self.direct])
        self.end_in_coarse = _places_in(self.co_pos, end_arc, self.n_arcs)
        vre_end = np.zeros(len(end_arc), dtype=bool)
        vre_end[_places_in(self.sink_idx, self.shift_pos, self.n_arcs)] = True
        self.meta = pl.DataFrame({
            "process": process[end_arc], "node": pl.concat([sink[self.sink_idx], source[self.in_idx], source[self.direct]]),
            "vre": pl.Series(vre_end), "storage": arc_storage[end_arc]}).select(
                "process", "node", pl.when(pl.col("storage") != "").then(pl.lit("storage")).when("vre").then(pl.lit("vre")).otherwise(pl.lit("units"))
                .alias("band"), "storage")

    def rooms(self, block: _Block) -> tuple[np.ndarray, np.ndarray]:
        """``(up, down)``, ``rows × contributions``."""
        rows = block.rows
        n_rows, unitsize = len(rows), self.unitsize
        shape = (n_rows, self.n_arcs)
        thresholds = {family: values[block.places] for family, values in self.thresholds.items()}
        f2 = np.nan_to_num(self.flow.now(rows))
        # The floors (_solver_noise) of the flow and of the capacity terms, for the rooms below.
        ff2 = np.nan_to_num(self.flow_floor.now(rows))

        # U: units online in both steps (online processes not left out by the solve that realized t⁺), else the
        # built capacity at d⁺.
        built = self.built.next(rows)
        cap_u = built.copy()
        f_built = np.nan_to_num(self.built_floor.next(rows))
        f_cap_u = f_built.copy()
        online = np.zeros(shape, dtype=bool, order="F")
        on_pos, on, shutdown_next, units_both = self.on_pos, None, None, None
        if len(on_pos):
            online_next = self.online.next(rows)
            startup_next = np.nan_to_num(self.startup.next(rows))
            shutdown_next = np.nan_to_num(self.shutdown.next(rows))
            on = ~np.isnan(online_next) & ~self.left_out.of(block.places)
            online[:, on_pos] = on
            units_both = np.where(on, online_next - startup_next, 0.0)
            cap_u[:, on_pos] = np.where(on, units_both * unitsize[on_pos], cap_u[:, on_pos])
            unit_floor = thresholds["v_online_linear"] + thresholds["v_startup_linear"]
            f_cap_u[:, on_pos] = np.where(on, unit_floor[:, None] * np.abs(unitsize[on_pos]), f_cap_u[:, on_pos])
            # A link carried from the previous roll: the model's carried ramp row has no shut-down floor term
            # (core._ramp._eq_ramp: F[d′,t′] → 0), so the stopping units' output stays in f₂ there.
            shutdown_next = np.where(on & ~block.carried[:, None], shutdown_next, 0.0)
            del online_next, startup_next

        # Floor F (online only): the stopping units are taken at F(t) (f₂), the floor toward t⁺ is F(t⁺)·U.
        fl_pos, low = self.fl_pos, None
        if len(fl_pos):
            fl_on = online[:, fl_pos]
            floor_now = np.where(fl_on, np.nan_to_num(self.floor.now(rows)), 0.0) * unitsize[fl_pos]
            floor_next = np.where(fl_on, np.nan_to_num(self.floor.next(rows)), 0.0)
            if len(on_pos):
                shutdown = np.zeros(shape, order="F")
                shutdown[:, on_pos] = shutdown_next
                f2[:, fl_pos] -= floor_now * shutdown[:, fl_pos]
                del shutdown
            ff2[:, fl_pos] += np.abs(floor_now) * thresholds["v_shutdown_linear"][:, None]
            low = floor_next * cap_u[:, fl_pos]
            f_low = np.abs(floor_next) * f_cap_u[:, fl_pos]
            del floor_now, floor_next

        # C = κ(t⁺)·U, for the units online min(κ_on(t⁺)·U, κ(t⁺)·capacity(d⁺)); a VRE arc's capacity toward t⁺ is its
        # potential at t⁺.
        kappa_all = np.ones(shape, order="F")
        kappa_all[:, self.k_pos] = np.nan_to_num(self.kappa.next(rows), nan=1.0)
        cap = cap_u * kappa_all
        f_cap = f_cap_u * np.abs(kappa_all)
        if online.any():
            kappa_on = np.ones(shape, order="F")
            kappa_on[:, self.ko_pos] = np.nan_to_num(self.kappa_on.next(rows), nan=1.0)
            cap = np.where(online, np.minimum(cap_u * kappa_on, built * kappa_all), cap)
            f_cap = np.where(online, f_cap_u * np.abs(kappa_on) + f_built * np.abs(kappa_all), f_cap)
            del kappa_on
        del online, kappa_all, built, f_built
        vre_pos, shift_pos, delta_p = self.vre_pos, self.shift_pos, None
        if len(vre_pos):
            pot_next, f_pot_next = np.nan_to_num(self.pot.next(rows)), np.nan_to_num(self.pot_floor.next(rows))
            cap[:, vre_pos], f_cap[:, vre_pos] = pot_next, f_pot_next
            if len(shift_pos):
                at = self.shift_in_vre
                delta_p = pot_next[:, at] - np.nan_to_num(self.pot.now(rows))[:, at]
                f_delta = f_pot_next[:, at] + np.nan_to_num(self.pot_floor.now(rows))[:, at]
            del pot_next, f_pot_next

        # The rooms are differences of model quantities: 0 within the floors of the operands (_solver_noise).
        f_up = f_cap + ff2
        up_a = snap_within(cap - f2, f_up)
        down_a = f2.copy()
        f_down = ff2
        if low is not None:
            f_down[:, fl_pos] += f_low
            down_a[:, fl_pos] = snap_within(down_a[:, fl_pos] - low, f_down[:, fl_pos])
        del cap, low, f_cap

        # Coarse processes: the coarse step durations in ρ̄; no room on the rows inside a coarse step.
        rate_row = 60.0 * (block.dur + block.dur_next) / 2.0
        inside = None
        if len(self.co_pos):
            cdur_now, cdur_next, last = self.coarse_dur.now(rows), self.coarse_dur.next(rows), self.coarse_last.now(rows)
            coarse_cell = ~np.isnan(cdur_now)
            # A t⁺ outside every coarse step of the process (e.g. a solve that keeps it fine) counts its fine Δt⁺.
            cdur_next = np.where(np.isnan(cdur_next), block.dur_next[:, None], cdur_next)
            coarse_rate = np.where(coarse_cell, 60.0 * (cdur_now + cdur_next) / 2.0, rate_row[:, None])
            inside = coarse_cell & (last == 0.0)
            del cdur_now, cdur_next, last, coarse_cell

        # Ramp caps: min with the capacity room, per direction.
        target = {"up": up_a, "down": down_a}
        for direction, places, speeds, coef, in_coarse in self.limits:
            speed = speeds(block)
            rate = np.repeat(rate_row[:, None], len(places), axis=1)
            if inside is not None:
                hit = in_coarse >= 0
                rate[:, hit] = coarse_rate[:, in_coarse[hit]]
            room = speed * rate
            applies = ~np.isnan(speed) & (~block.in_period[:, None] | (room < 1.0))
            limit = np.where(applies, room * np.nan_to_num(coef.next(rows), nan=1.0) * cap_u[:, places], np.nan)
            target[direction][:, places] = np.fmin(target[direction][:, places], limit)
            del speed, rate, room, applies, limit
        del cap_u

        slope_next = np.nan_to_num(self.slope.next(rows), nan=1.0)
        for direction, places, reserve, in_direct in self.held:
            held = np.nan_to_num(reserve.next(rows))
            if in_direct is not None:
                hit = in_direct >= 0
                held[:, hit] = held[:, hit] / slope_next[:, in_direct[hit]]
            target[direction][:, places] -= held

        # Node rooms per arc end: an output ×1 (a VRE output measured against its potential), an indirect unit's
        # input flipped, a direct unit's input converted with the slope and section of each step.
        sink_idx, in_idx, direct = self.sink_idx, self.in_idx, self.direct
        sink_up, sink_down = up_a[:, sink_idx], down_a[:, sink_idx]
        if delta_p is not None:
            at = _places_in(sink_idx, shift_pos, self.n_arcs)
            sink_up[:, at] = snap_within(sink_up[:, at] - delta_p, f_up[:, shift_pos] + f_delta)
            sink_down[:, at] = snap_within(sink_down[:, at] + delta_p, f_down[:, shift_pos] + f_delta)
        del f_up, f_down, ff2
        slope_now = np.nan_to_num(self.slope.now(rows), nan=1.0)
        direct_up = (slope_now - slope_next) * f2[:, direct] + slope_next * down_a[:, direct]
        direct_down = (slope_next - slope_now) * f2[:, direct] + slope_next * up_a[:, direct]
        if len(self.sec_pos) and len(on_pos):
            hit = self.sec_on >= 0
            sec_units = np.zeros((n_rows, len(self.sec_pos)), order="F")
            sec_units[:, hit] = units_both[:, self.sec_on[hit]] * unitsize[direct[self.sec_pos][hit]]
            sec_now, sec_next = np.nan_to_num(self.section.now(rows)), np.nan_to_num(self.section.next(rows))
            direct_up[:, self.sec_pos] += (sec_now - sec_next) * sec_units
            direct_down[:, self.sec_pos] += (sec_next - sec_now) * sec_units
        del f2, slope_now, slope_next

        up = np.concatenate([sink_up, down_a[:, in_idx], direct_up], axis=1)
        down = np.concatenate([sink_down, up_a[:, in_idx], direct_down], axis=1)
        if inside is not None:
            hit = np.flatnonzero(self.end_in_coarse >= 0)
            cells = inside[:, self.end_in_coarse[hit]]
            up[:, hit] = np.where(cells, 0.0, up[:, hit])
            down[:, hit] = np.where(cells, 0.0, down[:, hit])
        return up, down


def _storage_of(s, procs: pl.Series) -> pl.Series:
    """The storage node of each process in *procs* (``""`` for none; :data:`_SEVERAL` for a process that touches more than
    one storage node: storage band without a state-of-charge cap)."""
    ends = _process_nodes(s).select("process", "node").unique(maintain_order=True).join(s.node_state, on="node", how="semi", maintain_order="left")
    of_process = ends.group_by("process", maintain_order=True).agg(
        pl.when(pl.len() == 1).then(pl.col("node").first()).otherwise(pl.lit(_SEVERAL)).alias("storage"))
    return procs.to_frame("process").join(of_process, on="process", how="left", maintain_order="left")["storage"].fill_null("")


class _ConnectionEnds:
    """The ends (process, node) of the connections and their raw node rooms per block, as :class:`_UnitArcs`."""

    def __init__(self, par, s, r, nx: _Next, shared: _Shared):
        ends = (_process_nodes(s).select("process", "node").unique(maintain_order=True)
                .join(s.process_connection, on="process", how="semi", maintain_order="left"))
        conn = ends.select("process")
        self.n_ends = ends.height
        # The flow into each end: the left ends, then the right ones that are not a left end.
        into = r.connection_to_left_node__dt.beside(r.connection_to_right_node__dt)
        self.flow = _At(nx, into.at_columns(pl.arange(into.columns.height, eager=True).filter(into.columns.select(pl.struct(pl.all()).is_first_distinct()).to_series())), ends)
        # The floor of each end's flow (_solver_noise): the floors of its two directions.
        floors = r.flow_floor_dt.where(columns=pl.col("process").is_in(conn["process"].unique().to_list()))
        at_ends = [floors.sum_columns(["process", side]).with_levels(process="process", node=side) for side in ("source", "sink")]
        self.flow_floor = _At(nx, at_ends[0].beside(at_ends[1]).sum_columns(["process", "node"]), ends)
        self.unitsize = _number_of(par.entity_unitsize, ends["process"])
        self.online, self.startup = _At(nx, r.process_online_dt, conn), _At(nx, r.process_startup_dt, conn)
        self.with_online, self.left_out = _among(conn, s.process_online), _LeftOut(s, nx, ends["process"])
        self.built, self.built_floor = _At(nx, r.entity_all_capacity, conn), _At(nx, r.capacity_floor_d, conn)
        self.availability, self.slope = _At(nx, par.process_availability, conn), _At(nx, par.process_slope, conn)
        self.reserve_up, self.reserve_down = (
            _At(nx, shared.reserves, ends.select("process", pl.lit(updown).alias("updown"), "node")) for updown in ("up", "down"))
        self.coarse_last = _At(nx, par.process_coarse_step_last_dt, conn)
        self.thresholds = shared.thresholds

        # The far end: a storage node puts the connection in the storage band.
        far = (ends.join(ends.rename({"node": "storage"}), on="process", maintain_order="left_right").filter(pl.col("node") != pl.col("storage"))
               .join(s.node_state.rename({"node": "storage"}), on="storage", how="semi", maintain_order="left")
               .unique(["process", "node"], keep="first", maintain_order=True))
        self.meta = (ends.join(far, on=["process", "node"], how="left", maintain_order="left").with_columns(pl.col("storage").fill_null(""))
                     .select("process", "node", pl.when(pl.col("storage") != "").then(pl.lit("storage")).otherwise(pl.lit("connections")).alias("band"),
                             "storage"))

    def rooms(self, block: _Block) -> tuple[np.ndarray, np.ndarray]:
        """``(up, down)``, ``rows × ends``."""
        rows = block.rows
        if not self.n_ends:
            return np.zeros((len(rows), 0), order="F"), np.zeros((len(rows), 0), order="F")
        thresholds, size = {family: values[block.places][:, None] for family, values in self.thresholds.items()}, np.abs(self.unitsize)
        f_in, f_f_in = np.nan_to_num(self.flow.now(rows)), np.nan_to_num(self.flow_floor.now(rows))
        online_next, startup_next = self.online.next(rows), np.nan_to_num(self.startup.next(rows))
        online = self.with_online & ~np.isnan(online_next) & ~self.left_out.of(block.places)
        built, avail = self.built.next(rows), np.nan_to_num(self.availability.next(rows), nan=1.0)
        # Availability derates the built capacity; the units online have their full capacity (maxFlow_online).
        cap = np.where(online, np.minimum((online_next - startup_next) * self.unitsize, built * avail), built * avail)
        f_built = np.nan_to_num(self.built_floor.next(rows)) * np.abs(avail)
        f_cap = np.where(online, (thresholds["v_online_linear"] + thresholds["v_startup_linear"]) * size + f_built, f_built)
        f_res = thresholds["v_reserve"] * size
        slope = np.nan_to_num(self.slope.next(rows), nan=1.0)
        r_up, r_down = np.nan_to_num(self.reserve_up.next(rows)), np.nan_to_num(self.reserve_down.next(rows))
        up = snap_within(cap - f_in - r_up, f_cap + f_f_in + f_res)   # 0 within the operands' floors (_solver_noise)
        down = snap_within(f_in + cap * slope - r_down, f_f_in + f_cap * np.abs(slope) + f_res)
        inside = self.coarse_last.now(rows) == 0.0
        return np.where(inside, 0.0, up), np.where(inside, 0.0, down)


def _membership(meta: pl.DataFrame, env_nodes: pl.DataFrame, members: pl.DataFrame, proc_nodes: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """``{kind: (contribution, entity)}``: each arc end counts for its node (an envelope node) and for every
    dispatch group that has the node as a non-storage member, unless the process is internal to the group: it
    has an input node and an output node, and every node of it is a non-storage member (a unit with an output
    alone, or with a node outside the group, is not internal)."""
    contributions = meta.select("process", "node").with_row_index("contribution")
    at_node = contributions.join(env_nodes, on="node", how="semi", maintain_order="left").select("contribution", pl.col("node").alias("entity"))
    members = members.select("group", "node").unique(maintain_order=True)
    nodes = proc_nodes.select("process", "node").unique()
    inside = nodes.join(members, on="node").group_by("process", "group").agg(pl.len().alias("n_inside"))
    both_sides = proc_nodes.group_by("process").agg(pl.col("side").n_unique()).filter(pl.col("side") == 2)
    internal = (inside.join(nodes.group_by("process").agg(pl.len().alias("n_nodes")), on="process").filter(pl.col("n_inside") == pl.col("n_nodes"))
                .join(both_sides, on="process", how="semi"))
    at_group = (contributions.join(members, on="node", maintain_order="left_right")
                .join(internal, on=["process", "group"], how="anti", maintain_order="left").select("contribution", pl.col("group").alias("entity")))
    return {"node": at_node, "group": at_group}


class _Map:
    """A 0/1 map ``contribution → column`` (each pair once): :meth:`sums` adds the contributions of every column, one after
    the other in contribution order, from 0."""

    def __init__(self, pairs: pl.DataFrame, n_columns: int):
        pairs = pairs.unique().sort("contribution", "column")
        self.source = pairs["contribution"].to_numpy().astype(np.int64)
        self.target = pairs["column"].to_numpy().astype(np.int64)
        self.n_columns = n_columns

    def sums(self, values: np.ndarray) -> np.ndarray:
        """``columns × rows`` of *values*, ``contributions × rows``."""
        out = np.zeros((self.n_columns, values.shape[1]))
        if len(self.source):
            np.add.at(out, self.target, values[self.source])
        return out


class _BandMaps:
    """The membership maps of the entities *names* of one kind: per band (units, vre, connections) contribution → entity; for the
    storage band contribution → (storage node, entity) pair → entity, with the state-of-charge cap of each pair."""

    def __init__(self, meta: pl.DataFrame, members: pl.DataFrame, names: list[str], par, s, nx: _Next, shared: _Shared):
        entities = pl.DataFrame({"entity": names}).with_row_index("column")
        of_band = members.join(meta.with_row_index("contribution"), on="contribution", maintain_order="left").join(entities, on="entity", maintain_order="left")
        self._maps = {band: _Map(of_band.filter(pl.col("band") == band).select("contribution", "column"), len(names))
                      for band in ("units", "vre", "connections")}
        stored = of_band.filter(pl.col("band") == "storage")
        pairs = stored.select("storage", "entity", pl.col("column").alias("of_entity")).unique(maintain_order=True).with_row_index("pair")
        self._to_pair = _Map(stored.join(pairs, on=["storage", "entity"]).select("contribution", pl.col("pair").alias("column")), pairs.height)
        self._to_entity = _Map(pairs.select(pl.col("pair").alias("contribution"), pl.col("of_entity").alias("column")), len(names))
        self._cap = _StorageCaps(pairs, stored, par, s, nx, shared) if pairs.height else None

    def sums(self, up: np.ndarray, down: np.ndarray, block: _Block) -> dict[str, np.ndarray]:
        """The bands of a block (entities × rows; the down bands negative)."""
        out = {}
        for band, of_band in self._maps.items():
            out[f"{band}_up"], out[f"{band}_down"] = of_band.sums(up), -of_band.sums(down)
        # Storage: the arcs of each (storage node, entity) pair, capped by the state of charge of the node.
        pair_up, pair_down = self._to_pair.sums(up), self._to_pair.sums(down)
        if self._cap is not None:
            room_up, room_down = self._cap.rooms(block)
            pair_up, pair_down = np.fmin(pair_up, room_up), np.fmin(pair_down, room_down)
        out["storage_up"], out["storage_down"] = self._to_entity.sums(pair_up), -self._to_entity.sums(pair_down)
        return out


def _storage_state(par, s, v, r, nx: _Next, dur_next: np.ndarray, threshold: np.ndarray) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """``(stores, room_up_s, room_down_s)``: the state-of-charge rooms of the storage nodes (stores × rows, S
    units), clip0(state⁻(t⁺)/Δ⁺ − D(t)) and clip0((cap(d⁺) − state⁻(t⁺))/Δ⁺ + D(t)).  state⁻(t⁺) is the state that
    the storage balance starts t⁺ from (``s.node_state_prev``: the end-of-step state of the step it links t⁺ to,
    e.g. a timeblock's last step at the timeblock's first step under bind_within_timeblock), the end-of-step state
    of t where t⁺ has no link (a fixed / carried start) or its linked state is not in the outputs.  *threshold*: the noise of
    the state at t⁺."""
    stores = s.node_state.select("node").unique().sort("node")
    if not stores.height:
        return stores, np.zeros((0, nx.rows.height)), np.zeros((0, nx.rows.height))

    def through(flows: ResultTable, side: str) -> np.ndarray:
        """The flows with a store as their *side*, summed per store."""
        of_stores = flows.where(columns=pl.col(side).is_in(stores["node"].to_list())).sum_columns([side])
        return np.nan_to_num(of_stores.numbers(columns=places_of(stores.rename({"node": side}), of_stores.columns)))

    f_draw = through(r.flow_floor_dt, "source") + through(r.flow_floor_dt, "sink")
    draw = snap_within(through(r.flow_dt, "source") - through(r.flow_dt, "sink"), f_draw)
    unitsize = _number_of(par.entity_unitsize, stores["node"])
    known = v.state.numbers(columns=places_of(stores, v.state.columns))
    state = v.state.numbers(nx.places(v.state.rows)[0], places_of(stores, v.state.columns))
    # The step that t⁺ of each row starts the state of each store from.
    links = (nx.next.with_row_index("__row").join(s.node_state_prev, on=["period", "time"]).join(stores.with_row_index("__store"), on="node"))
    before = places_of(links.select(pl.col("period_prev").alias("period"), pl.col("time_prev").alias("time")), v.state.rows)
    links = links.with_columns(__before=before).drop_nulls("__before")
    row, store, before = (links[c].to_numpy() for c in ("__row", "__store", "__before"))
    linked = known[before, store]
    there = ~np.isnan(linked)
    state[row[there], store[there]] = linked[there]
    state = state * unitsize
    capacity = _At(nx, r.entity_all_capacity, stores).next(pl.Series(range(nx.rows.height), dtype=pl.UInt32))
    # Differences of model quantities: 0 within the floors of the operands (_solver_noise): the state's (its
    # threshold × unit size), the capacity's and the draw's.
    f_state = threshold[:, None] * np.abs(unitsize)
    f_capacity = np.nan_to_num(_At(nx, r.capacity_floor_d, stores).next(pl.Series(range(nx.rows.height), dtype=pl.UInt32)))
    rate = dur_next[:, None]
    room_up_s = np.clip(snap_within(state / rate - draw, f_state / rate + f_draw), 0.0, None)
    room_down_s = np.clip(snap_within(snap_within(capacity - state, f_capacity + f_state) / rate + draw,
                                      (f_capacity + f_state) / rate + f_draw), 0.0, None)
    return stores, room_up_s.T, room_down_s.T


class _StorageCaps:
    """The state-of-charge cap of each (storage node, entity) pair in entity MW: the rooms of :func:`_storage_state` × η_out and /
    η_in; ``inf`` for the processes that touch several storage nodes (no cap)."""

    def __init__(self, pairs: pl.DataFrame, stored: pl.DataFrame, par, s, nx: _Next, shared: _Shared):
        stores, self._room_up, self._room_down = shared.storage
        self._n_pairs = pairs.height
        store = places_of(pairs.select(pl.col("storage").alias("node")), stores)
        self._known = store.is_not_null().arg_true().to_numpy()
        self._store = store.drop_nulls().to_numpy()
        # η of the processes of each pair: delivering from S (η_out) and into S (η_in); a pair without one of them
        # takes the efficiency of its other processes.
        procs = stored.select("storage", "entity", "process").unique(maintain_order=True).join(pairs, on=["storage", "entity"], maintain_order="left")
        self._pair = procs["pair"].to_numpy().astype(np.int64)
        self._slope = _At(nx, par.process_slope, procs.select("process"))
        ends = procs.select("process", "storage")
        is_connection = _among(procs.select("process"), s.process_connection)
        self._delivers = np.flatnonzero(_among(ends, s.process_source_sink.select("process", "source")) | is_connection)
        self._receives = np.flatnonzero(_among(ends, s.process_source_sink.select("process", "sink")) | is_connection)

    def rooms(self, block: _Block) -> tuple[np.ndarray, np.ndarray]:
        """``(up, down)``, ``pairs × rows``."""
        shape = (self._n_pairs, len(block.rows))
        room_up, room_down = np.full(shape, np.inf), np.full(shape, np.inf)
        room_up[self._known], room_down[self._known] = (room[self._store][:, block.places] for room in (self._room_up, self._room_down))
        eta = 1.0 / np.nan_to_num(self._slope.next(block.rows), nan=1.0).T

        def of_pairs(over: np.ufunc, chosen: np.ndarray) -> np.ndarray:
            """The largest / smallest η of each pair among the *chosen* processes, else among all of its processes."""
            some, every = np.full(shape, np.nan), np.full(shape, np.nan)
            over.at(some, self._pair[chosen], eta[chosen])
            over.at(every, self._pair, eta)
            return np.where(np.isnan(some), every, some)

        return room_up * of_pairs(np.fmax, self._delivers), room_down / of_pairs(np.fmin, self._receives)


def _lines(par, s, r, nx: _Next, dur: np.ndarray, env_nodes: pl.DataFrame, members: pl.DataFrame) -> dict[str, dict[str, ResultTable]]:
    """``{"node": {"ramp_net_load", "ramp_demand"}, "group": {...}}`` (rows × entity).
    N = demand − Σ potential of the VRE arcs of the VRE band: a VRE unit that touches a storage node is in the
    storage band (absolute frame), so its potential is left out of N too (line and bands in one frame)."""
    nodes = pl.concat([env_nodes.select("node"), members.select("node")]).unique().sort("node")
    inflow, pot = par.node_inflow, r.potentialVREgen_dt
    demand = -np.nan_to_num(inflow.numbers(nx.places(inflow.rows)[0], places_of(nodes, inflow.columns))) / dur[:, None]
    pot = pot.at_columns((_storage_of(s, pot.columns["process"]) == "").arg_true()).sum_columns(["node"])
    net = demand - np.nan_to_num(pot.numbers(nx.places(pot.rows)[0], places_of(nodes, pot.columns)))
    groups = members.select("group").unique(maintain_order=True)
    of_group = np.zeros((nodes.height, groups.height))
    np.add.at(of_group, (places_of(members.select("node"), nodes).to_numpy(), places_of(members.select("group"), groups).to_numpy()), 1.0)
    after = nx.places(nx.rows)[1].fill_null(0).to_numpy()

    def change(level: np.ndarray, entities: pl.DataFrame) -> ResultTable:
        """*level* at t⁺ less *level* at t; a row without t⁺ is emptied later."""
        return ResultTable.of_matrix(nx.rows, entities, (level[after] - level).T)

    return {"node": {"ramp_net_load": change(net, nodes), "ramp_demand": change(demand, nodes)},
            "group": {"ramp_net_load": change(net @ of_group, groups), "ramp_demand": change(demand @ of_group, groups)}}
