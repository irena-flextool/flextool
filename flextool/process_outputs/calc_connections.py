import pandas as pd

from flextool.process_outputs._pandas_bridge import annualize_dt_to_d
from flextool.process_outputs._solver_noise import snap_within


def _difference(a: pd.DataFrame, b: pd.DataFrame, floor_a: pd.DataFrame, floor_b: pd.DataFrame) -> pd.DataFrame:
    """``a − b`` (a cell missing on one side counts as 0), exactly 0 within the floors of the two (_solver_noise)."""
    return snap_within(a.sub(b, fill_value=0), floor_a.add(floor_b, fill_value=0))


def _directions(frame: pd.DataFrame, s) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The (process, node) frames of the four directional flows in *frame* (connection columns (process, source,
    sink)): connection → left node, left node → connection, connection → right node, right node → connection."""
    cols = frame.columns
    parts = (
        (frame[cols[cols.droplevel('source').isin(s.process_source)]], 'source'),
        (frame[cols[cols.droplevel('sink').isin(s.process_source)]], 'sink'),
        (frame[cols[cols.droplevel('source').isin(s.process_sink)]], 'source'),
        (frame[cols[cols.droplevel('sink').isin(s.process_sink)]], 'sink'),
    )
    out = []
    for part, level in parts:
        part = part.copy()
        part.columns = part.columns.droplevel(level)
        part.columns.names = ['process', 'node']
        out.append(part)
    return tuple(out)


def compute_connection_flows(par, s, v, r) -> None:
    """Compute connection flow quantities and expose from_conn/to_conn for group aggregations."""
    step_duration = par.step_duration

    # Identify method_2way_1var connections (single signed flow variable).
    # These include DC power flow connections (no_losses_no_variable_cost).
    conn_1var: set[str] = set()
    for proc, method in s.process_method:
        if proc in s.process_connection and method == 'method_2way_1var_off':
            conn_1var.add(proc)

    # Filter to connection processes.
    # For 2var connections: clip to non-negative (each direction is a separate variable).
    # For 1var connections: keep sign (positive = left→right, negative = right→left).
    all_conn_flows = r.flow_dt[
        r.flow_dt.columns[r.flow_dt.columns.get_level_values('process').isin(s.process_connection)]
    ]
    cols_1var = [c for c in all_conn_flows.columns if c[0] in conn_1var]
    cols_2var = [c for c in all_conn_flows.columns if c[0] not in conn_1var]
    parts = []
    if cols_1var:
        parts.append(all_conn_flows[cols_1var])  # keep sign
    if cols_2var:
        parts.append(all_conn_flows[cols_2var].clip(lower=0.0))  # clip
    if len(parts) > 1:
        conn_flows = pd.concat(parts, axis=1)
    elif parts:
        conn_flows = parts[0]
    else:
        # No connections: preserve the 3-level MultiIndex so droplevel() works downstream
        conn_flows = all_conn_flows  # already empty with correct column names

    # Split into the four directional flows present in one connection.
    # For 2var: both forward and reverse entries exist in process_source_sink.
    # For 1var: only one entry exists — left_to_conn and conn_to_right match,
    #           conn_to_left and right_to_conn are empty. The signed flow value
    #           naturally gives correct net flow and directional results.
    conn_to_left, left_to_conn, conn_to_right, right_to_conn = _directions(conn_flows, s)
    floors = r.flow_floor_dt.reindex(index=conn_flows.index, columns=conn_flows.columns).fillna(0.0)
    floor_to_left, floor_left_to, floor_to_right, floor_right_to = _directions(floors, s)

    # The net flows and the losses are differences of flows: within the floors of the flows they are 0
    # (_solver_noise).
    def _proc(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.droplevel('node', axis=1)

    r.connection_dt = _difference(_proc(conn_to_right), _proc(conn_to_left),
                                  _proc(floor_to_right), _proc(floor_to_left))
    # Losses = total_out - total_in (negative when energy is lost in connections)
    r.connection_losses_dt = _difference(
        _proc(conn_to_left).add(_proc(conn_to_right), fill_value=0),
        _proc(left_to_conn).add(_proc(right_to_conn), fill_value=0),
        _proc(floor_to_left).add(_proc(floor_to_right), fill_value=0),
        _proc(floor_left_to).add(_proc(floor_right_to), fill_value=0),
    )
    r.connection_to_left_node__dt = _difference(conn_to_left, left_to_conn, floor_to_left, floor_left_to)
    r.connection_to_right_node__dt = _difference(conn_to_right, right_to_conn, floor_to_right, floor_right_to)
    # v_flow is MW — multiply by step_duration for MWh, then weight each
    # (d, t) by par.timestep_weight (=1.0 with no/uniform timeset_weights →
    # byte-identical) before the period sum and annualisation.
    r.connection_to_left_node__d = annualize_dt_to_d(
        r.connection_to_left_node__dt, par.timestep_weight,
        par.complete_period_share_of_year, step_duration,
    )
    r.connection_to_right_node__d = annualize_dt_to_d(
        r.connection_to_right_node__dt, par.timestep_weight,
        par.complete_period_share_of_year, step_duration,
    )

    # Expose combined directional flows for use by calc_group_flows
    r.from_conn = pd.concat([conn_to_left, conn_to_right], axis=1)  # columns: ['process', 'node']
    r.to_conn = pd.concat([left_to_conn, right_to_conn], axis=1)    # columns: ['process', 'node']

    # connection_d — weight each (d, t) by par.timestep_weight (=1.0 with
    # no/uniform timeset_weights → byte-identical) here at the period sum;
    # the cpsoy annualisation is applied downstream in out_ancillary.
    r_conn_weighted = r.connection_dt.mul(step_duration, axis=0).mul(par.timestep_weight, axis=0)
    if not r_conn_weighted.empty:
        r.connection_d = r_conn_weighted[
            r_conn_weighted.index.get_level_values('period').isin(s.d_realized_period)
        ].groupby(level='period').sum()
    else:
        r.connection_d = pd.DataFrame(
            index=s.d_realized_period,
            columns=pd.Index([], name='process'),
        )

    # connection_losses_d — weight each (d, t) by par.timestep_weight as above
    # (cpsoy annualisation applied downstream in out_ancillary).
    r_conn_losses_weighted = r.connection_losses_dt.mul(step_duration, axis=0).mul(par.timestep_weight, axis=0)
    if not r_conn_losses_weighted.empty:
        r.connection_losses_d = r_conn_losses_weighted[
            r_conn_losses_weighted.index.get_level_values('period').isin(s.d_realized_period)
        ].groupby(level='period').sum()
    else:
        r.connection_losses_d = pd.DataFrame(
            index=s.d_realized_period,
            columns=pd.Index([], name='process'),
        )

    # DC power flow: angle differences per connection
    if not v.angle.empty and not s.connection_dc_power_flow.empty:
        angle_diff_cols: dict[str, pd.Series] = {}
        for conn in s.connection_dc_power_flow:
            # Find source and sink nodes for this connection from process_source_sink
            pss_for_conn = s.process_source_sink[
                s.process_source_sink.get_level_values('process') == conn
            ]
            if pss_for_conn.empty:
                continue
            source_node = pss_for_conn.get_level_values('source')[0]
            sink_node = pss_for_conn.get_level_values('sink')[0]
            if source_node in v.angle.columns and sink_node in v.angle.columns:
                angle_diff_cols[conn] = v.angle[source_node] - v.angle[sink_node]
        if angle_diff_cols:
            r.connection_angle_diff_dt = pd.DataFrame(angle_diff_cols)
            r.connection_angle_diff_dt.columns.name = 'connection'
        else:
            r.connection_angle_diff_dt = pd.DataFrame()
    else:
        r.connection_angle_diff_dt = pd.DataFrame()

    # Store angle_dt for output (may be empty)
    r.angle_dt = v.angle
