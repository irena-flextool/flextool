"""From what the solves wrote to what the output functions take."""
from types import SimpleNamespace

from flextool.process_outputs._pandas_bridge import Tables
from flextool.process_outputs.calc_capacity_flows import compute_capacity_and_flows
from flextool.process_outputs.calc_connections import compute_connection_flows
from flextool.process_outputs.calc_costs import compute_costs
from flextool.process_outputs.calc_group_flows import compute_group_flows
from flextool.process_outputs.calc_ramp_envelope import compute_ramp_envelope
from flextool.process_outputs.calc_slacks import compute_slacks
from flextool.process_outputs.calc_storage_vre import compute_storage_and_vre
from flextool.process_outputs.drop_levels import drop_levels


def post_process_results(par, s, v) -> tuple:
    """``(par, s, v, r)`` as the output functions take them (result tables and frames of labels): the parameters, sets and variables
    without the level of the solve, and ``r``, the results calculated from them."""
    r = SimpleNamespace()

    par, s, v = drop_levels(par, s, v)
    compute_capacity_and_flows(par, s, v, r)
    compute_connection_flows(par, s, v, r)
    compute_storage_and_vre(par, s, v, r)
    compute_slacks(par, s, v, r)
    compute_costs(par, s, v, r)
    given = tuple(Tables(namespace) for namespace in (par, s, v, r))
    compute_group_flows(*given)
    compute_ramp_envelope(*given)
    return given
