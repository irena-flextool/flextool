"""The solve-side warning codes of the market stages' last-resort slacks, part of
:data:`flextool.run_warnings._engine_specs.ENGINE_SPECS`: a fixed flow (W-0700) and a fixed reserve award (W-0701)
that a stage holds only in part.  Same rules as the other engine codes (the market-stage lowering note is W-0599)."""
from __future__ import annotations

from flextool.run_warnings._engine_topics import _SOLVES
from flextool.run_warnings.registry import NOTE, WarningSpec

MARKET_SPECS: tuple[WarningSpec, ...] = (
    WarningSpec(
        code="W-0700",
        message="fixes of earlier market stages broken at the node penalty in '{solve}'",
        title="Market stage: a fix held only in part",
        topic=_SOLVES,
        severity=NOTE,
        body=(
            "A stage of a market design could not hold a flow that an earlier stage fixed, even after lowering the "
            "fixes to the stage's own data: something the lowering does not look at limits the flow, such as a "
            "user constraint, a flow group limit, a connection's capacity shared with other flows or the end "
            "level of a storage. The stage then moves the flow from the fix towards zero (never past it, nor below the "
            "minimum load of units whose online the stage also holds) and pays "
            "for the difference at the `penalty_up` of the node the flow feeds (`penalty_down` of the node a unit "
            "without an output takes from), as for energy not served there. The run log gives each such fix: the "
            "roll, the time step, the fixed flow, the flow held and the node whose penalty priced it.\n\n"
            "**How to fix:** check the user constraints and limits that involve the fixed units and connections, "
            "or keep them out of the stage's `fixes` group."
        ),
    ),
    WarningSpec(
        code="W-0701",
        message="reserve awards of earlier market stages held only in part in '{solve}'",
        title="Market stage: a reserve award held only in part",
        topic=_SOLVES,
        severity=NOTE,
        body=(
            "A stage of a market design could not hold a reserve award that an earlier stage fixed, even after "
            "lowering the award to what the unit or connection can hold in that stage (`max_share` of its capacity "
            "times `availability`): something else limits it, such as the flow or the units online that the stage "
            "also holds, a ramp limit or the energy a storage keeps for the reserve. The stage then lowers the award "
            "towards zero as far as needed and pays for the difference at the reserve's `penalty_reserve` (the "
            "largest of its groups at the node), as for a reserve shortfall. The run log gives each such award: the "
            "roll, the time step, the fixed award, the award held and the difference.\n\n"
            "**How to fix:** check the capacity the fixed flows and units online leave for the reserve, or keep the "
            "unit or connection out of the stage's `fixes` group for `reserve`."
        ),
    ),
)
