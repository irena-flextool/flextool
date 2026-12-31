"""The input of a scenario as the representative-period tools read it: only the classes and parameters they use."""
from __future__ import annotations

from flextool.input_data import InputData, load_when_free
from flextool.input_derivation._fixed_flow_share import PARAMETER, SIDES
from flextool.input_writer import WAIT_S, Wait
from flextool.representative_periods._built_in_storages import STORAGE_CLASSES, STORAGE_PARAMETERS
from flextool.scenario_solves import SOLVE_PARAMETERS

_CLASSES = (*STORAGE_CLASSES, "profile", "unit__node__profile", SIDES["output"], "timeline", "model", "solve")
_PARAMETERS = (
    *STORAGE_PARAMETERS, *SOLVE_PARAMETERS, ("profile", "profile"), ("node", "inflow"), ("timeline", "timestep_duration"),
    ("solve", "period_timeset"), ("unit__node__profile", "profile_method"), ("unit", "existing"),
    ("unit", "virtual_unitsize"), ("unit", "invest_method"), (SIDES["output"], PARAMETER),
    ("group", "use_for_representative_periods"))


def read_scenario(source: str, scenario: str, *, wait: float | Wait = WAIT_S) -> InputData:
    """The input of *scenario* in the database *source*, as it is now: nothing is kept from an earlier read.  Raises
    ``FlexToolConfigError`` as a run does, also for a database at another data version (with the advice to upgrade it) and
    for one whose shipped defaults were changed, and for one that another program has locked for more than *wait* seconds."""
    return load_when_free(source, scenario, wait=wait, parameters=_PARAMETERS, classes=_CLASSES)
