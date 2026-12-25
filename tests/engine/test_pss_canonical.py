"""``process_source_sink_canonical``: the arcs of a model without processes.

The frame tags each arc with its method (``eff`` / ``noEff``) and every arc set of the model is a filter of it, so an
empty one needs the column too.
"""
from __future__ import annotations

from flextool.engine.preprocess.params._derived._process_method import (
    activate_process_methods,
    deactivate_process_methods,
)
from flextool.engine.preprocess.params._projection import process_source_sink_canonical


def test_canonical_empty_when_no_processes(scenario_run) -> None:
    """``base`` has a node and its demand, no unit and no connection: no arc, and the four columns."""
    run = scenario_run("base")
    token = activate_process_methods(run.last.provider)
    try:
        canonical = process_source_sink_canonical(run.reader())
    finally:
        deactivate_process_methods(token)
    assert canonical.height == 0
    assert set(canonical.columns) == {"p", "source", "sink", "method"}
