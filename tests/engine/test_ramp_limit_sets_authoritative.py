"""An empty ramp-limit projection clears the CSV seed (``_AUTHORITATIVE_SETS``).

The four ``process_source_sink_ramp_limit_{source,sink}_{up,down}`` sets are complete reads of the database
(``ramp_method`` in ramp_limit / both with a ``ramp_speed_*`` above 0): a database without such an arc means no ramp
limit, so a seed left in the FlexData must not survive.  ``tests.json`` chain init / west / coal has no ramp method.
"""
from __future__ import annotations

from types import SimpleNamespace

import polars as pl

from flextool.engine.input._spinedb_reader import SpineDbReader
from flextool.engine.preprocess.params._projection import apply_projection_params
from tests.engine._unit_db import make_db

_SETS = ("process_source_sink_ramp_limit_source_up", "process_source_sink_ramp_limit_source_down",
         "process_source_sink_ramp_limit_sink_up", "process_source_sink_ramp_limit_sink_down")


def test_empty_ramp_limit_projection_clears_the_seed(tmp_path_factory) -> None:
    url, scen = make_db(tmp_path_factory, alt="ramp_none", values=[], base_chain=["init", "west", "coal"])
    seed = pl.DataFrame({"p": ["coal_plant"], "source": ["coal_market"], "sink": ["west"]})
    # Only the fields the projection sets are read back; no dt, so the dt-dependent second pass is skipped.
    fd = SimpleNamespace(dt=None, **{name: seed for name in _SETS})
    apply_projection_params(SpineDbReader(url, scen), fd)
    assert [name for name in _SETS if getattr(fd, name) is not None] == []
