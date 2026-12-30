"""Tests for unidirectional connection transfer_method.

Verifies that a connection with ``transfer_method="unidirectional"`` is
classified into ``method_1way_1var_off``: a single non-negative flow
variable from source to sink, no reverse-direction variable.

The feature reduces to making
``unidirectional`` a valid ct_method that resolves correctly in
``METHODS_MAPPING`` (Python) and in the polars-cascade
``derive_process_method`` plumbing.
"""
from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
from spinedb_api import import_data

from flextool.engine.input._piecewise_curve import CURVE_SCHEMA
from flextool.input_data import load_input
from flextool.input_derivation._specs import METHODS_MAPPING
from flextool.input_derivation._process_method import derive_process_method
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import new_db


def test_methods_mapping_has_unidirectional() -> None:
    """``METHODS_MAPPING`` must resolve unidirectional → method_1way_1var_off."""
    assert METHODS_MAPPING.get(
        ("unidirectional", "no_startup", "fork_no")
    ) == "method_1way_1var_off"


def test_write_process_method_routes_unidirectional_to_1way_1var_off(
    tmp_path: Path,
) -> None:
    """``_write_process_method`` classifies a unidirectional connection
    as ``method_1way_1var_off`` in ``input/process_method.csv``.

    This is the user-visible plumbing check: even if a reviewer forgot
    to add the mapping, this would flag it because the process would
    either be skipped (logged warning, no CSV row) or wrongly classified.
    """
    db_url = new_db(tmp_path / "uni.sqlite", alternatives=["Base"])
    with open_database_mapping(db_url) as db:
        _, errors = import_data(
            db,
            entities=[
                ("node", "from_node"),
                ("node", "to_node"),
                ("connection", "uni_line"),
                ("connection__node__node", ("uni_line", "from_node", "to_node")),
            ],
            parameter_values=[
                ("connection", "uni_line", "transfer_method", "unidirectional"),
            ],
        )
        assert not errors, f"data import errors: {errors}"
        db.commit_session("test data")

    logger = logging.getLogger("test_unidirectional_connection")
    provider = FlexDataProvider()
    derive_process_method(load_input(db_url, alternatives="all"), provider, logger, ct_method_overrides={}, curves=pl.DataFrame(schema=CURVE_SCHEMA))
    frame = provider.get("input/process_method")
    assert frame is not None and frame.height > 0, "process_method frame empty"
    methods = {row["process"]: row["method"]
               for row in frame.iter_rows(named=True)}
    assert methods.get("uni_line") == "method_1way_1var_off", (
        f"uni_line was classified as {methods.get('uni_line')!r}; "
        f"expected 'method_1way_1var_off'. Frame: {frame}"
    )
