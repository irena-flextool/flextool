"""Every output table gets its own CSV file.

The CSV writer names each table ``<display_name>.csv`` from the ``rename``
section of ``default_plots.yaml``.  Two tables with the same display name
would overwrite each other, so:

* the default settings give every output a distinct file name (also when
  compared without case — Windows and macOS file systems are case-blind);
* the writer refuses a repeated file name instead of overwriting.

That the discounted costs reach disk both per period (``costs_discounted__d.csv``) and in total
(``costs_discounted.csv``), two names that were once one, is seen in the scenario runs (``test_obj_decomposition`` in
``tests/_scenario_cases.py``).
"""
from __future__ import annotations

from collections import Counter

import pytest
import yaml

from flextool._resources import package_data_path
from flextool.engine.output._parquet_bundle import REGISTRY
from flextool.process_outputs.write_outputs import _csv_filename, _parse_rename_entry


def _rename_map() -> dict:
    with open(package_data_path("schemas/default_plots.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)["rename"]


def test_default_display_names_are_distinct() -> None:
    rename = _rename_map()
    keys = set(rename) | {k for k, spec in REGISTRY.items() if spec.category == "processed"}
    names = [_parse_rename_entry(rename.get(k, k))[0].lower() for k in sorted(keys)]
    repeated = sorted(n for n, c in Counter(names + ["summary_solve"]).items() if c > 1)
    assert repeated == []


def test_writer_refuses_a_repeated_file_name() -> None:
    rename = {"table_a": ["same", True], "table_b": ["Same", True]}
    used: dict[str, str] = {}
    assert _csv_filename("table_a", rename, used) == "same.csv"
    with pytest.raises(ValueError, match="'table_a' and 'table_b'"):
        _csv_filename("table_b", rename, used)
