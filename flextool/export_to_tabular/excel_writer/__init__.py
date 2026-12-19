"""Write FlexTool data to Excel sheets based on SheetSpec configurations.

Each ``write_*`` function populates one openpyxl worksheet according to
its layout type (constant, periodic, timeseries, link, scenario, version,
navigate).

Modules, by topic:

- ``_common``: value helpers, :class:`IndexClassifier`, the extra entity columns, the entity-alternative index.
- ``_v2_metadata``: the metadata of the v2 sheets (definition and metadata rows, data types, defaults,
  validation, the reference block, locking).
- ``_constant``: the constant and link sheets (v1 and v2).
- ``_periodic``: the periodic and nested-periodic sheets (v1 and v2).
- ``_transposed``: the time-series sheets (v1 and v2), the transposed array sheet and the stochastic sheet.
- ``_ladder``: the ladder sheet.
- ``_meta_sheets``: the scenario, alternative, version and navigate sheets.

The export sets per-run state as module globals before it writes the sheets, each in the one module whose
functions read it: ``_common._index_classifier`` and ``_common._entity_alts_index`` (through
``_common._build_entity_alts_index``); ``_v2_metadata._data_type_overrides``, ``_units_row`` and
``_period_only_params``; ``_periodic._time_structure_classes``; ``_transposed._info_rows`` and
``_stochastic_index_names``.  They are not re-exported here: an assignment to the package would not reach the
functions that read them.
"""

from __future__ import annotations

# ``sheet_config`` imports ``_is_time_indexed_map`` from here (lazily: this package imports ``sheet_config``).
from flextool.export_to_tabular.excel_writer._common import IndexClassifier, _is_time_indexed_map  # noqa: F401
from flextool.export_to_tabular.excel_writer._constant import (
    write_constant_sheet,
    write_constant_sheet_v2,
    write_link_sheet,
    write_link_sheet_v2,
)
from flextool.export_to_tabular.excel_writer._ladder import write_ladder_sheet_v2
from flextool.export_to_tabular.excel_writer._meta_sheets import (
    write_alternative_sheet,
    write_navigate_sheet,
    write_scenario_sheet,
    write_version_sheet,
)
from flextool.export_to_tabular.excel_writer._periodic import (
    EMPTY_COLLECTION_SENTINEL,
    write_nested_periodic_sheet,
    write_nested_periodic_sheet_v2,
    write_periodic_sheet,
    write_periodic_sheet_v2,
)
from flextool.export_to_tabular.excel_writer._transposed import (
    write_array_transposed_sheet_v2,
    write_stochastic_sheet_v2,
    write_timeseries_sheet,
    write_timeseries_sheet_v2,
)
from flextool.export_to_tabular.excel_writer._v2_metadata import is_pure_array_param

__all__ = [
    "EMPTY_COLLECTION_SENTINEL",
    "IndexClassifier",
    "is_pure_array_param",
    "write_alternative_sheet",
    "write_array_transposed_sheet_v2",
    "write_constant_sheet",
    "write_constant_sheet_v2",
    "write_ladder_sheet_v2",
    "write_link_sheet",
    "write_link_sheet_v2",
    "write_navigate_sheet",
    "write_nested_periodic_sheet",
    "write_nested_periodic_sheet_v2",
    "write_periodic_sheet",
    "write_periodic_sheet_v2",
    "write_scenario_sheet",
    "write_stochastic_sheet_v2",
    "write_timeseries_sheet",
    "write_timeseries_sheet_v2",
    "write_version_sheet",
]
