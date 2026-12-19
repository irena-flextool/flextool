"""Write parsed old FlexTool data (from read_old_flextool) to a Spine database.

This module takes an OldFlexToolData instance and writes all entities, parameters,
relationships, and structural items (timeline, solve, model) into a SpineDB that
already has the FlexTool entity classes and parameter definitions (from the template).

Usage::

    from flextool.process_inputs.read_old_flextool import read_old_flextool
    from flextool.process_inputs.write_old_flextool_to_db import write_old_flextool_to_db

    data = read_old_flextool("old_model.xlsm")
    write_old_flextool_to_db(data, "sqlite:///flextool_input.sqlite")

Modules, by topic (each imports only the ones above it):

- ``_report``: :class:`ImportReport`, :class:`UnmappedItem`, :class:`ImportStrictError` and the write counters.
- ``_helpers``: the module logger, the counted adders (``_add_entity`` / ``_add_relationship`` / ``_add_param``)
  and the lookups of unit types, master parameters, time series and FT2 flags.
- ``_units``: units, storage units (charger / discharger), generation limits, online parameters, cf profiles,
  inflow units.
- ``_unmapped``: the FT2 inputs the importer does not translate (tables, checks, ``_collect_unmapped``) and
  :func:`ft2_annuity`.
- ``_network``: commodities, balance nodes, connections, groups, reserves, CHP (output2) constraints.
- ``_time``: timeline, timeset, solve and model.
- ``_version``: the frozen v56 import schema and the target database's version checks.
- ``_sensitivities``: :func:`write_sensitivities_to_db` and the ``_apply_*_override`` functions.
- ``_pipeline``: :func:`write_old_flextool_to_db` and :func:`import_old_flextool_xlsm`.
"""

from __future__ import annotations

from flextool.process_inputs.write_old_flextool_to_db._report import (
    ImportReport,
    ImportStrictError,
    UnmappedItem,
)
from flextool.process_inputs.write_old_flextool_to_db._unmapped import (
    ft2_annuity,
    uncached_formula_items,
)
from flextool.process_inputs.write_old_flextool_to_db._version import (
    OLD_FLEXTOOL_IMPORT_SCHEMA,
    OLD_FLEXTOOL_IMPORT_SCHEMA_VERSION,
)
from flextool.process_inputs.write_old_flextool_to_db._sensitivities import (
    write_sensitivities_to_db,
)
from flextool.process_inputs.write_old_flextool_to_db._pipeline import (
    _require_master_workbook as _require_master_workbook,
    import_old_flextool_xlsm,
    write_old_flextool_to_db,
)

__all__ = [
    "ImportReport",
    "ImportStrictError",
    "OLD_FLEXTOOL_IMPORT_SCHEMA",
    "OLD_FLEXTOOL_IMPORT_SCHEMA_VERSION",
    "UnmappedItem",
    "ft2_annuity",
    "import_old_flextool_xlsm",
    "uncached_formula_items",
    "write_old_flextool_to_db",
    "write_sensitivities_to_db",
]
