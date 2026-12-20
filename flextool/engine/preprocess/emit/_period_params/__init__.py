"""Heavy per-(d, t) emission writers.

Three ``write_pdt*`` helpers that emit per-(entity, period, time) CSVs
via mostly-procedural fallback cascades:

* :func:`write_pdtNodeInflow`                  (3-branch).
* :func:`write_pdtProfile`                     (5-branch).
* :func:`write_pdtConversion_rate_section_slope` (2 outputs — section + slope; conversion_rate emit pruned, dead).

The fallback cascades use simple dict-keyed lookups — optimal for the
per-row access pattern.  See the module docstring on
:mod:`._pdt_lookup` for the broader rationale.

Branches 1 (stochastic fold-in) and 2 (parent-period fold-in) of
``write_pdtNodeInflow`` are mod's stochastic / parent-branch fold-ins
(Gap E in the migration tracker).

Modules (each family keeps its derive and its emit together):

* ``_common`` — ``_utf8_frame`` and the CSV readers the families share (``_cell_str`` and ``_read_pairs`` are the
  shared ones of ``preprocess/_provider_io``).
* ``_inflow`` — ``pdtNodeInflow``.
* ``_profile`` — ``pdtProfile`` and the conversion trio (``pdtProcess_section`` / ``pdtProcess_slope``).
* ``_group`` — ``pdGroup``, ``pdtGroup`` and ``pdtCommodity``.
* ``_entity_period`` — the ``varCost`` pair, the ``pssdt_varCost`` filters and the ``ed_*`` period limits.
"""
from __future__ import annotations

from flextool.engine.preprocess._provider_io import _cell_str
from flextool.engine.preprocess.emit._period_params._entity_period import (
    _derive_pssdt_varCost_filters,
    _derive_varCost_pair,
    _read_pdt_at_param,
    emit_ed_period_params,
    emit_pdtProcess__source__sink__dt_varCost_pair,
    emit_pssdt_varCost_filters,
)
from flextool.engine.preprocess.emit._period_params._group import (
    derive_pdGroup,
    derive_pdtCommodity,
    derive_pdtGroup,
    emit_pdGroup,
    emit_pdtCommodity,
    emit_pdtGroup,
)
from flextool.engine.preprocess.emit._period_params._inflow import (
    derive_pdtNodeInflow,
    emit_pdtNodeInflow,
)
from flextool.engine.preprocess.emit._period_params._profile import (
    _derive_conversion_trio,
    derive_pdtProfile,
    emit_pdtConversion_rate_section_slope,
    emit_pdtProfile,
)

__all__ = [
    "_cell_str",
    "_derive_conversion_trio",
    "_derive_pssdt_varCost_filters",
    "_derive_varCost_pair",
    "_read_pdt_at_param",
    "derive_pdGroup",
    "derive_pdtCommodity",
    "derive_pdtGroup",
    "derive_pdtNodeInflow",
    "derive_pdtProfile",
    "emit_ed_period_params",
    "emit_pdGroup",
    "emit_pdtCommodity",
    "emit_pdtConversion_rate_section_slope",
    "emit_pdtGroup",
    "emit_pdtNodeInflow",
    "emit_pdtProcess__source__sink__dt_varCost_pair",
    "emit_pdtProfile",
    "emit_pssdt_varCost_filters",
]
