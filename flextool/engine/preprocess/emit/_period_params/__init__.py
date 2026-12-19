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
(Gap E in the migration tracker).  No fixture in the repo's test data
carries non-empty ``pbt_node_inflow``, so these branches are inert in
parity tests — but we keep the structure for forward-compatibility.

Modules (each family keeps its row-wise derive, the vectorized twin and the emit together):

* ``_common`` — ``_utf8_frame`` and the CSV readers the families share (``_cell_str`` and ``_read_pairs`` are the
  shared ones of ``preprocess/_provider_io``).
* ``_inflow`` — ``pdtNodeInflow`` and ``p_positive_inflow`` / ``p_negative_inflow``.
* ``_profile`` — ``pdtProfile`` and the conversion trio (``pdtProcess_section`` / ``pdtProcess_slope``).
* ``_group`` — ``pdGroup``, ``pdtGroup`` and ``pdtCommodity``.
* ``_entity_period`` — the ``varCost`` pair, the ``pssdt_varCost`` filters and the ``ed_*`` period limits.
"""
from __future__ import annotations

from flextool.engine.preprocess._provider_io import _cell_str
from flextool.engine.preprocess.emit._period_params._entity_period import (
    _derive_pssdt_varCost_filters,
    _derive_pssdt_varCost_filters_vectorized,
    _derive_varCost_pair,
    _derive_varCost_pair_vectorized,
    _read_pdt_at_param,
    emit_ed_period_params,
    emit_pdtProcess__source__sink__dt_varCost_pair,
    emit_pssdt_varCost_filters,
)
from flextool.engine.preprocess.emit._period_params._group import (
    derive_pdGroup,
    derive_pdGroup_vectorized,
    derive_pdtCommodity,
    derive_pdtCommodity_vectorized,
    derive_pdtGroup,
    derive_pdtGroup_vectorized,
    emit_pdGroup,
    emit_pdtCommodity,
    emit_pdtGroup,
)
from flextool.engine.preprocess.emit._period_params._inflow import (
    _derive_positive_negative_inflow,
    derive_pdtNodeInflow,
    derive_pdtNodeInflow_vectorized,
    emit_p_positive_negative_inflow,
    emit_pdtNodeInflow,
)
from flextool.engine.preprocess.emit._period_params._profile import (
    _derive_conversion_trio,
    derive_pdtProfile,
    derive_pdtProfile_vectorized,
    emit_pdtConversion_rate_section_slope,
    emit_pdtProfile,
)

__all__ = [
    "_cell_str",
    "_derive_conversion_trio",
    "_derive_positive_negative_inflow",
    "_derive_pssdt_varCost_filters",
    "_derive_pssdt_varCost_filters_vectorized",
    "_derive_varCost_pair",
    "_derive_varCost_pair_vectorized",
    "_read_pdt_at_param",
    "derive_pdGroup",
    "derive_pdGroup_vectorized",
    "derive_pdtCommodity",
    "derive_pdtCommodity_vectorized",
    "derive_pdtGroup",
    "derive_pdtGroup_vectorized",
    "derive_pdtNodeInflow",
    "derive_pdtNodeInflow_vectorized",
    "derive_pdtProfile",
    "derive_pdtProfile_vectorized",
    "emit_ed_period_params",
    "emit_p_positive_negative_inflow",
    "emit_pdGroup",
    "emit_pdtCommodity",
    "emit_pdtConversion_rate_section_slope",
    "emit_pdtGroup",
    "emit_pdtNodeInflow",
    "emit_pdtProcess__source__sink__dt_varCost_pair",
    "emit_pdtProfile",
    "emit_pssdt_varCost_filters",
]
