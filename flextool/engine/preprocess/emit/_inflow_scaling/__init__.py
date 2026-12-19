"""Node inflow scaling params — per-solve emitters.

Called per-solve from ``_solve_time.run`` (batch 17).

Output CSVs (6 emitted — the 6 with a downstream consumer):

* ``ptNode_inflow.csv``                            — (n, t) merged inflow
* ``_node_cap_inflow_fallback.csv``                — (n, d) abs(max)
* ``period_flow_annual_multiplier.csv``            — (n, d) cpsoy / psaf
* ``period_flow_proportional_multiplier.csv``      — (n, d) af / (abs(sum_t)/tdy)
* ``new_old_slope.csv``                            — (n, d) npop * (1 + nom)
* ``new_old_section.csv``                          — (n, d) peak * nom

These feed ``derive_pdtNodeInflow`` (5) and the lp-scaling emitter (1).

One further standalone diagnostic CSV is emitted alongside (NOT part of
the parity-gated 6, no LP consumer):

* ``inflow_scaling_diagnostics.csv`` — (node, period, inflow_method,
  annual_flow, f, level_shift_pct), the Part-B annualisation-divergence
  ``f`` diagnostic.  See ``_compute_inflow_scaling_diagnostics``.

The 9 internal middle parameters that used to be emitted as scratch CSVs
— ``orig_flow_sum``, ``period_share_of_annual_flow``, ``new_peak_sign``,
``old_peak_max``, ``old_peak_min``, ``old_peak_sign``,
``new_peak_divided_by_old_peak``, ``new_peak_inflow_sum``,
``new_old_multiplier`` — have NO external consumer (all internal middle
parameters); they are computed in-memory where still needed to feed the 6
consumed outputs, but no longer written.  The legacy oracle
``_compute_inflow_scaling_frames`` still materialises all 15 as the
independent parity reference for the 6 consumed outputs.

Reuse note (Phase 2 sub-dispatch 4 brief)
-----------------------------------------

``flextool.engine._inflow_scaling`` already implements every
per-(n, d) formula here (``_compute_period_share_of_annual_flow``,
``_compute_period_flow_annual_multiplier``,
``_compute_period_flow_proportional_multiplier``, ``_compute_peak_scaling``).
But that helper operates on :class:`InputSource` + per-solve aggregates
and folds all the intermediates into a single ``p_inflow`` Param —
the per-CSV intermediates are never materialised.  Sharing it would
require either threading intermediate accessors through the helper
(cross-cutting) or running a different data path (legacy CSV reads
here, InputSource there).  Instead this writer mirrors the legacy
preprocessing's CSV-in / CSV-out shape verbatim; the formulas match
``_inflow_scaling`` line-by-line so the two paths agree numerically.

Float values formatted with ``repr(float(v))`` for byte-identical
parity with the legacy emitter.

Modules:

* ``_readers`` — the native-frame row readers (also read by the energy-margin emitters).
* ``_frames`` — the row-wise oracle ``_compute_inflow_scaling_frames``, its vectorized twin and
  ``emit_node_inflow_scaling_params``.
* ``_diagnostics`` — the ``f`` annualisation-divergence diagnostic.
"""
from __future__ import annotations

from flextool.engine.preprocess.emit._inflow_scaling._diagnostics import _compute_inflow_scaling_diagnostics
from flextool.engine.preprocess.emit._inflow_scaling._frames import (
    _compute_inflow_scaling_frames,
    _compute_inflow_scaling_frames_vectorized,
    emit_node_inflow_scaling_params,
)
from flextool.engine.preprocess.emit._inflow_scaling._readers import (
    _read_keyed_float,
    _read_pairs,
)

__all__ = [
    "_compute_inflow_scaling_diagnostics",
    "_compute_inflow_scaling_frames",
    "_compute_inflow_scaling_frames_vectorized",
    "_read_keyed_float",
    "_read_pairs",
    "emit_node_inflow_scaling_params",
]
