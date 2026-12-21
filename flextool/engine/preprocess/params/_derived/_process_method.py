"""The engine's view of the run's process classification (``input/process_method``, written once per run by
:func:`flextool.input_derivation._process_method.derive_process_method`), the indirect sets and arcs built on it,
and the one-variable efficiency of two-way connections."""
from __future__ import annotations

import contextvars
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._axis_enums import alias_to_axis, cast_dim, get_global_axis_enums, rename_to_axis, schema_dtype
from flextool.input_derivation._method_constants import METHOD_INDIRECT

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource

from flextool.engine.preprocess.params._derived._scope import (
    _enums,
    _read_active_solve,
    _try_entities,
    _try_param,
    _try_param_explicit,
)


class _RunProcessMethods:
    """The load's process classification, read from its provider's ``input/process_method`` and
    ``input/connection_dc_power_flow`` frames (both run-invariant: the input derivation writes them once per run)
    and built once per load."""

    def __init__(self, provider: object) -> None:
        self._provider = provider
        self._frame: pl.DataFrame | None = None
        self._dc_lines: frozenset[str] | None = None

    def frame(self) -> pl.DataFrame:
        if self._frame is None:
            provider = self._provider
            if provider is None or not provider.has("input/process_method"):
                raise RuntimeError("input/process_method is missing from the load's provider: the input derivation "
                                   "(derive_process_method) did not run for it.")
            pm = provider.get("input/process_method")
            self._frame = (pm.lazy()
                           .filter(pl.col("method") != "not_applicable")
                           .select(alias_to_axis(pl.col("process").cast(pl.Utf8), "p"),
                                   pl.col("ct").cast(pl.Utf8), pl.col("startup").cast(pl.Utf8),
                                   pl.col("fork").cast(pl.Utf8), pl.col("method").cast(pl.Utf8),
                                   alias_to_axis(pl.col("klass").cast(pl.Utf8), "klass"))
                           .sort("p")
                           .collect())
        return self._frame

    def dc_lines(self) -> frozenset[str]:
        if self._dc_lines is None:
            provider = self._provider
            key = "input/connection_dc_power_flow"
            if provider is None or not provider.has(key):
                raise RuntimeError(f"{key} is missing from the load's provider: the input derivation "
                                   "(derive_dc_power_flow) did not run for it.")
            self._dc_lines = frozenset(str(p) for p in provider.get(key).get_column("process").to_list())
        return self._dc_lines


_PROCESS_METHODS: "contextvars.ContextVar[_RunProcessMethods | None]" = contextvars.ContextVar(
    "flextool_process_methods", default=None)


def activate_process_methods(provider: object) -> "contextvars.Token":
    """Make ``provider``'s ``input/process_method`` the process classification of the load being built (read by
    :func:`process_methods`); returns the token for :func:`deactivate_process_methods`.  ``load_flextool`` arms it
    before any DB-direct producer runs."""
    return _PROCESS_METHODS.set(_RunProcessMethods(provider))


def deactivate_process_methods(token: "contextvars.Token") -> None:
    """Restore the process classification to what it was before the matching activation."""
    _PROCESS_METHODS.reset(token)


def _active() -> _RunProcessMethods:
    scope = _PROCESS_METHODS.get()
    if scope is None:
        raise RuntimeError("process_methods() was called outside a load: arm it with activate_process_methods("
                           "provider) (load_flextool does).")
    return scope


def process_methods() -> pl.DataFrame:
    """``[p, ct, startup, fork, method, klass]`` sorted by ``p``: the run's process classification
    (``input/process_method``, :data:`flextool.input_derivation._process_method.PROCESS_METHOD_COLUMNS`) without
    the ``not_applicable`` processes, which the LP leaves out.  ``p`` and ``klass`` carry their axis dtypes."""
    return _active().frame()


def dc_power_flow_lines() -> frozenset[str]:
    """The lines of the ``dc_power_flow_with_angles`` groups (``input/connection_dc_power_flow``)."""
    return _active().dc_lines()


def memo_on_process_methods(source: "InputSource", key: tuple, factory):
    """``factory()`` memoised on the run's reader for a value built from the reader's data and the load's process
    classification only (:func:`process_methods`, :func:`dc_power_flow_lines`), in the live axis-enum vocabulary.
    Keyed on the identity of the load's ``input/process_method`` and ``input/connection_dc_power_flow`` frames:
    the input derivation writes them once per run and every level Provider holds the same objects, so every load
    of a run hits; a load from other frames computes its own value
    (:func:`flextool.engine.input._param_shapes._run_memo_on`)."""
    from flextool.engine.input._param_shapes import _run_memo_on
    provider = _active()._provider
    frames = tuple(provider.get(k) if provider is not None and provider.has(k) else None
                   for k in ("input/process_method", "input/connection_dc_power_flow"))
    return _run_memo_on(source, key, (*frames, get_global_axis_enums()), factory)


def _piecewise_flags(source: "InputSource") -> pl.DataFrame:
    """``(p, multi_line, needs_online, single_line_rising, single_line_flat, auto_startup)`` of the units with a
    ``piecewise_linear_efficiency`` curve, from the whole authored curve (every period;
    :func:`flextool.engine.input._piecewise_curve.unit_flags_frame` -- the same function the input derivation's
    classifier calls).  Memoised on the run's reader (data only)."""
    from flextool.engine.input._param_shapes import _run_memo, piecewise_curve_frame
    from flextool.engine.input._piecewise_curve import unit_flags_frame
    return _run_memo(source, ("piecewise_unit_flags",),
                     lambda: unit_flags_frame(piecewise_curve_frame(source)))


# ---------------------------------------------------------------------------
# Method-classifier-keyed Param sets (reclassified Projections, §1.3, §1.5)
# ---------------------------------------------------------------------------


def process_indirect_set(source: "InputSource",
                          classified: pl.DataFrame | None = None
                          ) -> pl.DataFrame:
    """Units with internal method ∈ INDIRECT family.  Schema ``[p]``.

    Reclassified-Derived equivalent of the §1.5 ``process_indirect``
    Projection: filter classified processes (units only) to the
    ``method_*_nvar_*`` family (CHP / extraction patterns).  flextool's
    preprocessing only emits unit names here; connections are skipped.
    """
    if classified is None:
        classified = process_methods()
    if classified.height == 0:
        return pl.DataFrame(schema={"p": schema_dtype(_enums, "p")})
    return (classified.lazy()
              .filter((pl.col("klass") == "unit")
                      & pl.col("method").is_in(list(METHOD_INDIRECT)))
              .select("p")
              .sort("p")
              .collect())


def _zero_flow_coef_pairs(source: "InputSource",
                              kind: str
                              ) -> pl.DataFrame:
    """Read ``unit__inputNode.conversion_flow_coeff`` (kind='source') or
    ``unit__outputNode.conversion_flow_coeff`` (kind='sink') and return
    the ``(p, source)`` / ``(p, sink)`` pairs whose coefficient is zero.
    flextool drops these from the conversion_indirect LHS / RHS
    (``flex_data/_load_features.py:_load_indirect``).
    """
    if kind == "source":
        ec = "unit__inputNode"
        col = "source"
    else:
        ec = "unit__outputNode"
        col = "sink"
    df = _try_param(source, ec, "conversion_flow_coeff")
    if df is None or df.height == 0:
        return pl.DataFrame(schema={"p": schema_dtype(_enums, "p"),
                                     col: schema_dtype(_enums, col)})
    cols = df.columns
    rename: dict[str, str] = {}
    for c in cols:
        if c == "unit":
            rename[c] = "p"
        elif c == "node":
            rename[c] = col
    out = (df.lazy().pipe(rename_to_axis, rename)
              .with_columns(pl.col("value").cast(pl.Float64, strict=False))
              .filter(pl.col("value") == 0.0)
              .select("p", col))
    return out.unique().collect()


def process_input_flows(source: "InputSource",
                          pss: pl.DataFrame,
                          classified: pl.DataFrame | None = None
                          ) -> pl.DataFrame:
    """Indirect-process input arcs.

    pss filtered to ``sink == p AND p ∈ process_indirect``.  Drops arcs
    whose ``conversion_flow_coeff == 0`` (mirrors
    ``flex_data/_load_features.py:_load_indirect``).  Schema ``[p, source, sink]``.
    """
    pi = process_indirect_set(source, classified)
    if pss is None or pss.height == 0 or pi.height == 0:
        return pl.DataFrame(schema={"p": schema_dtype(_enums, "p"),
                                      "source": schema_dtype(_enums, "source"),
                                      "sink": schema_dtype(_enums, "sink")})
    # Cross-axis compare: sink (e) vs p (p).  Per contract p ⊂ e;
    # up-cast p to e so the compare runs in Enum.
    out_lf = (pss.lazy()
                .filter(pl.col("sink") == cast_dim(pl.col("p"), None, "e"))
                .join(pi.lazy(), on="p", how="inner"))
    zero_src = _zero_flow_coef_pairs(source, "source")
    if zero_src.height > 0:
        out_lf = out_lf.join(zero_src.lazy(), on=["p", "source"], how="anti")
    return out_lf.sort("p", "source", "sink").collect()


def process_output_flows(source: "InputSource",
                           pss: pl.DataFrame,
                           classified: pl.DataFrame | None = None
                           ) -> pl.DataFrame:
    """Indirect-process output arcs (mirror of input).

    Drops arcs whose ``conversion_flow_coeff == 0`` (mirror of
    ``flex_data/_load_features.py:_load_indirect``).
    """
    pi = process_indirect_set(source, classified)
    if pss is None or pss.height == 0 or pi.height == 0:
        return pl.DataFrame(schema={"p": schema_dtype(_enums, "p"),
                                      "source": schema_dtype(_enums, "source"),
                                      "sink": schema_dtype(_enums, "sink")})
    # Cross-axis compare: source (e) vs p (p).  Per contract p ⊂ e;
    # up-cast p to e so the compare runs in Enum.
    out_lf = (pss.lazy()
                .filter(pl.col("source") == cast_dim(pl.col("p"), None, "e"))
                .join(pi.lazy(), on="p", how="inner"))
    zero_sink = _zero_flow_coef_pairs(source, "sink")
    if zero_sink.height > 0:
        out_lf = out_lf.join(zero_sink.lazy(), on=["p", "sink"], how="anti")
    return out_lf.sort("p", "source", "sink").collect()


def one_variable_efficiency_ignored(source: "InputSource", classified: pl.DataFrame | None = None) -> set[str]:
    """The one-variable connections (``method_2way_1var_off``) whose ``efficiency`` is ignored (W-0591).

    One signed flow cannot model losses: a loss one way would be a gain the other way.  So the efficiency is
    ignored on a line of a ``dc_power_flow_with_angles`` group, and on a ``no_losses_no_variable_cost``
    connection unless both its nodes have an explicit ``unit_of_measure`` and the two differ (then it is a unit
    conversion, the same both ways: W-0589).
    """
    if classified is None:
        classified = process_methods()
    one_var = {str(p) for p in classified.filter((pl.col("method") == "method_2way_1var_off")
                                                 & (pl.col("klass") == "connection")).get_column("p").to_list()}
    cnn = _try_entities(source, "connection__node__node")
    if not one_var or cnn is None:
        return set()
    from flextool import units_of_measure as uom
    dc = dc_power_flow_lines()
    uom_rows = _try_param_explicit(source, "node", "unit_of_measure")
    units = {} if uom_rows is None else {
        str(n): uom.normalise(v) for n, v in uom_rows.select(pl.col("name").cast(pl.Utf8), "value").iter_rows()
        if v is not None and str(v).strip()}
    ignored = set()
    for p, n1, n2 in cnn.select(*(pl.col(c).cast(pl.Utf8) for c in ("connection", "node_1", "node_2"))).iter_rows():
        if p in one_var and (p in dc or units.get(n1) is None or units.get(n1) == units.get(n2)
                             or units.get(n2) is None):
            ignored.add(p)
    return ignored


def _one_variable_slope_in_provider(provider, ignored: set[str]) -> None:
    """The provider's ``solve_data/pdtProcess_slope`` (the emit seed, raw efficiency) gets slope 1 on *ignored*
    too, so a CSV reload of the run's provider snapshot (or of a light ``dump_csvs`` that takes the slope from it)
    has the slope of the solved model."""
    if provider is None:
        return
    key = "solve_data/pdtProcess_slope"
    seed = provider.get(key)
    if seed is None or seed.height == 0 or "process" not in seed.columns:
        return
    hit = pl.col("process").cast(pl.Utf8).is_in(sorted(ignored))
    one = pl.lit(repr(1.0)) if seed.schema["value"] == pl.Utf8 else pl.lit(1.0)
    provider.put(key, seed.with_columns(value=pl.when(hit).then(one).otherwise(pl.col("value"))))


def apply_one_variable_efficiency(flex_data: object, source: "InputSource", provider=None) -> None:
    """The load-boundary step of K-1: ``p_slope`` is 1 on the one-variable connections whose efficiency is
    ignored (:func:`one_variable_efficiency_ignored`), so the LP and the results are those of efficiency 1 on
    every path (single, rolling, synthetic sub-solves); W-0591 once per solve names those with an efficiency ≠ 1.
    """
    slope = getattr(flex_data, "p_slope", None)
    if slope is None:
        return
    ignored = one_variable_efficiency_ignored(source)
    if not ignored:
        return
    _one_variable_slope_in_provider(provider, ignored)
    frame = slope.frame
    hit = pl.col("p").cast(pl.Utf8).is_in(sorted(ignored))
    changed = frame.filter(hit & (pl.col("value") != 1.0))
    if changed.height == 0:
        return
    flex_data.p_slope = Param(slope.dims, frame.with_columns(
        value=pl.when(hit).then(pl.lit(1.0)).otherwise(pl.col("value"))), name=slope.name)
    details = {str(p): f"efficiency {lo:g}" if lo == hi else f"efficiency {lo:g} to {hi:g}"
               for p, lo, hi in changed.group_by(pl.col("p").cast(pl.Utf8))
               .agg((1.0 / pl.col("value")).min().alias("lo"), (1.0 / pl.col("value")).max().alias("hi"))
               .sort("p").iter_rows()}
    from flextool import run_warnings
    solve = _read_active_solve(Path("."), provider=provider) if provider is not None else None
    run_warnings.warn_grouped("W-0591", list(details), solve=solve, details=details)
