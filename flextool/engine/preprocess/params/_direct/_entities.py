"""Entity readers without a topic of their own: method discriminators, existing capacity, the membership sets,
conversion coefficients, the storage-node states and availability, and connection susceptance.

Part of :mod:`flextool.engine.preprocess.params._direct` (see the package docstring)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from polar_high import Param

from flextool.engine.input._param_shapes import broadcast_to_period_time, resolve_param_shape
from flextool.engine.preprocess.params._direct._common import _entity_scalar_explicit

if TYPE_CHECKING:
    from flextool.engine.input._input_source import InputSource


# ---------------------------------------------------------------------------
# §5.2.7 — method discriminator scalars (string)


def node_inflow_method_from_source(source: "InputSource") -> pl.DataFrame:
    """``node.inflow_method`` → ``[n, value]``.  None default — only
    nodes with an explicit inflow_method are returned.
    """
    df = source.parameter("node", "inflow_method")
    if df.height == 0:
        return pl.DataFrame(schema={"n": pl.Utf8, "value": pl.Utf8})
    return df.lazy().rename({"name": "n"}).select("n", "value").collect()


def unit_conversion_method_from_source(source: "InputSource") -> pl.DataFrame:
    """``unit.conversion_method`` → ``[p, value]``.  None default."""
    df = source.parameter("unit", "conversion_method")
    if df.height == 0:
        return pl.DataFrame(schema={"p": pl.Utf8, "value": pl.Utf8})
    return df.lazy().rename({"name": "p"}).select("p", "value").collect()


def connection_transfer_method_from_source(source: "InputSource") -> pl.DataFrame:
    """``connection.transfer_method`` → ``[p, value]``.  None default."""
    df = source.parameter("connection", "transfer_method")
    if df.height == 0:
        return pl.DataFrame(schema={"p": pl.Utf8, "value": pl.Utf8})
    return df.lazy().rename({"name": "p"}).select("p", "value").collect()


# ---------------------------------------------------------------------------
# Existing capacity (object-class scalars, per-class then unioned for `e`)


def _union_existing(source: "InputSource", classes: list[str]) -> pl.DataFrame:
    """Union ``existing`` across the supplied entity classes into one
    long ``[e, value]`` frame.  Returns an empty frame if no class
    contributes a row.
    """
    parts: list[pl.LazyFrame] = []
    for cls in classes:
        try:
            df = source.parameter(cls, "existing")
        except KeyError:
            continue
        if df.height == 0:
            continue
        parts.append(df.lazy().rename({"name": "e"}).select("e", "value"))
    if not parts:
        return pl.DataFrame(schema={"e": pl.Utf8, "value": pl.Float64})
    return pl.concat(parts).collect().sort("e")


def existing_long_from_source(source: "InputSource") -> pl.DataFrame:
    """Per-(entity, value) ``existing`` across unit/node/connection.
    Mirrors flextool's preprocessed ``p_entity_unitsize.csv`` indirectly
    — but here we expose just the raw scalar.
    """
    return _union_existing(source, ["unit", "node", "connection"])


# ---------------------------------------------------------------------------
# Membership relationships (entities-only, no parameter)


def commodity_node_set_from_source(source: "InputSource") -> pl.DataFrame:
    """``commodity__node`` membership set.  Schema: ``[commodity, node]``."""
    return source.entities("commodity__node")


def unit_input_node_set_from_source(source: "InputSource") -> pl.DataFrame:
    """``unit__inputNode`` membership set.  Schema: ``[unit, node]``."""
    return source.entities("unit__inputNode")


def unit_output_node_set_from_source(source: "InputSource") -> pl.DataFrame:
    """``unit__outputNode`` membership set.  Schema: ``[unit, node]``."""
    return source.entities("unit__outputNode")


def connection_node_node_set_from_source(source: "InputSource") -> pl.DataFrame:
    """``connection__node__node`` membership set.  Schema:
    ``[connection, node_1, node_2]`` (the dim suffix disambiguates the
    repeated ``node`` dim class).
    """
    return source.entities("connection__node__node")


def reserve_upDown_group_set_from_source(source: "InputSource") -> pl.DataFrame:
    """``reserve__upDown__group`` membership set.  Schema:
    ``[reserve, upDown, group]``.
    """
    return source.entities("reserve__upDown__group")


# ---------------------------------------------------------------------------
# §5.2.3 — relationship 1d_map / scalar (conversion_flow_coeff, etc.)


def unit_input_conversion_flow_coeff_from_source(source: "InputSource") -> Param | None:
    """``unit__inputNode.conversion_flow_coeff`` → ``Param(("p","source"), …)``.

    Default 1.0 — broadcast over all (unit, node) entities.
    """
    df = source.parameter("unit__inputNode", "conversion_flow_coeff")
    if df.height == 0:
        return None
    return Param(("p", "source"),
                 df.lazy().rename({"unit": "p", "node": "source"})
                          .select("p", "source", "value"))


def unit_output_conversion_flow_coeff_from_source(source: "InputSource") -> Param | None:
    """``unit__outputNode.conversion_flow_coeff`` → ``Param(("p","sink"), …)``."""
    df = source.parameter("unit__outputNode", "conversion_flow_coeff")
    if df.height == 0:
        return None
    return Param(("p", "sink"),
                 df.lazy().rename({"unit": "p", "node": "sink"})
                          .select("p", "sink", "value"))


# ---------------------------------------------------------------------------
# Module catalog (used by the parity test scaffolding to iterate over
# the first-wave Params).  The shape of each entry is:
#
#   (logical_name, callable_returning_frame, fixture_csv_extractor) where
#
#   - logical_name: stable label for parametrized test ids.
#   - callable_returning_frame: takes an InputSource → frame.
#   - fixture_csv_extractor: takes the CSV-loaded ``FlexData`` →
#     the corresponding frame (or None) for parity comparison.
#
# Only entries whose CSV-side has a clean structural mirror are listed
# here.  Helpers without a direct ``FlexData`` field (e.g. method
# discriminator strings consumed by Projection) are exercised by the
# unit-test suite via :class:`InMemoryReader` instead.

# Imported lazily inside the test module to avoid a circular import.

FIRST_WAVE_PARAMS = (
    "p_co2_content",
    "p_constraint_constant",
    "node_type",
    "inflow_method",
    "conversion_method",
    "transfer_method",
    "penalty_up",
    "penalty_down",
    "commodity_node_set",
    "unit_inputNode_set",
    "unit_outputNode_set",
    "connection_node_node_set",
    "reserve_upDown_group_set",
    "unit_input_flow_coef",
    "unit_output_flow_coef",
)


# §5.2.5 — node scalars sliced from p_node.csv
def p_state_self_discharge_from_source(source: "InputSource",
                                      period_filter: pl.DataFrame | None = None,
                                      ) -> Param | None:
    """``node.self_discharge_loss`` → the loss per hour of each storage step, a ``Param`` over ``n`` and the
    authored axes (scalar ``(n,)``, period map ``(n, d)``, time map ``(n, t)``, period-time ``(n, d, t)``;
    ``_self_discharge.loss_coefficients`` joins it on the axes it has).  None without an active period.

    Uses :func:`._param_shapes.resolve_param_shape` → ``broadcast_to_period_time`` (shapes: scalar /
    1d_map[period] / 1d_map[time] / 2d_map[period,time]; stochastic branch periods inherit their anchor).
    Explicit rows only (the schema default is None: no loss); a step a map leaves out has no row (no
    loss), and an entity with no key in the active solve (the silent-label per-entity fallback, #168)
    is absent entirely, which is the same "no loss" outcome.
    """
    resolved = resolve_param_shape(source, "node", "self_discharge_loss", period_filter=period_filter)
    return broadcast_to_period_time(resolved, "n", period_filter)


def p_state_start_from_source(source: "InputSource") -> Param | None:
    """``node.storage_state_start`` → ``Param(("n",), [n, value])``.

    Default ``None`` (schema).  Returns explicit rows only.
    """
    return _entity_scalar_explicit(source, "node", "storage_state_start", "n")


def _storage_behaviour_notices(source: "InputSource", flex_data) -> None:
    """The database version 77 storage notices, for the storage nodes of this solve (each needs its marker).

    * ``storage_default_fix_nothing``: a storage node without its own ``storage_start_end_method`` whose results
      change — when some node had a ``storage_state_start``, the old default ``fix_start`` fixed it at its own
      start value, or at 0 without one (with no start value anywhere it did nothing, the same as ``fix_nothing``
      now).  The upgrade writes ``fix_start`` on the nodes with their own start value, so they are rarely left.
    * ``storage_fix_method_rewritten``: a storage node whose method the upgrade rewrote, gave a 0 start / end, or
      wrote the old default on.
    """
    from flextool.engine import _behaviour_changes as bc
    default_on = bc.has_marker("storage_default_fix_nothing")
    rewritten = bc.marker_json("storage_fix_method_rewritten").get("rewrites") or []
    if not default_on and not rewritten:
        return
    state = getattr(flex_data, "nodeState", None)
    if state is None or state.height == 0:
        return
    storage = [str(n) for n in state.get_column("n").to_list()]
    if default_on and flex_data.p_state_start is not None and flex_data.p_state_start.frame.height > 0:
        explicit = _entity_scalar_explicit(source, "node", "storage_start_end_method", "n")
        authored = set() if explicit is None else {str(n) for n in explicit.frame.get_column("n").to_list()}
        # One printed line per run (how many nodes and the first; owner rule), the names in the log.
        bc.notice("storage_default_fix_nothing", "storage nodes", sorted(n for n in storage if n not in authored),
                  solve="")
    in_solve = set(storage)
    lines = [f"{n} (alternative {alt}: {old} -> {new})" for n, alt, old, new in rewritten if n in in_solve]
    if lines:
        bc.notice("storage_fix_method_rewritten", "storage nodes", lines)


def p_state_end_from_source(source: "InputSource") -> Param | None:
    """``node.storage_state_end`` → ``Param(("n",), [n, value])``: the end state of a fix_end / fix_start_end node,
    a share of its storage capacity.

    Default ``None`` (schema).  Returns explicit rows only.
    """
    return _entity_scalar_explicit(source, "node", "storage_state_end", "n")


# §5.2.7 — process scalars sliced from p_process.csv
# NOTE: ``unit.min_load`` is NOT a direct (p,) scalar.  It is produced as a
# shape-correct (p, d, t) Param by ``_derived.apply_derived_b`` (via
# ``p_min_load_pdt_from_source``) so a period/time Map keeps its per-(d, t)
# semantics instead of being summed in the minFlow_minload constraint.
# See ``specs/fix_map_reading.md`` §5.


# §5.18 — connection scalars
def p_connection_susceptance_from_source(source: "InputSource") -> Param | None:
    """``connection.susceptance`` → ``Param(("p",), [p, value])``.

    Default ``None``.  Used only for DC-power-flow scenarios.  Older
    fixtures may not define ``susceptance`` on the class — treated as
    "no rows".
    """
    return _entity_scalar_explicit(source, "connection", "susceptance", "p")


# ---------------------------------------------------------------------------
# §1.11 — Storage: Map(period→time) parameters

def p_node_availability_from_source(source: "InputSource",
                                     period_filter: pl.DataFrame | None = None,
                                     ) -> Param | None:
    """``node.availability`` → ``Param(("n", "d", "t"))``.

    Δ.17c — uses :func:`._param_shapes.resolve_param_shape`.  Allowed
    shapes: scalar / 1d_map[period] / 1d_map[time] / 2d_map[period,time].
    CSV path slices ``pdtNode.csv`` and filters to nodeState entities at
    the apply site; the helper here returns ALL availability rows.  The
    nodeState filter is applied downstream by ``_load_storage``.
    """
    resolved = resolve_param_shape(
        source, "node", "availability", period_filter=period_filter)
    return broadcast_to_period_time(resolved, "n", period_filter)


def p_storage_state_reference_value_from_source(source: "InputSource",
                                                period_filter: pl.DataFrame | None = None,
                                                ) -> Param | None:
    """``node.storage_state_reference_value`` → ``Param(("n", "d", "t"))``.

    Δ.17c — uses :func:`._param_shapes.resolve_param_shape`.  Allowed
    shapes: scalar / 1d_map[period] / 1d_map[time] / 2d_map[period,time].
    CSV path (``_load_storage``) gates on ``use_reference_value`` set;
    the gate stays on the consumer side.
    """
    resolved = resolve_param_shape(
        source, "node", "storage_state_reference_value",
        period_filter=period_filter)
    return broadcast_to_period_time(resolved, "n", period_filter)
