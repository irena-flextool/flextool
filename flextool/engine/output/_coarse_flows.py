"""The variables of coarse processes on the solve's steps.

A coarse process (``FlexData.processCoarse``, :func:`flextool.engine.preprocess.params._coarse.coarse_process_frames`)
has one column per coarse step of its nodes for each of its time-indexed variables (:data:`COARSE_VARS`): the LP
row is keyed by the step's first fine step ``b_first``.  So do the angle of a coarse-angle node and the inertia /
non-synchronous slack of a group whose row is averaged over coarse steps (:data:`COARSE_VAR_STEPS`).  Every reader
that needs the values on the solve's steps expands them to every fine step of the coarse step, by the variable's mode:

* ``copy`` — a *level* that holds through the whole step (a flow is a rate in MW per unitsize, units online a
  count, a reserve a capacity held): the value is copied to each fine step, so ``energy = Σ_t flow · Δt`` stays
  the LP's energy and the Δt-weighted means of units online and of the reserve are the LP's;
* ``first`` — an *event* at the step's start (units started / shut down): the whole value stays at the first fine
  step and the other fine steps get 0, so totals and costs (Σ_t) are the LP's, an integer unit shows whole
  start-ups, and the minimum up / down time history (``params._mintime.history_hours_to_end``) has the event at
  the start of its step.

Every such reader goes through this module:

* :func:`var_values` — ``Solution.value`` of a variable on every fine step (CO2 accumulator, fix_usage handoff,
  the ramp and online roll carries, the online pin and history handoffs);
* :func:`net_flow_values` — the flows, those of a one-variable connection as its net flow;
* :func:`expand_coarse` — the same for an LP-shaped long frame;
* :func:`expand_steps` — the same with the coarse steps given: the reader of the output parquets
  (:func:`flextool.process_outputs.read_highs_solution.variable_cells`).

A value is only ever written to a fine step that the LP does not have a column for, so an LP whose processes are
all fine (no coarse process, or a solve that kept the process fine) is returned unchanged.  The raw horizon dump
(:mod:`flextool.engine.output._horizon_dump`) stays LP-shaped: it writes the LP's columns, a coarse process's at
``b_first`` only.  Benders reads only the half-flows of cross-region arcs, which are never coarse.
"""
from __future__ import annotations

import polars as pl

#: The variables whose coarse columns live on coarse steps -> how a value reaches the other fine steps of its
#: step (module docstring): ``copy`` the value, or keep it at the ``first`` fine step (0 at the others).
COARSE_VARS: dict[str, str] = {
    "v_flow": "copy", "v_flow_back": "copy",
    "v_online_linear": "copy", "v_online_integer": "copy", "v_reserve": "copy", "v_exact_forward": "copy",
    "v_full_unit_fails": "copy", "v_any_subunit_online": "copy",
    "v_startup_linear": "first", "v_startup_integer": "first",
    "v_shutdown_linear": "first", "v_shutdown_integer": "first",
    "v_ramp_up": "first", "v_ramp_down": "first",
    "v_angle": "copy", "vq_inertia": "copy", "vq_non_synchronous": "copy",
    # a coarse process's profile deviation (compliance fees): a level per coarse step, as its flow
    "vq_profile_flow_above": "copy", "vq_profile_flow_below": "copy",
    # the slack of a coarse process's market flow fix: a level per coarse step, as its flow
    "vq_flow_fix": "copy",
    # the slack of a coarse process's market reserve award: a level per coarse step, as its reserve
    "vq_reserve_fix": "copy",
    # the overload of a coarse line after an outage: a level per coarse step where all its rows are averaged over it
    "vq_n_1_overload_forward": "copy", "vq_n_1_overload_back": "copy",
}

#: The variables of :data:`COARSE_VARS` that are not keyed by a process -> whose coarse steps they take: the
#: coarse-angle nodes (``flex_data.coarse_angle_steps``) or the row partition of a row-rule family
#: (``flex_data.coarse_row_partition``: the slack has the steps of its row).  The others take the coarse processes' steps.
#: The N-1 overloads (:data:`HELD_VARS`) have no list of steps.
COARSE_VAR_STEPS: dict[str, str] = {"v_angle": "angle", "vq_inertia": "inertia", "vq_non_synchronous": "non_sync"}

#: The overloads of N-1 security: of a line whose every row is averaged they have a column at the first step of a coarse step,
#: which holds until the next column.  The lines and steps with a row (``model._n_1_security.overload_cells``) say how far.
HELD_VARS = ("vq_n_1_overload_forward", "vq_n_1_overload_back")


def coarse_steps(flex_data, name: "str | None" = None) -> "pl.DataFrame | None":
    """``(key, d, b_first, t)`` (Utf8) of the coarse entities of variable ``name`` in ``flex_data``
    (:data:`COARSE_VAR_STEPS`; default and any other name: the coarse processes, key ``p``); ``None`` without
    any."""
    if name in HELD_VARS:
        raise ValueError(f"coarse_steps: {name} has no list of coarse steps (HELD_VARS); read it with expand_coarse")
    if flex_data is None:
        return None
    kind = COARSE_VAR_STEPS.get(name or "")
    if kind is None:
        steps = getattr(flex_data, "process_coarse_step", None)
        cols = ("p", "d", "b_first", "t")
    elif getattr(flex_data, "process_coarse_step", None) is None or flex_data.process_coarse_step.height == 0:
        return None
    elif kind == "angle":
        from flextool.engine.preprocess.flex_data import coarse_angle_steps

        steps, cols = coarse_angle_steps(flex_data), ("n", "d", "b_first", "t")
    else:
        from flextool.engine.preprocess.flex_data import coarse_row_partition

        steps, cols = coarse_row_partition(flex_data, kind), ("g", "d", "b_first", "t")
    if steps is None or steps.height == 0:
        return None
    return steps.select(*(pl.col(c).cast(pl.Utf8) for c in cols))


def expand_coarse(frame: "pl.DataFrame | None", flex_data, *, mode: str = "copy", p: str = "p", d: str = "d",
                  t: str = "t", value: str = "value", name: "str | None" = None) -> "pl.DataFrame | None":
    """``frame`` (an LP-shaped frame of a :data:`COARSE_VARS` variable: key columns with the entity key ``p``,
    ``d``, ``t``, and ``value``) with each coarse row at a coarse step's first fine step written to the other fine
    steps of the step that the frame has no row for: its value (``mode="copy"``) or 0 (``mode="first"``).  The
    coarse steps are those of variable ``name`` (:func:`coarse_steps`).  Rows keep the frame's order (each added
    row right after its source row, then in solve order) and dtypes; the other columns are copied unchanged."""
    if mode not in ("copy", "first"):
        raise ValueError(f"expand_coarse: unknown mode {mode!r}")
    if name in HELD_VARS:
        return _held(frame, flex_data)
    steps = coarse_steps(flex_data, name)
    if frame is None or steps is None or frame.height == 0:
        return frame
    return expand_steps(frame, steps, mode=mode, p=p, d=d, t=t, value=value)


def _held(frame: "pl.DataFrame | None", flex_data) -> "pl.DataFrame | None":
    """*frame* ``(p, d, t, value)`` of one of :data:`HELD_VARS` on every step in which its line has a row."""
    from flextool.engine.model._n_1_security import overload_cells

    steps = getattr(flex_data, "process_coarse_step", None)
    if frame is None or frame.height == 0 or steps is None or steps.height == 0:
        return frame
    keys = ["p", "d", "t"]
    held = (overload_cells(flex_data).join(frame.select(pl.col(keys).cast(pl.Utf8), "value"), on=keys, how="left", maintain_order="left")
            .with_columns(pl.col("value").forward_fill().over("p")))
    if held["value"].null_count():
        raise ValueError("an N-1 overload without a column at the first step of its line")
    return held.select(pl.col(c).cast(frame.schema[c]) for c in frame.columns)


def expand_steps(frame: pl.DataFrame, steps: pl.DataFrame, *, mode: str, p: str, d: str, t: str,
                 value: str = "value") -> pl.DataFrame:
    """:func:`expand_coarse` with the coarse steps ``steps`` ``(key, d, b_first, t)`` (Utf8) given."""
    keys = [c for c in frame.columns if c != value]
    others = (steps.filter(pl.col("t") != pl.col("b_first")).with_row_index("__j", offset=1)
              .rename({steps.columns[0]: "__p", "d": "__d", "b_first": "__b", "t": "__t"}))
    lead = frame.with_row_index("__i")
    copies = (lead.with_columns(pl.col(p).cast(pl.Utf8).alias("__p"), pl.col(d).cast(pl.Utf8).alias("__d"),
                                pl.col(t).cast(pl.Utf8).alias("__b"))
              .join(others, on=["__p", "__d", "__b"], how="inner")
              .with_columns(pl.col("__t").cast(frame.schema[t]).alias(t))
              .select(*frame.columns, "__i", "__j")
              .join(frame.select(keys), on=keys, how="anti"))
    if copies.height == 0:
        return frame
    if mode == "first":
        copies = copies.with_columns(pl.lit(0.0).cast(frame.schema[value]).alias(value))
    out = pl.concat([lead.with_columns(pl.lit(0, dtype=pl.UInt32).alias("__j")).select(copies.columns), copies])
    return out.sort("__i", "__j").select(frame.columns)


def var_values(sol, flex_data, name: str) -> "pl.DataFrame | None":
    """``sol.value(name)`` on every fine step (:func:`expand_coarse` by the mode of :data:`COARSE_VARS`; any other
    variable as it is); ``None`` when the solution has no such variable."""
    if sol is None or name not in getattr(sol, "_vars", {}):
        return None
    frame = sol.value(name)
    if name not in COARSE_VARS or frame is None or frame.height == 0:
        return frame
    return expand_coarse(frame, flex_data, mode=COARSE_VARS[name], p=frame.columns[0], name=name)


def net_flow_values(sol, flex_data) -> "pl.DataFrame | None":
    """``[p, source, sink, d, t, value]``: ``v_flow`` on every fine step (:func:`var_values`), less ``v_flow_back`` on the
    arc of a one-variable connection: its flow from source to sink, negative where it runs the other way."""
    flow = var_values(sol, flex_data, "v_flow")
    back = var_values(sol, flex_data, "v_flow_back")
    if flow is None or flow.height == 0 or back is None or back.height == 0:
        return flow
    keys = ["p", "source", "sink", "d", "t"]
    return (flow.join(back.select(*keys, __back="value"), on=keys, how="left", maintain_order="left")
            .select(*keys, value=pl.col("value") - pl.col("__back").fill_null(0.0)))


def var_is_integer(sol, name: str) -> bool:
    """True when the solution's variable *name* has integer columns, also when they were fixed for the prices (False when it has none or is
    continuous, as ``v_online_integer`` is in a solve that relaxes integers)."""
    from flextool.engine.solve._solver_dispatch import integer_variables

    return sol is not None and name in integer_variables(sol)


def var_values_at(sol, flex_data, name: str, d: str, t: str) -> "pl.DataFrame | None":
    """:func:`var_values` on the one fine step ``(d, t)`` alone: reads only the LP columns at ``(d, t)`` and, of a
    coarse entity, at the first fine step of its coarse step holding ``(d, t)``, and expands just that step (the
    roll-end handoffs read one step: the whole variable need not be materialised).  ``None`` when the solution has
    no such variable."""
    if sol is None or name not in getattr(sol, "_vars", {}):
        return None
    var = sol._vars[name]
    frame = var.frame
    in_d = frame.filter(pl.col("d").cast(pl.Utf8) == str(d))
    rows = in_d.filter(pl.col("t").cast(pl.Utf8) == str(t))
    steps = coarse_steps(flex_data, name) if name in COARSE_VARS else None
    if steps is not None:
        e = steps.columns[0]
        held = steps.filter((pl.col("d") == str(d)) & (pl.col("t") == str(t))).select(e, "b_first")
        steps = steps.filter(pl.col("d") == str(d)).join(held, on=[e, "b_first"], how="semi")
        key = var.dims[0]
        firsts = (in_d.filter(pl.col("t").cast(pl.Utf8).is_in(held["b_first"].unique().implode())
                              & (pl.col("t").cast(pl.Utf8) != str(t)))
                  .with_columns(pl.col(key).cast(pl.Utf8).alias("__e"), pl.col("t").cast(pl.Utf8).alias("__b"))
                  .join(held.rename({e: "__e", "b_first": "__b"}), on=["__e", "__b"], how="semi")
                  .drop("__e", "__b"))
        rows = pl.concat([rows, firsts])
    vals = sol.col_value[rows["col_id"].to_numpy()]
    out = rows.select(*var.dims).with_columns(value=pl.Series(vals, dtype=pl.Float64))
    if steps is not None and steps.height > 0 and out.height > 0:
        out = expand_steps(out, steps, mode=COARSE_VARS[name], p=var.dims[0], d="d", t="t", value="value")
    return out.filter((pl.col("d").cast(pl.Utf8) == str(d)) & (pl.col("t").cast(pl.Utf8) == str(t)))
