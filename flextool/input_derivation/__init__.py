"""The run's input → :class:`FlexDataProvider`.

The :mod:`input_derivation` tier sits between the run's input
(:class:`flextool.input_data.InputData`) and the in-cascade
:class:`flextool.engine.preprocess._flex_data_provider.FlexDataProvider`
that the rest of the engine consumes.

Architecture
------------

::

    SpineDB → InputData → input_derivation → FlexDataProvider → cascade

The input checks, the frames of the spec lists
(:mod:`._input_frames`), the DC power flow and the process method read the
:class:`~flextool.input_data.InputData`.  N-1 security, the piecewise curves and
the commodity ladders still read their raw inputs through the
:class:`SpineDBBackend` (or, when they compose other derivation outputs,
the Provider).  Each emits one or more canonical-
schema :class:`polars.DataFrame` objects to the Provider via
``provider.put(key, frame)``.

**No disk writes.**  The derivation tier is purely in-memory; CSV
emission is the Provider's job (``snapshot_processed_inputs`` /
``--csv-dump``).

Hard rules
----------

* No disk writes anywhere in this package.
* No disk-fallback reads.  ``provider`` and ``backend`` are required
  keyword arguments; the derivation fails loudly if either is missing.
* Each derivation populates the Provider via ``provider.put(...)``;
  return values are reserved for derivation-internal carriers (e.g.
  ``ct_method_overrides`` from DC power flow, consumed by process
  method).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
import spinedb_api as api
from flextool import run_warnings
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.spinedb_backend._time_series_maps import read_time_series_as_maps
from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.input_data import load_input

if TYPE_CHECKING:
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.input_data import InputData
    from flextool.input_derivation._input_frames import InputFrames


__all__ = ["run"]


def _provider_key(filename: str) -> str:
    """Canonical Provider key for ``input/<stem>.csv`` style paths.

    Matches the convention in :mod:`flextool.engine.preprocess._provider_io`:
    ``"<parent_dir_name>/<stem>"``.
    """
    p = Path(filename)
    return f"{p.parent.name}/{p.stem}" if p.parent.name else p.stem


def _timestep_keyed_drops() -> dict[str, tuple[list[str], str, frozenset[str]]]:
    """``{spec filename: (key columns, parameter column, parameter names)}`` of the period specs whose
    timestep-keyed rows :func:`_drop_timestep_keyed_rows` drops."""
    from flextool.input_derivation._specs import (
        PD_NODE_DROP_TIMESTEP_KEYS,
        PD_PROCESS_DROP_TIMESTEP_KEYS,
        PD_SOURCE_SINK_DROP_TIMESTEP_KEYS,
    )
    return {
        "input/pd_process.csv": (["process", "processParam", "period"], "processParam",
                                 PD_PROCESS_DROP_TIMESTEP_KEYS),
        "input/pd_node.csv": (["node", "nodeParam", "period"], "nodeParam", PD_NODE_DROP_TIMESTEP_KEYS),
        "input/pd_process_sink.csv": (["process", "sink", "sourceSinkPeriodParam", "period"],
                                      "sourceSinkPeriodParam", PD_SOURCE_SINK_DROP_TIMESTEP_KEYS),
        "input/pd_process_source.csv": (["process", "source", "sourceSinkPeriodParam", "period"],
                                        "sourceSinkPeriodParam", PD_SOURCE_SINK_DROP_TIMESTEP_KEYS),
    }


def _drop_timestep_keyed_rows(frames: InputFrames, spec: dict[str, Any], frame: pl.DataFrame, *, key_cols: list[str],
                              param_col: str, drop_keys: frozenset[str], timesteps: list[str]) -> pl.DataFrame:
    """``frame`` (of the period *spec*) without its rows whose ``period`` is a time step and whose
    ``param_col`` is in ``drop_keys``.

    The period twins of time-series parameters (``pd_process`` / ``pd_node`` / ``pd_process_sink`` /
    ``pd_process_source`` next to their ``pt_*`` specs) also catch silent-``x`` time maps.  A timestep is never a
    period, so those rows would only pollute ``periodAll`` and be copied into the per-roll period lookups.  An
    explicitly period-labelled row (``index_name: "period"``) is never a silent-``x`` leak even when its key
    happens to also be a timestep name (#76): the frame of that index alone is made too and any row it names is
    kept."""
    drop = pl.col(param_col).is_in(list(drop_keys)) & pl.col("period").is_in(timesteps)
    if not frame.select(drop.any()).item():
        return frame
    explicit_period = frames.values(**{**spec, "filter_in_index": "period"})
    is_explicit = (
        frame.join(
            explicit_period.select(key_cols).unique().with_columns(pl.lit(True).alias("__explicit")),
            on=key_cols, how="left",
        )["__explicit"].fill_null(False)
    )
    return (
        frame.with_columns(is_explicit.alias("__explicit"))
        .filter(~drop | pl.col("__explicit"))
        .drop("__explicit")
    )


def _raise_together(checks) -> None:
    """Run every check of *checks* (callables); :class:`FlexToolConfigError` with the errors of all that raised one,
    each check's message a block of its own, in the order of *checks*."""
    errors: list[str] = []
    for check in checks:
        try:
            check()
        except FlexToolConfigError as err:
            errors.append(str(err))
    if errors:
        raise FlexToolConfigError("\n\n".join(errors))


def run(
    db_url: str,
    provider: "FlexDataProvider",
    logger: "logging.Logger | None" = None,
    *,
    scenario_name: "str | None" = None,
    work_folder: "Path | None" = None,
    memory_recorder=None,
    input_data: "InputData | None" = None,
) -> None:
    """Populate *provider* with the canonical ``input/`` + derivation
    frames produced from the Spine database.

    Runs once per run, before the first solve; the per-solve work is
    :mod:`flextool.engine.preprocess.emit._solve_time`.

    Pipeline
    --------

    1. **Spec loops and input checks** — the value types are checked
       first and alone (every value against the schema's type list, before
       anything reads a value); the default-value and entity spec loops
       (``_DEFAULT_VALUES_SPECS``, ``_ENTITY_SPECS``) put their frames under
       ``input/<stem>``; the checks of the user's data (timeline durations,
       inflow and time-series keys, names, connection node pairs,
       constraint keys, period keys, profile links, basic sanity) run next
       and report together; then the parameter spec loop
       (``_PARAMETER_SPECS``).
    2. **DB-driven derivations** — DC power flow and process method (each
       stops the run alone: the later steps read their frames), then every
       remaining check (those that need the process method or the DC lines,
       and the group, membership and unit-of-measure checks), reporting
       together, then the commodity ladders (cumulative, annual, sets).
    3. **Input-frame emitters** — the run's sets and the few frames only
       the input derivation emits
       (:mod:`flextool.engine.preprocess.emit`), each into the Provider.

    Parameters
    ----------
    db_url
        A Spine DB URL string (``sqlite:///...``), opened for the duration
        of the call.
    provider
        Cascade-input :class:`FlexDataProvider`.  All frames land here.
    logger
        Optional logger.  Defaults to ``logging.getLogger(__name__)``.
    scenario_name
        Scenario filter applied to the DB mapping.  ``None``: the
        scenario is that of the filter in *db_url*.
    work_folder
        The run's work folder (the emitters' ``input`` and ``solve_data``
        folders are under it).  When ``None`` defaults to
        :func:`pathlib.Path.cwd`.
    input_data
        The run's input as :func:`flextool.input_data.load_input` made it
        (the scenario of *scenario_name*); loaded here when ``None``.
        N-1 security, the piecewise curves and the commodity ladders still
        take the DB mapping.
    """
    from flextool.spinedb_backend import SpineDBBackend
    from flextool.input_derivation._input_frames import InputFrames
    from flextool.input_derivation._specs import (
        _ENTITY_SPECS,
        _PARAMETER_SPECS,
        _DEFAULT_VALUES_SPECS,
    )
    from flextool.engine.input._input_steps import without_startup_only_arcs
    from flextool.engine.input._storage_step import with_storages
    from flextool.input_derivation._validators import (
        validate_timeline_timestep_duration,
        validate_node_inflow_not_period,
        validate_time_series_keys,
        validate_period_keys,
        validate_names,
        validate_value_types,
        validate_connection_nodes,
        validate_constraint_keys,
        TimeFacts,
        warn_inactive_storages,
        validate_ladder_methods,
        validate_large_failure_methods,
        validate_group_output_memberships,
        validate_capacity_margin_groups,
        validate_group_limit_flags,
        validate_non_sync_one_variable_connections,
        validate_min_load_efficiency_inputs,
        validate_piecewise_linear_inputs,
        validate_connection_node_memberships,
        warn_node_connections,
        validate_units_of_measure,
        validate_connection_delay,
        validate_connection_startup,
        validate_group_increase_reserve_ratio,
        warn_existing_not_whole_units,
        validate_unit_input_shares,
        validate_startup_inputs,
        validate_min_share_of_min_load,
        validate_profile_links,
        validate_zero_conversion_coeff,
        validate_basic_sanity,
        validate_whole_units,
        whole_unit_entities,
        WHOLE_UNIT_CLASSES,
        warn_profiles_as_percent,
    )
    from flextool.engine.preprocess._provider_keys import INPUT_PROCESS_WHOLE_UNITS
    from flextool.input_derivation._dc_power_flow import derive_dc_power_flow
    from flextool.input_derivation._fixed_flow_share import validate_fixed_flow_shares
    from flextool.input_derivation._piecewise import parse_piecewise_curves
    from flextool.input_derivation._process_method import derive_process_method, write_startup_classes
    from flextool.input_derivation._commodity_ladder import (
        derive_commodity_ladder_cumulative,
        derive_commodity_ladder_annual,
    )
    from flextool.input_derivation._commodity_ladder_sets import (
        derive_commodity_ladder_sets,
    )

    if logger is None:
        logger = logging.getLogger(__name__)
    if provider is None:
        raise TypeError("input_derivation.run requires a FlexDataProvider")

    def _mem(label: str, user_label: str) -> None:
        """Emit a phase checkpoint when a recorder was supplied; no-op
        otherwise.  Lets the user follow input-pipeline phase progress
        with section-delta accounting matching the cascade/build
        checkpoints emitted by :mod:`_orchestration`.

        The recorder's log lines are user-visible by default; full
        tracemalloc-peak diagnostics and CSV emission are opt-in via
        ``FLEXTOOL_MEMORY_DIAGNOSTICS=1`` (handled inside the recorder).
        """
        if memory_recorder is not None:
            memory_recorder.checkpoint(label, logger, user_label=user_label)

    wf = work_folder if work_folder is not None else Path.cwd()
    if input_data is None:
        input_data = load_input(db_url, scenario_name, logger=logger)

    def _do(db) -> None:
        # The storage view of the backend, which the derivations read.
        from flextool.spinedb_backend._storage_view_mapping import StorageViewMapping

        # Values of a type the parameter does not take, before the storage view or any check reads a value.
        validate_value_types(input_data)
        db = StorageViewMapping(db)
        # The input with the storages as the engine models them; the frames and the derivations do without the hidden
        # start-up arcs too.
        modelled, view = with_storages(input_data)
        ordinary = without_startup_only_arcs(modelled)[0]
        frames = InputFrames(ordinary)
        backend = SpineDBBackend.__new__(SpineDBBackend)
        backend._db = db                              # type: ignore[attr-defined]
        backend._api = api                            # type: ignore[attr-defined]
        backend._scenario_name = scenario_name        # type: ignore[attr-defined]

        # Step 1 — the frames of the spec lists.
        for spec in _DEFAULT_VALUES_SPECS:
            provider.put(_provider_key(spec["filename"]), frames.defaults(
                cl_pars=spec["cl_pars"], header=spec["header"], filter_in_type=spec.get("filter_in_type")))

        for spec in _ENTITY_SPECS:
            provider.put(_provider_key(spec.filename), frames.entities(
                classes=spec.classes, header=spec.header, entity_dimens=spec.entity_dimens))

        # The checks of the input values report together: one FlexToolConfigError with the errors of all of them
        # (their warnings are printed as they go), so a database with several kinds of mistake needs one rerun.
        # The storage input errors and warnings are StorageViewMapping's, above: this one repeats none.
        facts = TimeFacts(input_data)
        _raise_together((
            lambda: validate_timeline_timestep_duration(input_data, facts),
            lambda: validate_node_inflow_not_period(modelled, facts),
            lambda: validate_time_series_keys(modelled, facts),
            lambda: validate_names(input_data, facts.period_names, facts.timesteps),
            lambda: validate_connection_nodes(input_data),
            lambda: validate_constraint_keys(input_data),
            lambda: validate_period_keys(input_data, facts),
            lambda: validate_profile_links(input_data, modelled, view),
            lambda: validate_basic_sanity(input_data, modelled, facts.solves),
            lambda: validate_whole_units(input_data, facts),
            lambda: validate_zero_conversion_coeff(input_data),
            lambda: warn_inactive_storages(input_data),
        ))

        # Every time step of the scenario's timelines (the steps ``input/timeline.csv`` holds, in the form the spec
        # frames carry).
        timesteps = sorted(facts.timesteps)
        timestep_keyed_drops = _timestep_keyed_drops()
        for named in _PARAMETER_SPECS:
            spec = {k: v for k, v in named.items() if k != "filename"}
            frame = frames.values(**spec)
            drop = timestep_keyed_drops.get(named["filename"])
            if drop is not None:
                key_cols, param_col, drop_keys = drop
                frame = _drop_timestep_keyed_rows(
                    frames, spec, frame, key_cols=key_cols, param_col=param_col, drop_keys=drop_keys,
                    timesteps=timesteps)
            provider.put(_provider_key(named["filename"]), frame)
        provider.put(INPUT_PROCESS_WHOLE_UNITS, pl.DataFrame(
            {"process": [e for cls in WHOLE_UNIT_CLASSES for e in whole_unit_entities(input_data, cls)]},
            schema={"process": pl.Utf8}))
        # The startup classes (no_startup / linear / binary) in place of the startup_method members.
        write_startup_classes(provider)
        warn_profiles_as_percent(input_data)
        _mem("spine_db_read_end", "Spine DB loaded")

        # Step 2 — DB-driven derivations.
        ct_method_overrides = derive_dc_power_flow(ordinary, facts, provider, logger, backend)
        derive_process_method(
            ordinary, provider, logger,
            ct_method_overrides=ct_method_overrides,
            # (A curve of an unknown period counts here: its error comes with the checks below.)
            curves=parse_piecewise_curves(db).frame,
        )
        # The checks that read the process method or the DC power-flow lines (and the others that read the
        # database only), together: one FlexToolConfigError with the errors of all of them, before the ladder
        # derivations (which need validate_ladder_methods to have passed).
        _raise_together((
            lambda: validate_unit_input_shares(input_data),
            lambda: validate_fixed_flow_shares(input_data),
            lambda: validate_startup_inputs(input_data, modelled, provider),
            lambda: validate_min_load_efficiency_inputs(input_data),
            lambda: validate_piecewise_linear_inputs(
                input_data, facts, parse_piecewise_curves(db, facts.period_names)),
            lambda: validate_min_share_of_min_load(input_data, provider),
            lambda: validate_ladder_methods(input_data),
            lambda: validate_connection_delay(input_data),
            lambda: validate_connection_startup(input_data, provider),
            lambda: validate_large_failure_methods(modelled, provider),
            lambda: validate_group_increase_reserve_ratio(input_data),
            lambda: validate_capacity_margin_groups(modelled),
            lambda: validate_group_limit_flags(input_data),
            lambda: validate_non_sync_one_variable_connections(modelled, provider),
            lambda: validate_group_output_memberships(modelled, view),
            lambda: validate_connection_node_memberships(input_data),
            lambda: warn_node_connections(modelled),
            lambda: validate_units_of_measure(input_data, modelled),
        ))
        derive_commodity_ladder_cumulative(backend, provider, logger)
        derive_commodity_ladder_annual(backend, provider, logger)
        derive_commodity_ladder_sets(backend, provider)
        _mem("db_derivations_end", "DB-driven derivations done")

        # Step 3 — write_input-time native preprocessing emitters.
        # Each emit_* threads the Provider directly so frames flow into
        # memory rather than disk.
        from flextool.engine.preprocess.emit import _calc_params as _calc
        from flextool.engine.preprocess.emit import _leaf_sets as _leaf
        from flextool.engine.preprocess.emit import _mid_sets as _mid
        from flextool.engine.preprocess.emit._solve_time import emit_run_sets
        input_dir = wf / "input"
        solve_data_dir = wf / "solve_data"
        os.makedirs(solve_data_dir, exist_ok=True)
        # The sets of the input frames (a run emits them again once its cascade has rewritten some of those
        # frames, :func:`emit_run_sets`), then the ones only the input derivation emits.
        emit_run_sets(input_dir, solve_data_dir, provider=provider)
        _mid.emit_node_storage_binding_method(input_dir, solve_data_dir, provider=provider)
        _mid.emit_node_penalty_method(input_dir, solve_data_dir, provider=provider)
        _calc.emit_entity_total_caps(input_dir, solve_data_dir, provider=provider)
        warn_existing_not_whole_units(input_data, provider)
        _leaf.emit_node_state_subsets(solve_data_dir, provider=provider)

        _mem("preprocessing_writers_end", "Preprocessing writers done")

    scen_config = (
        api.filters.scenario_filter.scenario_filter_config(scenario_name)
        if scenario_name else None
    )
    with open_database_mapping(db_url) as db:
        if scen_config is not None:
            api.filters.scenario_filter.scenario_filter_from_dict(db, scen_config)
        read_time_series_as_maps(db)   # Spine time series are read as time maps
        # Hot-load the DB: fetching upfront is faster than repeated
        # parameter_value lookups.
        db.fetch_all("entity")
        db.fetch_all("parameter_value")
        os.makedirs(wf / "input", exist_ok=True)
        # The coded warnings of the pass (flextool.run_warnings) print one line per code when it ends.
        with run_warnings.collecting():
            _do(db)
