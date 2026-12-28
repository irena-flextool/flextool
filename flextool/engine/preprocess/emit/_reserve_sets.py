"""Reserve calculated params — per-solve emitters.

Fired per-solve from ``_solve_time.run`` at batches 43, 44 and 49.

Three public entry points:

* :func:`emit_pdtReserve_upDown_group` — mod L1319.  4-branch hourly
  resolution for reserve groups, emitting ``pdtReserve_upDown_group.csv``
  ``(reserve, upDown, group, param, period, time, value)``.
* :func:`emit_process_reserve_upDown_node_active` — keeps the
  ``process_reserve_upDown_node`` rows of the reserves with a requirement
  (:func:`~flextool.engine.preprocess._reserve_methods.demanded_reserves`:
  a nonzero summed reservation across the matching
  ``reserve__upDown__group`` × ``dt`` cross product, or a dynamic / n-1
  group driven by a ratio, the group's own ``increase_reserve_ratio``
  included).
* :func:`emit_process_reserve_filters` — mod L1660-1668.  Emits the two
  ``> 0`` filter sets of the active rows (``increase_reserve_ratio`` /
  ``large_failure_ratio``), which ``model/_reserve.load_data`` reads.

Output CSVs (4 total):

* ``pdtReserve_upDown_group.csv``
* ``process_reserve_upDown_node_active.csv``
* ``process_reserve_upDown_node_increase_reserve_ratio.csv``
* ``process_reserve_upDown_node_large_failure_ratio.csv``

Reuse note
----------

``flextool.engine.model._reserve`` consumes these CSVs as RHS / domain
inputs (``prundt`` for v_reserve, ``pdtReserve_upDown_group_reservation``
for the balance constraint, etc.) but does not derive them — it is a
constraint-builder that runs *after* preprocessing.  No code is shared
across the port boundary; this module mirrors the legacy emitter's
shape verbatim for byte-identical parity.

Float values formatted with ``repr(float(v))`` for byte-identical
parity with the legacy emitter.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _cell_str,
    _emit,
    _provider_key,
    _read_keyed4_float,
    _read_keyed5_float,
    _read_n_col,
    _read_pairs,
    _read_pairs_to_dict,
    _read_singles,
)
from flextool.engine.preprocess._reserve_methods import demanded_reserves
from flextool.engine.preprocess.emit._pdt_lookup import (
    _anchor_fan_members,
    _check_pbt_branch_coverage,
    _check_pre_reveal_reads_have_forecast,
    _check_forecast_covers_horizon,
    _check_ungrouped_reads_have_realized_branch,
    read_fan_for_d,
)
from flextool.engine.preprocess.emit._vectorize import (
    _to_utf8_frame,
    _value_lookup,
    build_entity_dt_grid,
    build_fold_frame,
    coalesce_value,
    collect_value_frame,
)


# ---------------------------------------------------------------------------
# I/O contract: legacy emitters in this family used
# ``path.open("w") + fh.write(...)`` with plain ``\n`` line terminators
# (no CRLF), so the default polars ``write_csv`` line ending matches
# byte-for-byte.  Float cells are pre-rendered with ``repr(float(v))``
# by the ``derive_*`` builders, so the underlying frame is all-``Utf8``
# and polars does no extra numeric formatting at emission time.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Native-frame readers — same shape as _inflow_scaling / _pdt_lookup
# helpers.  The legacy emitter wrote plain text with ``repr(v)``; these
# read the in-memory polars frame directly via
# ``provider.get(_provider_key(path))`` instead of round-tripping through
# CSV text.
#
# Type-fidelity contract — reproduce *exactly* what ``line.split(",")``
# over a ``DataFrame.write_csv`` serialisation would have yielded:
#
#   * Key columns (dict-key / structural string positions) were string
#     cells.  ``write_csv`` serialises ``null`` → ``""`` and any scalar
#     to its textual form; we coerce each key cell with :func:`_cell_str`
#     and apply the original truthiness guard to the *string* form so a
#     null cell is skipped while a literal ``"0"`` is kept.
#   * Value columns were re-coerced with ``float(...)``.  We apply the same
#     coercion to the native cell and widen the legacy ``except
#     ValueError`` to ``except (ValueError, TypeError)`` so a null value
#     cell is skipped (matching the legacy empty-string ``ValueError``).
#
# ``provider.get`` returns data rows only (no header), so there is no
# header row to skip; an empty / missing frame yields the same empty
# output the legacy loop produced.
# ---------------------------------------------------------------------------


def _read_pbt_reserve(
    path: Path,
    *, provider: "object | None" = None,
) -> dict[tuple[str, str, str, str, str, str, str], float]:
    """``pbt_reserve__upDown__group.csv`` →
    {(r, ud, g, param, branch, ts, t): float}.  Malformed / non-numeric
    rows silently skipped (matches legacy)."""
    out: dict[tuple[str, str, str, str, str, str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 8:
            continue
        c = [_cell_str(row[i]) for i in range(7)]
        if all(c):
            try:
                out[(c[0], c[1], c[2], c[3], c[4], c[5], c[6])] = float(row[7])
            except (ValueError, TypeError):
                continue
    return out


# The only time parameter of a reserve group (flextool_base.dat L183).
_RESERVE_TIME_PARAM = "reservation"


# ---------------------------------------------------------------------------
# write_pdtReserve_upDown_group  (mod L1319)
# ---------------------------------------------------------------------------


def derive_pdtReserve_upDown_group(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> pl.DataFrame:
    """Build the canonical ``pdtReserve_upDown_group`` frame
    ``(reserve, upDown, group, param, period, time, value)``.

    The value of a cell is the first that exists of: the stochastic fold (a group with ``include_stochastics``), the
    parent-period fold (the realized branch), the time map, the constant, 0 (``build_fold_frame`` and ``coalesce``, as
    :func:`~._period_params.derive_pdtProfile`; no period axis).

    Value column is pre-rendered with ``repr(float(v))`` for byte
    parity with the legacy emitter.

    Consumer besides the seeds: the DB-direct readers take the values of entities authoring a
    stochastic-time map from this frame (``_param_shapes.STOCHASTIC_TIME_PARAMS``), so it stays emitted
    while that registry names it, even once the seeds are retired.
    """
    key_cols = ["reserve", "upDown", "group", "param"]
    out_cols = [*key_cols, "period", "time"]
    rug = _read_n_col(
        solve_data_dir / "reserve__upDown__group.csv", 3, provider=provider,
    )
    if not rug:  # no reserves: the small queries below would cost each roll a few ms
        return _to_utf8_frame((*out_cols, "value"), [])
    pbt = _read_pbt_reserve(
        solve_data_dir / "pbt_reserve__upDown__group.csv", provider=provider,
    )
    pt = _value_lookup(provider.get(_provider_key(solve_data_dir / "pt_reserve__upDown__group.csv")),
                       (0, 1, 2, 3, 4), 5, [*key_cols, "time"], "v_pt", nonempty_keys=True)
    p = _value_lookup(provider.get(_provider_key(input_dir / "p_reserve__upDown__group.csv")),
                      (0, 1, 2, 3), 4, key_cols, "v_p", nonempty_keys=True)

    ts_for_d = _read_pairs_to_dict(
        solve_data_dir / "first_timesteps.csv", 0, provider=provider,
    )
    tb_for_d = _read_pairs_to_dict(
        solve_data_dir / "solve_branch__time_branch.csv", 0, provider=provider,
    )
    pe_for_d = _read_pairs_to_dict(
        solve_data_dir / "period__branch.csv", 1, provider=provider,
    )
    groups_stoch = frozenset(
        _read_singles(
            input_dir / "groupIncludeStochastics.csv", provider=provider,
        )
    )

    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    # A reserve group outside every include_stochastics group reads the realized branch's value
    # (branch 2 below); a forecasts-only fan has none, so its stochastic-time reservation is an
    # input error rather than a silent fall-through to the default 0.
    # A reservation that authors only some of a fan's forecasts is an input error as well.
    rug_set = set(rug)
    fan_for_d = read_fan_for_d(solve_data_dir, provider=provider)
    anchor_members = _anchor_fan_members(solve_data_dir / "period__branch.csv", provider=provider)
    pbt_in_use = {k: v for k, v in pbt.items() if k[:3] in rug_set}
    _check_ungrouped_reads_have_realized_branch(
        pbt_in_use, 3, groups_stoch, anchor_members,
        tb_for_d, ts_for_d, member_pos=2, fan_for_d=fan_for_d, kind="reserve",
    )
    _check_pbt_branch_coverage(pbt_in_use, 3, anchor_members, tb_for_d, ts_for_d, fan_for_d, kind="reserve")
    # The forecast made at the fan start must cover every step from the fan on (items 255, 307).
    # Before the reveal, a period reads the forecast made when the solve or roll starts, and it must cover it.
    _check_pre_reveal_reads_have_forecast(pbt_in_use, 3, groups_stoch, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                          solve_data_dir, provider=provider, member_pos=2, kind="reserve")
    _check_forecast_covers_horizon(pbt_in_use, 3, groups_stoch, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                          solve_data_dir, provider=provider, member_pos=2, kind="reserve")

    fold = build_fold_frame(
        pbt=pbt_in_use, pbt_key_cols=key_cols, out_key_cols=out_cols, ts_for_d=ts_for_d, tb_for_d=tb_for_d,
        pe_for_d=pe_for_d, stoch_entities=groups_stoch, stoch_filter_cols=["group"], periods=[d for d, _t in dt],
        fan_for_d=fan_for_d,
    )
    out = (build_entity_dt_grid([(*key, _RESERVE_TIME_PARAM) for key in rug], dt, key_cols=key_cols)
           .join(pt, on=[*key_cols, "time"], how="left")
           .join(p, on=key_cols, how="left"))
    out = (out.join(fold, on=out_cols, how="left") if fold is not None
           else out.with_columns(pl.lit(None, dtype=pl.Float64).alias("v_fold")))
    # A fold of -0.0 is written as 0.0.
    v_fold = pl.when(pl.col("v_fold") == 0.0).then(0.0).otherwise(pl.col("v_fold"))
    return collect_value_frame(
        out.with_columns(coalesce_value([v_fold, pl.col("v_pt"), pl.col("v_p"), pl.lit(0.0)])), key_cols=out_cols)


def emit_pdtReserve_upDown_group(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``pdtReserve_upDown_group`` to the Provider."""
    _emit(
        provider, "solve_data/pdtReserve_upDown_group.csv",
        derive_pdtReserve_upDown_group(
            input_dir, solve_data_dir, provider=provider,
        ),
    )


# ---------------------------------------------------------------------------
# write_process_reserve_upDown_node_active_and_prundt  (mod L1321-1322)
# ---------------------------------------------------------------------------


def _compute_process_reserve_active(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> list[tuple[str, str, str, str]]:
    """The active ``(p, r, ud, n)`` rows.

    A relationship is active when its ``(r, ud)`` has a requirement
    (:func:`~flextool.engine.preprocess._reserve_methods.demanded_reserves`);
    ``params/_derived.prundt_from_source`` applies the same rule to the DB.
    """
    prun = _read_n_col(
        input_dir / "process__reserve__upDown__node.csv", 4, provider=provider,
    )
    # The reserves whose reservation, summed over their groups and the solve's steps, is not 0.
    reservation_pairs: set[tuple[str, str]] = set()
    groups = _read_n_col(solve_data_dir / "reserve__upDown__group.csv", 3, provider=provider)
    if prun and groups:
        reservation = _value_lookup(
            provider.get(_provider_key(solve_data_dir / "pdtReserve_upDown_group.csv")), (0, 1, 2, 4, 5), 6,
            ["reserve", "upDown", "group", "period", "time"], "value", param=(3, _RESERVE_TIME_PARAM),
            nonempty_keys=True)
        steps = pl.DataFrame(_read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider),
                             schema={"period": pl.Utf8, "time": pl.Utf8}, orient="row")
        reservation_pairs.update(
            reservation.join(pl.DataFrame(groups, schema={"reserve": pl.Utf8, "upDown": pl.Utf8, "group": pl.Utf8},
                                          orient="row"), on=["reserve", "upDown", "group"], how="inner")
            .join(steps, on=["period", "time"], how="inner")
            .group_by("reserve", "upDown").agg(pl.col("value").sum())
            .filter(pl.col("value") != 0.0)
            .select("reserve", "upDown").iter_rows())

    # Dynamic / n-1 requirements are reserve demand by themselves
    # (``demanded_reserves``).
    group_methods: list[tuple[str, ...]] = []
    for method in ("dynamic", "n_1"):
        group_methods += _read_n_col(
            solve_data_dir / f"reserve__upDown__group__method_{method}.csv", 4,
            provider=provider,
        )
    group_nodes = _read_n_col(input_dir / "group__node.csv", 2, provider=provider)
    prun_set = set(prun)
    ratios: dict[tuple[str, str, str, str], dict[str, float]] = {}
    for (p, r, ud, n, param), v in _read_keyed5_float(
        input_dir / "p_process__reserve__upDown__node.csv", provider=provider,
    ).items():
        if param in ("increase_reserve_ratio", "large_failure_ratio") \
                and (p, r, ud, n) in prun_set:
            ratios.setdefault((p, r, ud, n), {})[param] = v
    demanded = demanded_reserves(
        reservation_pairs=reservation_pairs,
        group_methods=group_methods,
        group_nodes=group_nodes,
        relationship_ratios=ratios,
        group_ratios={(r, ud, g): v for (r, ud, g, param), v in _read_keyed4_float(
            input_dir / "p_reserve__upDown__group.csv", provider=provider,
        ).items() if param == "increase_reserve_ratio"},
    )

    # ``prun`` order (byte parity of the emitted CSVs).
    active_rows = [(p, r, ud, n) for (p, r, ud, n) in prun
                   if (r, ud) in demanded]
    return active_rows


def emit_process_reserve_upDown_node_active(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``process_reserve_upDown_node_active`` to the Provider."""
    active_rows = _compute_process_reserve_active(
        input_dir, solve_data_dir, provider=provider,
    )
    # The active rows feed the reserve filters below; ``prundt`` is DB-direct (``_derived.prundt_from_source``).
    _emit(
        provider,
        "solve_data/process_reserve_upDown_node_active.csv",
        _to_utf8_frame(
            ("process", "reserve", "upDown", "node"), active_rows,
        ),
    )


# ---------------------------------------------------------------------------
# emit_process_reserve_filters  (mod L1660-1668)
# ---------------------------------------------------------------------------


def _compute_reserve_filters(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> tuple[list[tuple[str, str, str, str]], list[tuple[str, str, str, str]]]:
    """The active ``(process, reserve, upDown, node)`` rows with a positive ``increase_reserve_ratio`` and with a
    positive ``large_failure_ratio``."""
    p_prn = _read_keyed5_float(
        input_dir / "p_process__reserve__upDown__node.csv", provider=provider,
    )
    active = _read_n_col(
        solve_data_dir / "process_reserve_upDown_node_active.csv", 4,
        provider=provider,
    )
    incr_rows: list[tuple[str, str, str, str]] = []
    lf_rows: list[tuple[str, str, str, str]] = []
    for (p, r, ud, n) in active:
        if p_prn.get((p, r, ud, n, "increase_reserve_ratio"), 0.0) > 0:
            incr_rows.append((p, r, ud, n))
        if p_prn.get((p, r, ud, n, "large_failure_ratio"), 0.0) > 0:
            lf_rows.append((p, r, ud, n))
    return incr_rows, lf_rows


def emit_process_reserve_filters(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit the increase-reserve-ratio and large-failure-ratio process filters to the Provider (the
    reliability is DB-direct, ``params._direct``)."""
    incr_rows, lf_rows = _compute_reserve_filters(
        input_dir, solve_data_dir, provider=provider,
    )
    _emit(
        provider,
        "solve_data/process_reserve_upDown_node_increase_reserve_ratio.csv",
        _to_utf8_frame(
            ("process", "reserve", "upDown", "node"), incr_rows,
        ),
    )
    _emit(
        provider,
        "solve_data/process_reserve_upDown_node_large_failure_ratio.csv",
        _to_utf8_frame(
            ("process", "reserve", "upDown", "node"), lf_rows,
        ),
    )
