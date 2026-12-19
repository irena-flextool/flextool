"""The process-arc sets and parameters: the delayed partitions, the profile-method connection, the zero-coefficient
and ramp-limit arcs, the small set derivations, ``p_process_delay_weight``, ``peedt``, ``p_flow_max`` and
``p_storage_state_reference_price``.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
from flextool.engine.preprocess._provider_io import (
    _emit,
    _provider_key,
)
from flextool.engine.preprocess.emit._arc_unions._common import (
    _cell_str,
    _drop_blank_rows,
    _read_csv,
    _read_n_col_csv,
    _read_n_col_rows,
    _read_pairs_csv,
    _read_singles_csv,
    _rows_to_frame,
)


# preprocessing/_method_constants.py L90 — speed-gated subsets.  (The ramp-cost arcs are built from the DB only,
# params._projection.process_source_sink_ramp_cost: they need the ramp_cost value too.)
_RAMP_LIMIT_METHOD: frozenset[str] = frozenset(("ramp_limit", "both"))


# ===========================================================================
# process_arc_unions — leaf-like writers
# ===========================================================================


# ---- process_source_{delayed,undelayed} (mod L1092-1093) -------------------

def derive_process_source_delayed_partition(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Partition ``process__source`` by membership in ``process_delayed``.

    Returns (delayed, undelayed) frames, each with columns (process, source).
    """
    pairs = _read_csv(
        input_dir / "process__source.csv", ["process", "source"],
        provider=provider,
    )
    pairs = _drop_blank_rows(pairs, ["process", "source"])
    delayed_set = frozenset(
        _drop_blank_rows(
            _read_csv(
                solve_data_dir / "process_delayed.csv", ["process"],
                provider=provider,
            ),
            ["process"],
        ).get_column("process").to_list()
    )
    delayed = pairs.filter(pl.col("process").is_in(list(delayed_set)))
    undelayed = pairs.filter(~pl.col("process").is_in(list(delayed_set)))
    return delayed, undelayed


def emit_process_source_delayed_partition(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``process_source_delayed_partition`` to the Provider."""
    delayed, undelayed = derive_process_source_delayed_partition(
        input_dir, solve_data_dir, provider=provider,
    )
    _emit(provider, "solve_data/process_source_delayed.csv", delayed)
    _emit(provider, "solve_data/process_source_undelayed.csv", undelayed)


# ---- process__source__sink__profile__profile_method_connection
#      (mod L1060-1063) -------------------------------------------------------

def derive_process_source_sink_profile_method_connection(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """``process_source_sink × profile × profile_method`` filtered by
    ``(p, profile, method) in process__profile__profile_method``; a
    ``(p, profile)`` of ``connection__profile_sink`` (a built-in storage's
    charge or discharge profile) keeps only the arcs into its node.
    """
    triples = _read_n_col_rows(
        solve_data_dir / "process_source_sink.csv",
        ["process", "source", "sink"],
        provider=provider,
    )
    pp_pm = _read_n_col_rows(
        input_dir / "process__profile__profile_method.csv",
        ["process", "profile", "profile_method"],
        provider=provider,
    )
    sink_of = {(p, f): n for p, n, f in _read_n_col_rows(
        input_dir / "connection__profile_sink.csv", ["process", "node", "profile"], provider=provider)}
    fm_for_p: dict[str, list[tuple[str, str]]] = {}
    for p, f, m in pp_pm:
        fm_for_p.setdefault(p, []).append((f, m))

    rows: list[tuple[str, str, str, str, str]] = []
    for p, src, sink in triples:
        for f, m in fm_for_p.get(p, ()):
            if sink_of.get((p, f), sink) == sink:
                rows.append((p, src, sink, f, m))
    return pl.DataFrame(
        {
            "process":        [r[0] for r in rows],
            "source":         [r[1] for r in rows],
            "sink":           [r[2] for r in rows],
            "profile":        [r[3] for r in rows],
            "profile_method": [r[4] for r in rows],
        },
        schema={
            "process": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8,
            "profile": pl.Utf8, "profile_method": pl.Utf8,
        },
    )


def emit_process_source_sink_profile_method_connection(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``process_source_sink_profile_method_connection`` to the Provider."""
    _emit(
        provider,
        "solve_data/process__source__sink__profile__profile_method_connection.csv",
        derive_process_source_sink_profile_method_connection(
            input_dir, solve_data_dir, provider=provider,
        ),
    )


# ---- process_source_sink_coeff_zero (mod L1973) ---------------------------

def derive_process_source_sink_coeff_zero(
    solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """``process_source_sink`` filtered by zero ``conversion_flow_coeff`` on
    EITHER side (the uncapped edges)."""
    triples = _read_n_col_rows(
        solve_data_dir / "process_source_sink.csv",
        ["process", "source", "sink"],
        provider=provider,
    )
    src_zero = frozenset(_read_n_col_rows(
        solve_data_dir / "process_source_coeff_zero.csv",
        ["process", "source"],
        provider=provider,
    ))
    sink_zero = frozenset(_read_n_col_rows(
        solve_data_dir / "process_sink_coeff_zero.csv",
        ["process", "sink"],
        provider=provider,
    ))
    rows = [
        (p, src, sink) for p, src, sink in triples
        if (p, src) in src_zero or (p, sink) in sink_zero
    ]
    return pl.DataFrame(
        {
            "process": [r[0] for r in rows],
            "source":  [r[1] for r in rows],
            "sink":    [r[2] for r in rows],
        },
        schema={"process": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8},
    )


def emit_process_source_sink_coeff_zero(
    solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``process_source_sink_coeff_zero``."""
    _emit(provider, "solve_data/process_source_sink_coeff_zero.csv",
          derive_process_source_sink_coeff_zero(solve_data_dir,
                                                  provider=provider))


# ---- process_source_sink_{delayed,undelayed} (mod L1096-1097) --------------

def derive_process_source_sink_delayed_partition(
    solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Partition ``process_source_sink`` by membership in ``process_delayed``."""
    triples = _read_n_col_rows(
        solve_data_dir / "process_source_sink.csv",
        ["process", "source", "sink"],
        provider=provider,
    )
    delayed_set = frozenset(
        _drop_blank_rows(
            _read_csv(
                solve_data_dir / "process_delayed.csv", ["process"],
                provider=provider,
            ),
            ["process"],
        ).get_column("process").to_list()
    )
    delayed_rows = [r for r in triples if r[0] in delayed_set]
    undelayed_rows = [r for r in triples if r[0] not in delayed_set]

    def _to_df(rows: list[tuple[str, ...]]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "process": [r[0] for r in rows],
                "source":  [r[1] for r in rows],
                "sink":    [r[2] for r in rows],
            },
            schema={"process": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8},
        )

    return _to_df(delayed_rows), _to_df(undelayed_rows)


def emit_process_source_sink_delayed_partition(
    solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit the ``process_source_sink_delayed``/``_undelayed`` partition."""
    delayed, undelayed = derive_process_source_sink_delayed_partition(
        solve_data_dir, provider=provider,
    )
    _emit(provider, "solve_data/process_source_sink_delayed.csv", delayed)
    _emit(provider, "solve_data/process_source_sink_undelayed.csv", undelayed)


# ---------------------------------------------------------------------------
# process_source_sink_ramp_family (mod L1660-1688)
# ---------------------------------------------------------------------------

def _read_p_proc_side_lookup(path: Path,
                              *,
                              provider: "object | None" = None,
                              ) -> dict[tuple[str, str, str], float]:
    """Read p_process_source / p_process_sink: (process, side, param) → value.

    Provider-only after Step 2.5 Phase C — returns empty when the
    Provider misses the key (matches legacy missing-CSV behaviour).
    """
    out: dict[tuple[str, str, str], float] = {}
    if provider is None or not provider.has(_provider_key(path)):
        return out
    df = _read_csv(path, ["process", "side", "param", "value"], provider=provider)
    df = _drop_blank_rows(df, ["process", "side", "param"])
    for p, s, param, v in df.iter_rows():
        try:
            out[(p, s, param)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _compute_ramp_family(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> dict[str, list[tuple[str, str, str]]]:
    """Emit the 4 ramp-limit triple sets.

    Returns ``{filename → rows}``.  Rows preserve ``process_source_sink``
    order; legacy emits no dedup (input is already unique).
    """
    triples = _read_n_col_rows(
        solve_data_dir / "process_source_sink.csv",
        ["process", "source", "sink"],
        provider=provider,
    )
    pnrm_rows = _read_n_col_rows(
        input_dir / "process__node__ramp_method.csv",
        ["process", "node", "ramp_method"],
        provider=provider,
    )
    pnrm: dict[tuple[str, str], set[str]] = {}
    for p, n, m in pnrm_rows:
        pnrm.setdefault((p, n), set()).add(m)

    p_proc_source = _read_p_proc_side_lookup(
        input_dir / "p_process_source.csv", provider=provider,
    )
    p_proc_sink = _read_p_proc_side_lookup(
        input_dir / "p_process_sink.csv", provider=provider,
    )

    def _has_method(p: str, n: str, methods: frozenset[str]) -> bool:
        return bool(pnrm.get((p, n), set()) & methods)

    rsu = [
        (p, src, sink) for p, src, sink in triples
        if _has_method(p, src, _RAMP_LIMIT_METHOD)
        and p_proc_source.get((p, src, "ramp_speed_up"), 0.0) > 0
    ]
    siu = [
        (p, src, sink) for p, src, sink in triples
        if _has_method(p, sink, _RAMP_LIMIT_METHOD)
        and p_proc_sink.get((p, sink, "ramp_speed_up"), 0.0) > 0
    ]
    rsd = [
        (p, src, sink) for p, src, sink in triples
        if _has_method(p, src, _RAMP_LIMIT_METHOD)
        and p_proc_source.get((p, src, "ramp_speed_down"), 0.0) > 0
    ]
    sid = [
        (p, src, sink) for p, src, sink in triples
        if _has_method(p, sink, _RAMP_LIMIT_METHOD)
        and p_proc_sink.get((p, sink, "ramp_speed_down"), 0.0) > 0
    ]
    return {
        "process_source_sink_ramp_limit_source_up.csv": rsu,
        "process_source_sink_ramp_limit_sink_up.csv":   siu,
        "process_source_sink_ramp_limit_source_down.csv": rsd,
        "process_source_sink_ramp_limit_sink_down.csv":   sid,
    }


def _triples_frame(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "process": [r[0] for r in rows],
            "source":  [r[1] for r in rows],
            "sink":    [r[2] for r in rows],
        },
        schema={"process": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8},
    )


def emit_process_source_sink_ramp_family(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``process_source_sink_ramp_family`` to the Provider."""
    by_file = _compute_ramp_family(input_dir, solve_data_dir, provider=provider)
    for fname, rows in by_file.items():
        _emit(provider, f"solve_data/{fname}", _triples_frame(rows))


# ---- write_small_set_derivations (mod L999, L1061, L1132, L1174, L1222-3) --

def derive_process_source_sink_profile_method(
    solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """4-way union of the *profile_method* sub-CSVs (5-col frame)."""
    seen_pf: dict[tuple[str, ...], None] = {}
    for fname in (
        "process__profileProcess__toSink__profile__profile_method.csv",
        "process__source__toProfileProcess__profile__profile_method.csv",
        "process__source__sink__profile__profile_method_connection.csv",
        "process__source__sink__profile__profile_method_direct.csv",
    ):
        for r in _read_n_col_csv(
            solve_data_dir / fname, 5, provider=provider,
        ):
            seen_pf.setdefault(r, None)
    return _rows_to_frame(
        list(seen_pf.keys()),
        ("process", "source", "sink", "profile", "profile_method"),
    )


def emit_small_set_derivations(solve_data_dir: Path,
                                 *, provider) -> None:
    """Emit the small per-solve set derivations consumed downstream."""
    _emit(provider,
          "solve_data/process__source__sink__profile__profile_method.csv",
          derive_process_source_sink_profile_method(
              solve_data_dir, provider=provider,
          ))


# ---- write_p_process_delay_weight (mod L1096-1099) ------------------------

def derive_p_process_delay_weight(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """``p_process_delay_weight`` 3-col frame; see writer docstring."""
    delayed_duration = _read_pairs_csv(
        solve_data_dir / "process_delayed__duration.csv", provider=provider,
    )
    delay_single = frozenset(
        _read_pairs_csv(
            input_dir / "process_delay_single.csv", provider=provider,
        )
    )
    weighted: dict[tuple[str, str], float] = {}
    pdw_path = input_dir / "p_process_delay_weighted.csv"
    _df = provider.get(_provider_key(pdw_path))
    if _df is not None:
        for r in _df.iter_rows():
            if len(r) >= 3:
                c0, c1 = _cell_str(r[0]), _cell_str(r[1])
                if c0 and c1:
                    try:
                        weighted[(c0, c1)] = float(r[2])
                    except (ValueError, TypeError):
                        continue
    rows: list[tuple[str, str, str]] = []
    for p, td in delayed_duration:
        v = 1.0 if (p, td) in delay_single else weighted.get((p, td), 0.0)
        rows.append((p, td, repr(v)))
    return _rows_to_frame(rows, ("process", "delay_duration", "value"))


def emit_p_process_delay_weight(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``p_process_delay_weight`` to the Provider."""
    _emit(provider, "solve_data/p_process_delay_weight.csv",
          derive_p_process_delay_weight(
              input_dir, solve_data_dir, provider=provider,
          ))


# ---- write_peedt (mod L1084) ----------------------------------------------

def derive_peedt(solve_data_dir: Path,
                  *,
                  provider: "object | None" = None) -> pl.DataFrame:
    """``peedt = process_source_sink × steps_in_use`` (5-col frame).

    Hot-path for full-year fixtures — up to ~280k rows.
    """
    triples = _read_n_col_csv(
        solve_data_dir / "process_source_sink.csv", 3, provider=provider,
    )
    dt_pairs = _read_n_col_csv(
        solve_data_dir / "steps_in_use.csv", 2, provider=provider,
    )
    procs: list[str] = []
    srcs: list[str] = []
    snks: list[str] = []
    ds: list[str] = []
    ts: list[str] = []
    for p, src, snk in triples:
        for d, t in dt_pairs:
            procs.append(p)
            srcs.append(src)
            snks.append(snk)
            ds.append(d)
            ts.append(t)
    return pl.DataFrame(
        {
            "process": procs,
            "source":  srcs,
            "sink":    snks,
            "period":  ds,
            "time":    ts,
        },
        schema={
            "process": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8,
            "period": pl.Utf8, "time": pl.Utf8,
        },
    )


def emit_peedt(solve_data_dir: Path,
                *, provider) -> None:
    """Emit ``peedt`` — period×entity×entity×dt index frame."""
    _emit(provider, "solve_data/peedt.csv",
          derive_peedt(solve_data_dir, provider=provider))


# ===========================================================================
# Phase 1 follow-up 6 — flow-bound + state-slack + storage reference price
# + 12-CSV nodeGroupDispatch dispatch set family.
#
# All five writers in this section emit either a parameter table (long-form
# ``(keys..., value)`` with ``repr(float)`` precision parity) or a set of
# tuples; semantics mirror flextool.mod L1596-L1803 exactly.  Each native
# implementation reads the same input/solve_data CSVs as its legacy peer
# and writes byte-identical output (CSV row order + float formatting).
# ===========================================================================


# ---- write_p_flow_max (mod L1661-1677) ------------------------------------


def derive_p_flow_max(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """``p_flow_max`` 6-col frame; see :func:`write_p_flow_max`."""
    coeff_zero = frozenset(_read_n_col_csv(
        solve_data_dir / "process_source_sink_coeff_zero.csv", 3,
        provider=provider,
    ))
    has_indirect = frozenset(
        p for p, _m in _read_pairs_csv(
            solve_data_dir / "process__method_indirect.csv",
            provider=provider,
        )
    )
    process_source = frozenset(_read_pairs_csv(
        input_dir / "process__source.csv", provider=provider,
    ))
    process_sink = frozenset(_read_pairs_csv(
        input_dir / "process__sink.csv", provider=provider,
    ))
    has_min_load = frozenset(
        p for p, m in _read_pairs_csv(
            solve_data_dir / "process__ct_method.csv", provider=provider,
        )
        if m == "min_load_efficiency"
    )

    dcm: dict[tuple[str, str], float] = {}
    pdcm_path = solve_data_dir / "p_entity_dispatch_capacity_max.csv"
    _df = provider.get(_provider_key(pdcm_path))
    if _df is not None:
        for r in _df.iter_rows():
            if len(r) >= 3:
                c0, c1 = _cell_str(r[0]), _cell_str(r[1])
                if c0 and c1:
                    try:
                        dcm[(c0, c1)] = float(r[2])
                    except (ValueError, TypeError):
                        continue
    unitsize: dict[str, float] = {}
    pus_path = solve_data_dir / "p_entity_unitsize.csv"
    _df = provider.get(_provider_key(pus_path))
    if _df is not None:
        for r in _df.iter_rows():
            if len(r) >= 2:
                c0 = _cell_str(r[0])
                if c0:
                    try:
                        unitsize[c0] = float(r[1])
                    except (ValueError, TypeError):
                        continue

    slope: dict[tuple[str, str, str], float] = {}
    section: dict[tuple[str, str, str], float] = {}
    for fname, target in (
        ("pdtProcess_slope.csv", slope),
        ("pdtProcess_section.csv", section),
    ):
        path = solve_data_dir / fname
        _df = provider.get(_provider_key(path))
        if _df is not None:
            for r in _df.iter_rows():
                if len(r) >= 4:
                    c0, c1, c2 = (
                        _cell_str(r[0]), _cell_str(r[1]), _cell_str(r[2]),
                    )
                    if c0 and c1 and c2:
                        try:
                            target[(c0, c1, c2)] = float(r[3])
                        except (ValueError, TypeError):
                            continue

    def _pair_floats(fname: str) -> dict[tuple[str, str], float]:
        out: dict[tuple[str, str], float] = {}
        _df = provider.get(_provider_key(input_dir / fname))
        if _df is not None:
            for r in _df.iter_rows():
                if len(r) >= 3:
                    c0, c1 = _cell_str(r[0]), _cell_str(r[1])
                    if c0 and c1:
                        try:
                            out[(c0, c1)] = float(r[2])
                        except (ValueError, TypeError):
                            continue
        return out

    src_share = _pair_floats("p_process_source_input_share_max.csv")
    sink_max_coef = _pair_floats("p_process_sink_capacity_max_coeff.csv")
    src_conv = _pair_floats("p_process_source_conversion_flow_coeff.csv")
    sink_conv = _pair_floats("p_process_sink_conversion_flow_coeff.csv")

    # Delayed processes (mirror of ``_derived._arc_capacity._delay_fuel_factor_lf``):
    # a weighted delay lets one input step feed up to 1/max(weight) of the
    # steady-state fuel; a single-duration delay has weight 1.
    delay_max_w: dict[str, float] = {}
    for p_, _td in _read_pairs_csv(input_dir / "process_delay_single.csv",
                                   provider=provider):
        delay_max_w[p_] = max(delay_max_w.get(p_, 0.0), 1.0)
    for (p_, _td), w in _pair_floats("p_process_delay_weighted.csv").items():
        delay_max_w[p_] = max(delay_max_w.get(p_, 0.0), w)
    delay_factor = {p_: 1.0 / w for p_, w in delay_max_w.items() if w > 0.0}

    # W per indirect process (mirror of ``_indirect_fuel_width_lf``): fill
    # the outputs in descending conversion_flow_coeff order, each up to
    # min(capacity_max_coeff, remaining share of the unit capacity).
    sinks_by_p: dict[str, list[str]] = {}
    for p_, k in sorted(process_sink):
        if p_ in has_indirect:
            sinks_by_p.setdefault(p_, []).append(k)
    fuel_width: dict[str, float] = {}
    for p_, sinks in sinks_by_p.items():
        outs = sorted(
            ((sink_conv.get((p_, k), 1.0), k,
              max(sink_max_coef.get((p_, k), 1.0), 0.0)) for k in sinks),
            key=lambda x: (-x[0], x[1]))
        w_sum = 0.0
        filled = 0.0
        for conv, _k, cap in outs:
            if conv <= 0.0:
                continue
            fill = min(cap, max(1.0 - filled, 0.0))
            w_sum += conv * fill
            filled += cap
        fuel_width[p_] = w_sum

    # p_unconstrained_flow_cap = max over models of
    # p_max_flow_for_unconstrained_variables[m]; default 1e6 if absent.
    p_uflow = 1_000_000.0
    pmfu_path = input_dir / "p_max_flow_for_unconstrained_variables.csv"
    _df = provider.get(_provider_key(pmfu_path))
    if _df is not None:
        max_v: float | None = None
        for r in _df.iter_rows():
            if len(r) >= 2 and _cell_str(r[0]):
                try:
                    v = float(r[1])
                except (ValueError, TypeError):
                    continue
                if max_v is None or v > max_v:
                    max_v = v
        if max_v is not None:
            p_uflow = max_v

    peedt = _read_n_col_csv(
        solve_data_dir / "peedt.csv", 5, provider=provider,
    )
    rows: list[tuple[str, ...]] = []
    for p, src, sink, d, t in peedt:
        if (p, src, sink) in coeff_zero:
            value = p_uflow
        else:
            us = unitsize.get(p, 1.0)
            dcm_v = dcm.get((p, d), 0.0)
            if p in has_indirect and (p, src) in process_source:
                # Input-arc limit (mirror of
                # ``_derived._arc_capacity._indirect_input_cap_lf``):
                # input_share_max × (slope·W + section) × delay_factor
                # / src_div, times the capacity count.
                fuel = slope.get((p, d, t), 0.0) * fuel_width.get(p, 0.0)
                if p in has_min_load:
                    fuel += section.get((p, d, t), 0.0)
                # Delayed and undelayed inputs alike enter the
                # conversion as flow × conversion_flow_coeff.
                conv_s = src_conv.get((p, src), 1.0)
                src_div = 1.0 if conv_s <= 0.0 else conv_s
                base = (src_share.get((p, src), 1.0) * fuel
                        * delay_factor.get(p, 1.0) / src_div
                        * (dcm_v / us))
            else:
                base = dcm_v / us
            sink_coef = (sink_max_coef.get((p, sink), 1.0)
                         if (p, sink) in process_sink else 1.0)
            value = base * sink_coef
        rows.append((p, src, sink, d, t, repr(value)))
    return _rows_to_frame(
        rows, ("process", "source", "sink", "period", "time", "value"),
    )


def emit_p_flow_max(input_dir: Path, solve_data_dir: Path,
                     *, provider) -> None:
    """Emit ``p_flow_max`` to the Provider."""
    _emit(provider, "solve_data/p_flow_max.csv",
          derive_p_flow_max(input_dir, solve_data_dir, provider=provider))


# ---- write_p_storage_state_reference_price (mod L1693-1698) ---------------


def derive_p_storage_state_reference_price(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """``p_storage_state_reference_price`` 3-col frame; see writer docstring."""
    # (n, d2, t2) → value, keyed by (node, period, step) from
    # ``handoff/fix_storage_price`` (canonical schema
    # ``[node, period, step, p_fix_storage_price]``).  Phase 4.1f —
    # replaces the legacy ``solve_data/fix_storage_price.csv`` Provider
    # read; the translator seeds the handoff key at iteration start
    # (parent's data shadowing sequential when nested).
    from flextool.engine.preprocess import _provider_keys as K
    from flextool.engine.preprocess._provider_translators import (
        read_handoff_frame,
    )
    fix_price: dict[tuple[str, str, str], float] = {}
    fsp_df = read_handoff_frame(provider, K.HANDOFF_FIX_STORAGE_PRICE)
    if fsp_df is not None and fsp_df.height > 0:
        for n_, d_, t_, v_ in fsp_df.select(
            "node", "period", "step", "p_fix_storage_price",
        ).iter_rows():
            if n_ and d_ and t_ and v_ is not None and v_ != "":
                try:
                    fix_price[(n_, d_, t_)] = float(v_)
                except (ValueError, TypeError):
                    continue

    ptl = _read_pairs_csv(
        solve_data_dir / "last_timesteps.csv", provider=provider,
    )
    ptl_for_d: dict[str, list[str]] = {}
    for d, t in ptl:
        ptl_for_d.setdefault(d, []).append(t)
    pb_d2_for_d: dict[str, list[str]] = {}
    for d2, d in _read_pairs_csv(
        solve_data_dir / "period__branch.csv", provider=provider,
    ):
        pb_d2_for_d.setdefault(d, []).append(d2)
    dtt_for_dt: dict[tuple[str, str], list[str]] = {}
    for d, t, t2 in _read_n_col_csv(
        solve_data_dir / "timeline_matching_map.csv", 3, provider=provider,
    ):
        dtt_for_dt.setdefault((d, t), []).append(t2)

    use_ref = frozenset(
        n for n, m in _read_pairs_csv(
            input_dir / "node__storage_solve_horizon_method.csv",
            provider=provider,
        ) if m == "use_reference_price"
    )

    pd_ref_price: dict[tuple[str, str], float] = {}
    pdn_path = solve_data_dir / "pdNode.csv"
    _df = provider.get(_provider_key(pdn_path))
    if _df is not None:
        for r in _df.iter_rows():
            if len(r) >= 4:
                c0, c2 = _cell_str(r[0]), _cell_str(r[2])
                if (c0
                        and _cell_str(r[1]) == "storage_state_reference_price"
                        and c2):
                    try:
                        pd_ref_price[(c0, c2)] = float(r[3])
                    except (ValueError, TypeError):
                        continue

    nodes_state = _read_singles_csv(
        solve_data_dir / "nodeState.csv", provider=provider,
    )
    period_in_use = _read_singles_csv(
        solve_data_dir / "period_in_use_set.csv", provider=provider,
    )

    rows: list[tuple[str, str, str]] = []
    for n in nodes_state:
        for d in period_in_use:
            sum_v = 0.0
            has_match = False
            for d2 in pb_d2_for_d.get(d, []):
                for t in ptl_for_d.get(d, []):
                    for t2 in dtt_for_dt.get((d, t), []):
                        v = fix_price.get((n, d2, t2))
                        if v is not None:
                            has_match = True
                            sum_v += v
            if has_match:
                value = sum_v
            elif n in use_ref:
                value = pd_ref_price.get((n, d), 0.0)
            else:
                value = 0.0
            rows.append((n, d, repr(value)))
    return _rows_to_frame(rows, ("node", "period", "value"))


def emit_p_storage_state_reference_price(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``p_storage_state_reference_price`` to the Provider."""
    _emit(provider, "solve_data/p_storage_state_reference_price.csv",
          derive_p_storage_state_reference_price(
              input_dir, solve_data_dir, provider=provider,
          ))
