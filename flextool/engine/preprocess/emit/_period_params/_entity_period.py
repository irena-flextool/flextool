"""The entity-period parameters: the ``varCost`` pair and the ``pssdt_varCost`` filters (row-wise and vectorized),
the cap-reduction reader and the ``ed_*_period`` / ``ed_cumulative_*`` limits.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _cell_str,
    _emit,
    _provider_key,
    _read_pairs,
)
from flextool.engine.preprocess.emit._vectorize import (
    build_entity_dt_grid,
    collect_value_frame,
    lift_dict_to_lookup,
)
from flextool.engine.preprocess.emit._period_params._common import (
    _read_singles,
    _read_triples,
    _utf8_frame,
)


# ---------------------------------------------------------------------------
# Phase 1 follow-up 5 — entity_period_calc_params: varCost + cap_reduction +
# ed_period_params + pssdt_varCost filters.
# ---------------------------------------------------------------------------


def _read_pdt_at_param(path: Path, param_col: int, param_value: str,
                       key_cols: tuple[int, ...],
                       val_col: int,
                       *, provider: "object | None" = None,
                       ) -> dict[tuple, float]:
    """Read a long-format pdtX CSV, filter rows where col[param_col] ==
    param_value, return dict[tuple(_cell_str(row[c]) for c in key_cols)] =
    float(row[val_col]).
    """
    out: dict[tuple, float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if (len(row) > max(param_col, val_col, *key_cols)
                and _cell_str(row[param_col]) == param_value):
            try:
                out[tuple(_cell_str(row[c]) for c in key_cols)] = float(row[val_col])
            except (ValueError, TypeError):
                continue
    return out


# ---- write_pdtProcess__source__sink__dt_varCost_pair (mod L1493, L1502) ----

def _derive_varCost_pair(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build both ``pdtProcess__source__sink__dt_varCost`` frames in one
    pass — the basic and ``_alwaysProcess`` variants share the same
    OOC dictionaries / proc_src / proc_snk lookups.
    """
    pdt = _read_pdt_at_param(
        solve_data_dir / "pdtProcess.csv",
        param_col=1, param_value="other_operational_cost",
        key_cols=(0, 2, 3), val_col=4,
        provider=provider,
    )  # (process, period, time) → value
    pdt_src = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_source.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )  # (process, source, period, time) → value
    pdt_snk = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_sink.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )  # (process, sink, period, time) → value
    proc_src = frozenset(
        _read_pairs(input_dir / "process__source.csv", provider=provider)
    )
    proc_snk = frozenset(
        _read_pairs(input_dir / "process__sink.csv", provider=provider)
    )
    pss = _read_triples(
        solve_data_dir / "process_source_sink.csv", provider=provider,
    )
    pss_always = _read_triples(
        solve_data_dir / "process_source_sink_alwaysProcess.csv",
        provider=provider,
    )
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    def _build(rows_iter: list[tuple[str, str, str]],
               always: bool) -> pl.DataFrame:
        p_col: list[str] = []
        s_col: list[str] = []
        k_col: list[str] = []
        d_col: list[str] = []
        t_col: list[str] = []
        v_col: list[str] = []
        for (p, src, snk) in rows_iter:
            for (d, t) in dt:
                v = 0.0
                if (p, src) in proc_src:
                    v += pdt_src.get((p, src, d, t), 0.0)
                if (p, snk) in proc_snk:
                    v += pdt_snk.get((p, snk, d, t), 0.0)
                if always:
                    if (p, snk) in proc_snk or (p, snk) in proc_src:
                        v += pdt.get((p, d, t), 0.0)
                else:
                    v += pdt.get((p, d, t), 0.0)
                p_col.append(p)
                s_col.append(src)
                k_col.append(snk)
                d_col.append(d)
                t_col.append(t)
                v_col.append(repr(v))
        return _utf8_frame({
            "process": p_col, "source": s_col, "sink": k_col,
            "period": d_col, "time": t_col, "value": v_col,
        })

    return _build(pss, always=False), _build(pss_always, always=True)


def _derive_varCost_pair_vectorized(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None, engine: str = "eager",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Vectorized twin of :func:`_derive_varCost_pair` (design §5 / S7).

    Both the ``basic`` and ``_alwaysProcess`` variants are a
    membership-GATED SUM of three terms — NOT a coalesce cascade:

        v = 0.0
        if (p, src) ∈ proc_src: v += pdt_src[(p, src, d, t)]
        if (p, snk) ∈ proc_snk: v += pdt_snk[(p, snk, d, t)]
        basic:  v += pdt[(p, d, t)]                       # unconditional
        always: if (p, snk) ∈ proc_snk or (p, snk) ∈ proc_src:
                    v += pdt[(p, d, t)]

    Reproduced per cell as ``build_entity_dt_grid`` ⨯ membership/value
    left-joins ⨯ ``fill_null(0.0)`` ⨯ a fixed-order ``src + snk + pdt``
    add, then a SIGNED-ZERO normalization (critique D1): the legacy
    accumulator seeds ``v = 0.0`` so ``0.0 + (-0.0)`` already kills the
    sign on the first add → legacy never emits ``"-0.0"``; ``pl.lit(0.0)
    + sum`` does NOT reproduce this (polars leaves ``-0.0`` as ``-0.0``
    across rows), so the value is wrapped
    ``when(value_f == 0.0).then(0.0)`` to canonicalize ``±0.0 → +0.0``.

    The two variants have DIFFERENT domains (``pss`` vs ``pss_always``)
    and a DIFFERENT pdt gate, so they are assembled separately and
    returned as a pair (mirroring the legacy shared producer).
    """
    pdt = _read_pdt_at_param(
        solve_data_dir / "pdtProcess.csv",
        param_col=1, param_value="other_operational_cost",
        key_cols=(0, 2, 3), val_col=4,
        provider=provider,
    )  # (process, period, time) → value
    pdt_src = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_source.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )  # (process, source, period, time) → value
    pdt_snk = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_sink.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )  # (process, sink, period, time) → value
    proc_src = frozenset(
        _read_pairs(input_dir / "process__source.csv", provider=provider)
    )
    proc_snk = frozenset(
        _read_pairs(input_dir / "process__sink.csv", provider=provider)
    )
    pss = _read_triples(
        solve_data_dir / "process_source_sink.csv", provider=provider,
    )
    pss_always = _read_triples(
        solve_data_dir / "process_source_sink_alwaysProcess.csv",
        provider=provider,
    )
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    # Lift the three value dicts (last-wins-deduped) to lookup frames.
    src_df = lift_dict_to_lookup(
        pdt_src, ["process", "source", "period", "time"], "v_src")
    snk_df = lift_dict_to_lookup(
        pdt_snk, ["process", "sink", "period", "time"], "v_snk")
    pdt_df = lift_dict_to_lookup(
        pdt, ["process", "period", "time"], "v_pdt")

    # Membership frames built from the frozensets with EXPLICIT schemas
    # (critique D7): an empty frozenset must NOT yield an all-Null frame.
    ps_df = pl.DataFrame(
        {
            "process": [a for (a, _b) in proc_src],
            "source": [b for (_a, b) in proc_src],
            "__in_src": [True] * len(proc_src),
        },
        schema={"process": pl.Utf8, "source": pl.Utf8,
                "__in_src": pl.Boolean},
    )
    pk_df = pl.DataFrame(
        {
            "process": [a for (a, _b) in proc_snk],
            "sink": [b for (_a, b) in proc_snk],
            "__in_snk": [True] * len(proc_snk),
        },
        schema={"process": pl.Utf8, "sink": pl.Utf8,
                "__in_snk": pl.Boolean},
    )
    # proc_src arcs renamed source→sink: expresses ``(p, snk) ∈ proc_src``
    # for the always-variant pdt gate (critique D2 — both gate terms key
    # on ``snk``, including against proc_src).
    ps_snk_df = pl.DataFrame(
        {
            "process": [a for (a, _b) in proc_src],
            "sink": [b for (_a, b) in proc_src],
            "__snk_in_src": [True] * len(proc_src),
        },
        schema={"process": pl.Utf8, "sink": pl.Utf8,
                "__snk_in_src": pl.Boolean},
    )

    def _build_vec(domain: list[tuple[str, str, str]],
                   always: bool) -> pl.DataFrame:
        grid = build_entity_dt_grid(
            domain, dt, key_cols=["process", "source", "sink"])
        out = (
            grid
            .join(ps_df, on=["process", "source"], how="left")
            .join(src_df, on=["process", "source", "period", "time"],
                  how="left")
            .join(pk_df, on=["process", "sink"], how="left")
            .join(snk_df, on=["process", "sink", "period", "time"],
                  how="left")
            .join(pdt_df, on=["process", "period", "time"], how="left")
        )
        t_src = (
            pl.when(pl.col("__in_src").fill_null(False))
            .then(pl.col("v_src").fill_null(0.0))
            .otherwise(0.0)
        )
        t_snk = (
            pl.when(pl.col("__in_snk").fill_null(False))
            .then(pl.col("v_snk").fill_null(0.0))
            .otherwise(0.0)
        )
        if always:
            out = out.join(ps_snk_df, on=["process", "sink"], how="left")
            t_pdt = (
                pl.when(
                    pl.col("__in_snk").fill_null(False)
                    | pl.col("__snk_in_src").fill_null(False)
                )
                .then(pl.col("v_pdt").fill_null(0.0))
                .otherwise(0.0)
            )
        else:
            t_pdt = pl.col("v_pdt").fill_null(0.0)
        # Fixed add order src + snk + pdt, then normalize signed zero so
        # ``±0.0`` renders ``"0.0"`` (legacy never emits ``"-0.0"``).
        value_raw = t_src + t_snk + t_pdt
        out = out.with_columns(
            pl.when(value_raw == 0.0)
            .then(pl.lit(0.0))
            .otherwise(value_raw)
            .alias("value_f")
        )
        return collect_value_frame(
            out,
            key_cols=["process", "source", "sink", "period", "time"],
            value_f_col="value_f", engine=engine,
        )

    return _build_vec(pss, always=False), _build_vec(pss_always, always=True)


def emit_pdtProcess__source__sink__dt_varCost_pair(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``pdtProcess__source__sink__dt_varCost_pair`` to the Provider.

    Without the one-variable connections (``method_2way_1var_off``): their cost is ignored (W-0590,
    ``_direct.drop_one_variable_connection_cost``), so a CSV reload does not charge it again.
    """
    from flextool.engine.preprocess.emit._calc_params import _METHOD_2WAY_1VAR, _read_csv
    basic, _always = _derive_varCost_pair_vectorized(
        input_dir, solve_data_dir, provider=provider,
    )
    pm = _read_csv(input_dir / "process_method.csv", ["process", "method"], provider=provider)
    one_var = pm.filter(pl.col("method").cast(pl.Utf8).is_in(sorted(_METHOD_2WAY_1VAR))).get_column("process")
    if one_var.len() > 0:
        basic = basic.filter(~pl.col("process").cast(pl.Utf8).is_in(one_var.cast(pl.Utf8).to_list()))
    _emit(provider, "solve_data/pdtProcess__source__sink__dt_varCost.csv",
          basic)


# ---- write_pssdt_varCost_filters (mod L1498-1501) -------------------------

def _filter_rows_to_frame(
    rows: list[tuple[str, str, str, str, str]],
) -> pl.DataFrame:
    """5-column key-only Utf8 frame for the pssdt_varCost filter outputs."""
    return _utf8_frame({
        "process": [r[0] for r in rows],
        "source":  [r[1] for r in rows],
        "sink":    [r[2] for r in rows],
        "period":  [r[3] for r in rows],
        "time":    [r[4] for r in rows],
    })


def _derive_pssdt_varCost_filters(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build all four ``pssdt_varCost_*`` filter frames in one pass."""
    pdt = _read_pdt_at_param(
        solve_data_dir / "pdtProcess.csv",
        param_col=1, param_value="other_operational_cost",
        key_cols=(0, 2, 3), val_col=4,
        provider=provider,
    )
    pdt_src = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_source.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )
    pdt_snk = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_sink.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )
    varcost: dict[tuple[str, str, str, str, str], float] = {}
    vp = solve_data_dir / "pdtProcess__source__sink__dt_varCost.csv"
    vp_df = provider.get(_provider_key(vp))
    if vp_df is not None:
        for row in vp_df.iter_rows():
            if len(row) < 6:
                continue
            c = [_cell_str(row[i]) for i in range(5)]
            if all(c):
                try:
                    varcost[(c[0], c[1], c[2], c[3], c[4])] = float(row[5])
                except (ValueError, TypeError):
                    continue

    proc_src = frozenset(
        _read_pairs(input_dir / "process__source.csv", provider=provider)
    )
    proc_snk = frozenset(
        _read_pairs(input_dir / "process__sink.csv", provider=provider)
    )
    pss_noEff = _read_triples(
        solve_data_dir / "process_source_sink_noEff.csv", provider=provider,
    )
    pss_eff = _read_triples(
        solve_data_dir / "process_source_sink_eff.csv", provider=provider,
    )
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    no_eff: list[tuple[str, str, str, str, str]] = []
    for (p, src, snk) in pss_noEff:
        for (d, t) in dt:
            if varcost.get((p, src, snk, d, t), 0.0):
                no_eff.append((p, src, snk, d, t))

    eff_src: list[tuple[str, str, str, str, str]] = []
    for (p, src, snk) in pss_eff:
        for (d, t) in dt:
            if (p, src) in proc_src and pdt_src.get((p, src, d, t), 0.0):
                eff_src.append((p, src, snk, d, t))

    eff_snk: list[tuple[str, str, str, str, str]] = []
    for (p, src, snk) in pss_eff:
        for (d, t) in dt:
            if (p, snk) in proc_snk and pdt_snk.get((p, snk, d, t), 0.0):
                eff_snk.append((p, src, snk, d, t))

    eff_conn: list[tuple[str, str, str, str, str]] = []
    for (p, src, snk) in pss_eff:
        for (d, t) in dt:
            if pdt.get((p, d, t), 0.0):
                eff_conn.append((p, src, snk, d, t))

    return (
        _filter_rows_to_frame(no_eff),
        _filter_rows_to_frame(eff_src),
        _filter_rows_to_frame(eff_snk),
        _filter_rows_to_frame(eff_conn),
    )


def _derive_pssdt_varCost_filters_vectorized(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None, engine: str = "eager",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Vectorized twin of :func:`_derive_pssdt_varCost_filters`.

    Each of the four outputs is a KEY-only coordinate predicate (no value
    column): for a ``(p, src, snk) × (d, t)`` grid keep the cell iff a
    membership-gated ``value ≠ 0`` predicate holds.  The ``≠ 0`` test
    runs on the PARSED-FLOAT lifted value (NOT the rendered Utf8) so it
    matches the legacy truthiness exactly (``-0.0`` excluded, ``NaN``
    kept).  Output: ``process, source, sink, period, time`` — all Utf8,
    entity-major order (``__eo, __to``), the order keys dropped.
    """
    pdt = _read_pdt_at_param(
        solve_data_dir / "pdtProcess.csv",
        param_col=1, param_value="other_operational_cost",
        key_cols=(0, 2, 3), val_col=4,
        provider=provider,
    )
    pdt_src = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_source.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )
    pdt_snk = _read_pdt_at_param(
        solve_data_dir / "pdtProcess_sink.csv",
        param_col=2, param_value="other_operational_cost",
        key_cols=(0, 1, 3, 4), val_col=5,
        provider=provider,
    )
    varcost: dict[tuple[str, str, str, str, str], float] = {}
    vp = solve_data_dir / "pdtProcess__source__sink__dt_varCost.csv"
    vp_df = provider.get(_provider_key(vp))
    if vp_df is not None:
        for row in vp_df.iter_rows():
            if len(row) < 6:
                continue
            c = [_cell_str(row[i]) for i in range(5)]
            if all(c):
                try:
                    varcost[(c[0], c[1], c[2], c[3], c[4])] = float(row[5])
                except (ValueError, TypeError):
                    continue

    proc_src = frozenset(
        _read_pairs(input_dir / "process__source.csv", provider=provider)
    )
    proc_snk = frozenset(
        _read_pairs(input_dir / "process__sink.csv", provider=provider)
    )
    pss_noEff = _read_triples(
        solve_data_dir / "process_source_sink_noEff.csv", provider=provider,
    )
    pss_eff = _read_triples(
        solve_data_dir / "process_source_sink_eff.csv", provider=provider,
    )
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    key5 = ["process", "source", "sink", "period", "time"]

    # Lift predicate value sources.
    vc_df = lift_dict_to_lookup(
        varcost, ["process", "source", "sink", "period", "time"], "v_vc")
    src_df = lift_dict_to_lookup(
        pdt_src, ["process", "source", "period", "time"], "v_src")
    snk_df = lift_dict_to_lookup(
        pdt_snk, ["process", "sink", "period", "time"], "v_snk")
    pdt_df = lift_dict_to_lookup(
        pdt, ["process", "period", "time"], "v_pdt")

    # Membership frames (explicit schemas — critique D7).
    ps_df = pl.DataFrame(
        {
            "process": [a for (a, _b) in proc_src],
            "source": [b for (_a, b) in proc_src],
            "__in_src": [True] * len(proc_src),
        },
        schema={"process": pl.Utf8, "source": pl.Utf8,
                "__in_src": pl.Boolean},
    )
    pk_df = pl.DataFrame(
        {
            "process": [a for (a, _b) in proc_snk],
            "sink": [b for (_a, b) in proc_snk],
            "__in_snk": [True] * len(proc_snk),
        },
        schema={"process": pl.Utf8, "sink": pl.Utf8,
                "__in_snk": pl.Boolean},
    )

    def _finish(df: pl.DataFrame, predicate: pl.Expr) -> pl.DataFrame:
        out = (
            df.filter(predicate)
            .sort(["__eo", "__to"])
            .select(key5)
        )
        return out.with_columns(
            [pl.col(c).cast(pl.Utf8) for c in key5]
        )

    # 1. noEff: varcost[(p, src, snk, d, t)] ≠ 0.
    g_no = build_entity_dt_grid(
        pss_noEff, dt, key_cols=["process", "source", "sink"])
    g_no = g_no.join(vc_df, on=key5, how="left")
    no_eff = _finish(g_no, pl.col("v_vc").fill_null(0.0) != 0.0)

    # 2. eff_unit_source: (p, src) ∈ proc_src AND pdt_src ≠ 0.
    g_src = build_entity_dt_grid(
        pss_eff, dt, key_cols=["process", "source", "sink"])
    g_src = (
        g_src
        .join(ps_df, on=["process", "source"], how="left")
        .join(src_df, on=["process", "source", "period", "time"], how="left")
    )
    eff_src = _finish(
        g_src,
        pl.col("__in_src").fill_null(False)
        & (pl.col("v_src").fill_null(0.0) != 0.0),
    )

    # 3. eff_unit_sink: (p, snk) ∈ proc_snk AND pdt_snk ≠ 0.
    g_snk = build_entity_dt_grid(
        pss_eff, dt, key_cols=["process", "source", "sink"])
    g_snk = (
        g_snk
        .join(pk_df, on=["process", "sink"], how="left")
        .join(snk_df, on=["process", "sink", "period", "time"], how="left")
    )
    eff_snk = _finish(
        g_snk,
        pl.col("__in_snk").fill_null(False)
        & (pl.col("v_snk").fill_null(0.0) != 0.0),
    )

    # 4. eff_connection: pdt[(p, d, t)] ≠ 0 (NO membership gate).
    g_conn = build_entity_dt_grid(
        pss_eff, dt, key_cols=["process", "source", "sink"])
    g_conn = g_conn.join(pdt_df, on=["process", "period", "time"], how="left")
    eff_conn = _finish(g_conn, pl.col("v_pdt").fill_null(0.0) != 0.0)

    return (no_eff, eff_src, eff_snk, eff_conn)


def emit_pssdt_varCost_filters(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``pssdt_varCost_filters`` to the Provider."""
    no_eff, eff_src, eff_snk, eff_conn = (
        _derive_pssdt_varCost_filters_vectorized(
            input_dir, solve_data_dir, provider=provider,
        )
    )
    _emit(provider, "solve_data/pssdt_varCost_noEff.csv", no_eff)
    _emit(provider, "solve_data/pssdt_varCost_eff_unit_source.csv", eff_src)
    _emit(provider, "solve_data/pssdt_varCost_eff_unit_sink.csv", eff_snk)
    _emit(provider, "solve_data/pssdt_varCost_eff_connection.csv", eff_conn)


# ---- write_cap_reduction_params (mod L1637-1663) --------------------------

def _read_p_side_3(path: Path,
                   *, provider: "object | None" = None,
                   ) -> dict[tuple[str, str, str], float]:
    """Per-side 4-col CSV ``(k1, k2, k3, value)`` → ``(k1, k2, k3) → v``."""
    out: dict[tuple[str, str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 4:
            continue
        c = [_cell_str(row[i]) for i in range(3)]
        if all(c):
            try:
                out[(c[0], c[1], c[2])] = float(row[3])
            except (ValueError, TypeError):
                continue
    return out


# ---- write_ed_period_params (mod L1252-1255 family, ed_*_period) ----------

def _read_ed_pairs(path: Path,
                   *, provider: "object | None" = None,
                   ) -> list[tuple[str, str]]:
    df = provider.get(_provider_key(path))
    if df is None:
        return []
    out: list[tuple[str, str]] = []
    for row in df.iter_rows():
        if len(row) < 2:
            continue
        c0, c1 = _cell_str(row[0]), _cell_str(row[1])
        if c0 and c1:
            out.append((c0, c1))
    return out


def _ed_period_compute(
    src_pairs: list[tuple[str, str]],
    mod_param: str,
    pp,  # PdLookup
    pn,  # PdLookup
    process_set: frozenset[str],
    node_set: frozenset[str],
) -> pl.DataFrame:
    """One ed_period_param frame — 3-col Utf8 ``(entity, period, value)``."""
    e_col: list[str] = []
    d_col: list[str] = []
    v_col: list[str] = []
    for e, d in src_pairs:
        if e in process_set:
            v = pp.get(e, mod_param, d)
        elif e in node_set:
            v = pn.get(e, mod_param, d)
        else:
            v = 0.0
        e_col.append(e)
        d_col.append(d)
        v_col.append(repr(v))
    return _utf8_frame({"entity": e_col, "period": d_col, "value": v_col})


_ED_PERIOD_PARAM_SPECS: tuple[tuple[str, str, str], ...] = (
    # (basename, src-pair-tag ['invest'|'divest'], mod_param)
    ("ed_invest_max_period.csv",       "invest", "invest_max_period"),
    ("ed_invest_min_period.csv",       "invest", "invest_min_period"),
    ("ed_divest_max_period.csv",       "divest", "retire_max_period"),
    ("ed_divest_min_period.csv",       "divest", "retire_min_period"),
    ("ed_cumulative_max_capacity.csv", "invest", "cumulative_max_capacity"),
    ("ed_cumulative_min_capacity.csv", "invest", "cumulative_min_capacity"),
)


def _ed_period_inputs(input_dir: Path, solve_data_dir: Path,
                      *, provider: "object | None" = None):
    from flextool.engine.preprocess.emit._pdt_lookup import PdLookup
    pp = PdLookup(
        pd_csv=input_dir / "pd_process.csv",
        p_csv=input_dir / "p_process.csv",
        period_branch_csv=solve_data_dir / "period__branch.csv",
        provider=provider,
    )
    pn = PdLookup(
        pd_csv=input_dir / "pd_node.csv",
        p_csv=input_dir / "p_node.csv",
        period_branch_csv=solve_data_dir / "period__branch.csv",
        provider=provider,
    )
    process_set = frozenset(
        _read_singles(input_dir / "process.csv", provider=provider)
    )
    node_set = frozenset(
        _read_singles(input_dir / "node.csv", provider=provider)
    )
    ed_invest_pairs = _read_ed_pairs(
        solve_data_dir / "ed_invest.csv", provider=provider,
    )
    ed_divest_pairs = _read_ed_pairs(
        solve_data_dir / "ed_divest.csv", provider=provider,
    )
    return pp, pn, process_set, node_set, ed_invest_pairs, ed_divest_pairs


def emit_ed_period_params(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``ed_period_params`` to the Provider."""
    pp, pn, ps, ns, inv, div = _ed_period_inputs(
        input_dir, solve_data_dir, provider=provider,
    )
    pair_for = {"invest": inv, "divest": div}
    for fname, tag, mod_param in _ED_PERIOD_PARAM_SPECS:
        frame = _ed_period_compute(pair_for[tag], mod_param, pp, pn, ps, ns)
        _emit(provider, f"solve_data/{fname}", frame)
