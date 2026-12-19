"""``pdtProfile`` (row-wise and vectorized) and the conversion trio (``pdtProcess_section`` / ``_slope``)."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _cell_str,
    _emit,
    _provider_key,
    _read_pairs,
    _read_pairs_to_dict,
    _read_triples,
)
from flextool.engine.preprocess.emit._pdt_lookup import (
    stochastic_members,
    _check_pre_reveal_reads_have_forecast,
    _check_forecast_covers_horizon,
    fold_over_tiers,
    read_fan_for_d,
    ts_tiers,
)
from flextool.engine.preprocess.emit._vectorize import (
    build_entity_dt_grid,
    build_fold_frame,
    coalesce_value,
    collect_value_frame,
    lift_dict_to_lookup,
)
from flextool.engine.preprocess.emit._period_params._common import (
    _read_singles,
    _utf8_frame,
)


def _check_profile_roll_coverage(pbt_profile: dict[tuple[str, str, str, str], float],
                                 profiles: list[str],
                                 stoch_profile: set[str],
                                 tb_for_d: dict[str, list[str]],
                                 ts_for_d: dict[str, list[str]],
                                 pe_for_d: dict[str, list[str]],
                                 fan_for_d: dict[str, list[str]],
                                 solve_data_dir: Path,
                                 *, provider: "object | None" = None) -> None:
    """Before the reveal, a period reads the forecast of a profile made when the solve or roll starts, which must
    cover it (:func:`_check_pre_reveal_reads_have_forecast`); the forecast made at the fan start must cover every
    step from the fan on (:func:`_check_forecast_covers_horizon`).  Shared by
    :func:`derive_pdtProfile` and :func:`derive_pdtProfile_vectorized`."""
    if not pbt_profile:
        return
    read = set(profiles)
    keyed = {(p, "profile", tb, ts, t): v for (p, tb, ts, t), v in pbt_profile.items() if p in read}
    _check_pre_reveal_reads_have_forecast(keyed, 1, stoch_profile, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                          solve_data_dir, provider=provider, kind="profile")
    _check_forecast_covers_horizon(keyed, 1, stoch_profile, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                          solve_data_dir, provider=provider, kind="profile")


# ---------------------------------------------------------------------------
# write_pdtProfile — flextool.mod L1192 (5-branch fallback + stochastic UNION).
# ---------------------------------------------------------------------------


def derive_pdtProfile(input_dir: Path, solve_data_dir: Path,
                      *, provider: "object | None" = None) -> pl.DataFrame:
    """Materialise the ``pdtProfile`` frame.

    Branches:
      1. Stochastic fold-in (any of process / node / process_node refs
         the profile under a stochastic group).
      2. Parent-period fold-in.
      3. ``pt_profile[p, t]``.
      4. ``p_profile[p]``.
      5. 0.

    Domain: every profile in ``input/profile.csv`` × ``dt``.
    """
    profiles = _read_singles(input_dir / "profile.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    # pbt / pt / p loaders.
    pbt_profile: dict[tuple[str, str, str, str], float] = {}
    pbt_path = solve_data_dir / "pbt_profile.csv"
    pbt_df = provider.get(_provider_key(pbt_path))
    if pbt_df is not None:
        for row in pbt_df.iter_rows():
            if len(row) < 5:
                continue
            c0, c1, c2, c3 = (_cell_str(row[0]), _cell_str(row[1]),
                              _cell_str(row[2]), _cell_str(row[3]))
            if c0 and c1 and c2 and c3:
                try:
                    pbt_profile[(c0, c1, c2, c3)] = float(row[4])
                except (ValueError, TypeError):
                    continue
    pt_profile: dict[tuple[str, str], float] = {}
    pt_path = solve_data_dir / "pt_profile.csv"
    pt_df = provider.get(_provider_key(pt_path))
    if pt_df is not None:
        for row in pt_df.iter_rows():
            if len(row) < 3:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 and c1:
                try:
                    pt_profile[(c0, c1)] = float(row[2])
                except (ValueError, TypeError):
                    continue
    p_profile: dict[str, float] = {}
    p_path = input_dir / "p_profile.csv"
    p_df = provider.get(_provider_key(p_path))
    if p_df is not None:
        for row in p_df.iter_rows():
            if len(row) < 2:
                continue
            c0 = _cell_str(row[0])
            if c0:
                try:
                    p_profile[c0] = float(row[1])
                except (ValueError, TypeError):
                    continue

    # Branch indices.
    ts_for_d = _read_pairs_to_dict(
        solve_data_dir / "first_timesteps.csv", key_col=0,
        provider=provider,
    )
    tb_for_d = _read_pairs_to_dict(
        solve_data_dir / "solve_branch__time_branch.csv", key_col=0,
        provider=provider,
    )
    pe_for_d = _read_pairs_to_dict(
        solve_data_dir / "period__branch.csv", key_col=1,
        provider=provider,
    )
    fan_for_d = read_fan_for_d(solve_data_dir, provider=provider)

    # Stochastic profile UNION: any profile referenced via a stochastic
    # process / node / process_node binding.
    stoch_processes = stochastic_members(
        input_dir / "group__process.csv",
        input_dir / "groupIncludeStochastics.csv",
        provider=provider,
    )
    stoch_nodes = stochastic_members(
        input_dir / "group__node.csv",
        input_dir / "groupIncludeStochastics.csv",
        provider=provider,
    )
    stoch_profile: set[str] = set()
    pp_path = input_dir / "process__profile__profile_method.csv"
    pp_df = provider.get(_provider_key(pp_path))
    if pp_df is not None:
        for row in pp_df.iter_rows():
            if len(row) < 2:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 in stoch_processes and c1:
                stoch_profile.add(c1)
    np_path = input_dir / "node__profile__profile_method.csv"
    np_df = provider.get(_provider_key(np_path))
    if np_df is not None:
        for row in np_df.iter_rows():
            if len(row) < 2:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 in stoch_nodes and c1:
                stoch_profile.add(c1)
    pnp_path = input_dir / "process__node__profile__profile_method.csv"
    pnp_df = provider.get(_provider_key(pnp_path))
    if pnp_df is not None:
        for row in pnp_df.iter_rows():
            if len(row) < 3:
                continue
            c0, c2 = _cell_str(row[0]), _cell_str(row[2])
            if c0 in stoch_processes and c2:
                stoch_profile.add(c2)

    _check_profile_roll_coverage(pbt_profile, profiles, stoch_profile, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                 solve_data_dir, provider=provider)

    # ts tiers per period: d's own first step and the fan start, in ts_tiers order (per value cell).
    tiers_by_d = {d: ts_tiers(d, ts_for_d, fan_for_d) for d in dict.fromkeys(d for d, _t in dt)}
    profiles_col: list[str] = []
    periods_col: list[str] = []
    times_col: list[str] = []
    values_col: list[str] = []
    for p in profiles:
        is_stoch = p in stoch_profile
        for (d, t) in dt:
            cell: str | None = None
            tiers = tiers_by_d[d]
            # Branch 1: stochastic fold-in.
            if is_stoch:
                v = fold_over_tiers(pbt_profile, (p,), [tb_for_d.get(d, ())], tiers, t)
                if v is not None:
                    cell = repr(v)
            # Branch 2: parent-period fold-in.
            if cell is None:
                pe_list = pe_for_d.get(d, ())
                if pe_list:
                    v = fold_over_tiers(pbt_profile, (p,), [tb_for_d.get(pe, ()) for pe in pe_list], tiers, t)
                    if v is not None:
                        cell = repr(v)
            # Branch 3: time axis.
            if cell is None:
                v = pt_profile.get((p, t))
                if v is not None:
                    cell = repr(v)
            # Branch 4: scalar.
            if cell is None:
                v = p_profile.get(p)
                if v is not None:
                    cell = repr(v)
            # Branch 5: 0.
            if cell is None:
                cell = "0.0"
            profiles_col.append(p)
            periods_col.append(d)
            times_col.append(t)
            values_col.append(cell)
    return _utf8_frame({
        "profile": profiles_col,
        "period": periods_col,
        "time": times_col,
        "value": values_col,
    })


def derive_pdtProfile_vectorized(input_dir: Path, solve_data_dir: Path,
                                 *,
                                 provider: "object | None" = None,
                                 engine: str = "eager") -> pl.DataFrame:
    """Vectorized ``pdtProfile`` derive — parity with the legacy.

    Replaces the per-cell 5-branch scalar cascade in
    :func:`derive_pdtProfile` with vectorized polars (left-joins +
    ``coalesce`` in cascade-priority order + the group-by-sum folds),
    still per roll over the roll's own window.  Output is byte-identical
    to :func:`derive_pdtProfile`: columns ``profile, period, time,
    value`` all ``Utf8``, entity-major row order, ``repr(v)`` value
    cells.

    Entity key = ``profile`` (single Utf8 col), NO param axis.  Branches
    (priority): (1) stochastic fold, (2) parent-period fold, (3)
    ``pt_profile[(profile, time)]``, (4) ``p_profile[profile]``, (5)
    literal ``0.0``.  The ``pbt_profile`` key is a 4-tuple
    ``(profile, tb, ts, t)`` (NO param), so the fold key cols are the
    single ``["profile"]`` column.

    The reader blocks (``pbt`` / ``pt`` / ``p`` loaders, the three fold-
    index dicts, and the stochastic-profile UNION over process / node /
    process_node bindings) are copied verbatim from
    :func:`derive_pdtProfile` so the deduped dicts / stoch set match
    byte-for-byte.
    """
    profiles = _read_singles(input_dir / "profile.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    # pbt / pt / p loaders.
    pbt_profile: dict[tuple[str, str, str, str], float] = {}
    pbt_path = solve_data_dir / "pbt_profile.csv"
    pbt_df = provider.get(_provider_key(pbt_path))
    if pbt_df is not None:
        for row in pbt_df.iter_rows():
            if len(row) < 5:
                continue
            c0, c1, c2, c3 = (_cell_str(row[0]), _cell_str(row[1]),
                              _cell_str(row[2]), _cell_str(row[3]))
            if c0 and c1 and c2 and c3:
                try:
                    pbt_profile[(c0, c1, c2, c3)] = float(row[4])
                except (ValueError, TypeError):
                    continue
    pt_profile: dict[tuple[str, str], float] = {}
    pt_path = solve_data_dir / "pt_profile.csv"
    pt_df = provider.get(_provider_key(pt_path))
    if pt_df is not None:
        for row in pt_df.iter_rows():
            if len(row) < 3:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 and c1:
                try:
                    pt_profile[(c0, c1)] = float(row[2])
                except (ValueError, TypeError):
                    continue
    p_profile: dict[str, float] = {}
    p_path = input_dir / "p_profile.csv"
    p_df = provider.get(_provider_key(p_path))
    if p_df is not None:
        for row in p_df.iter_rows():
            if len(row) < 2:
                continue
            c0 = _cell_str(row[0])
            if c0:
                try:
                    p_profile[c0] = float(row[1])
                except (ValueError, TypeError):
                    continue

    # Branch indices.
    ts_for_d = _read_pairs_to_dict(
        solve_data_dir / "first_timesteps.csv", key_col=0,
        provider=provider,
    )
    tb_for_d = _read_pairs_to_dict(
        solve_data_dir / "solve_branch__time_branch.csv", key_col=0,
        provider=provider,
    )
    pe_for_d = _read_pairs_to_dict(
        solve_data_dir / "period__branch.csv", key_col=1,
        provider=provider,
    )
    fan_for_d = read_fan_for_d(solve_data_dir, provider=provider)

    # Stochastic profile UNION: any profile referenced via a stochastic
    # process / node / process_node binding.
    stoch_processes = stochastic_members(
        input_dir / "group__process.csv",
        input_dir / "groupIncludeStochastics.csv",
        provider=provider,
    )
    stoch_nodes = stochastic_members(
        input_dir / "group__node.csv",
        input_dir / "groupIncludeStochastics.csv",
        provider=provider,
    )
    stoch_profile: set[str] = set()
    pp_path = input_dir / "process__profile__profile_method.csv"
    pp_df = provider.get(_provider_key(pp_path))
    if pp_df is not None:
        for row in pp_df.iter_rows():
            if len(row) < 2:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 in stoch_processes and c1:
                stoch_profile.add(c1)
    np_path = input_dir / "node__profile__profile_method.csv"
    np_df = provider.get(_provider_key(np_path))
    if np_df is not None:
        for row in np_df.iter_rows():
            if len(row) < 2:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 in stoch_nodes and c1:
                stoch_profile.add(c1)
    pnp_path = input_dir / "process__node__profile__profile_method.csv"
    pnp_df = provider.get(_provider_key(pnp_path))
    if pnp_df is not None:
        for row in pnp_df.iter_rows():
            if len(row) < 3:
                continue
            c0, c2 = _cell_str(row[0]), _cell_str(row[2])
            if c0 in stoch_processes and c2:
                stoch_profile.add(c2)

    _check_profile_roll_coverage(pbt_profile, profiles, stoch_profile, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                 solve_data_dir, provider=provider)

    # --- vectorized assembly ----------------------------------------------
    key_cols = ["profile"]
    out_cols = [*key_cols, "period", "time"]
    periods = [d for (d, _t) in dt]

    grid = build_entity_dt_grid(
        [(p,) for p in profiles], dt, key_cols=key_cols)

    pt_df_lk = lift_dict_to_lookup(pt_profile, ["profile", "time"], "v_pt")
    p_df_lk = lift_dict_to_lookup(p_profile, ["profile"], "v_p")

    fold = build_fold_frame(
        pbt=pbt_profile,
        pbt_key_cols=["profile"],
        out_key_cols=out_cols,
        ts_for_d=ts_for_d,
        tb_for_d=tb_for_d,
        pe_for_d=pe_for_d,
        stoch_entities=stoch_profile,
        stoch_filter_cols=["profile"],
        periods=periods,
        fan_for_d=fan_for_d,
    )

    out = (
        grid
        .join(pt_df_lk, on=["profile", "time"], how="left")
        .join(p_df_lk, on=["profile"], how="left")
    )
    if fold is not None:
        out = out.join(fold, on=out_cols, how="left")
    else:
        out = out.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("v_fold"))

    out = out.with_columns(
        coalesce_value([
            pl.col("v_fold"),   # branches 1-2 (stoch + parent fold)
            pl.col("v_pt"),     # branch 3 (pt_profile)
            pl.col("v_p"),      # branch 4 (p_profile)
            pl.lit(0.0),        # branch 5 (literal 0.0)
        ])
    )
    return collect_value_frame(out, key_cols=out_cols, engine=engine)


def emit_pdtProfile(input_dir: Path, solve_data_dir: Path,
                     *, provider) -> None:
    """Emit ``pdtProfile`` to the Provider: the seed of ``p_profile_value`` for a load without a database reader.

    It has no period or period x time tier (such profiles are 0 here; a period x time map is in no input CSV).
    With a database the profile cascade (``params._profiles.apply_profile_cascade``) gives the LP's values and
    writes them back into this frame, so a ``--csv-dump`` shows what the LP used."""
    _emit(provider, "solve_data/pdtProfile.csv",
          derive_pdtProfile_vectorized(
              input_dir, solve_data_dir, provider=provider))


# ---------------------------------------------------------------------------
# write_pdtConversion_rate_section_slope — flextool.mod L1390-1400 (3 outputs).
# ---------------------------------------------------------------------------


def _derive_conversion_trio(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Build the three ``pdtConversion_rate`` / ``pdtProcess_section`` /
    ``pdtProcess_slope`` frames in a single pass.

    Unrounded and in the float operations of the single-solve producers
    (``_derived.p_slope_from_source`` / ``p_section_from_source`` via
    ``_derived._process_flows._mle_slope``), so a rolling sub-solve reads the same slope and
    section as the single solve and slope + section = 1/eta (#140):

        conv_rate = 1/eta
        section⁰  = min_load · (1/eta_min − 1/eta) · (1 / (1 − min_load))  (min_load_efficiency only; min_load 0 → 0)
        slope⁰    = 1/eta − section⁰                                  (min_load_efficiency)
                  = conv_rate                                        (other processes)
        slope = slope⁰·k_sink/k_src, section = section⁰/k_src        (#10 / Q12: direct units only)

    The slope and section values are computed for the second frame; we share
    the intermediate dicts here so the work isn't duplicated across three independent
    ``derive_*`` calls.
    """
    processes = _read_singles(input_dir / "process.csv", provider=provider)
    process_minload = frozenset(
        _read_singles(solve_data_dir / "process_minload.csv",
                      provider=provider)
    )
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    # #10 / Q12: direct-unit conversion_flow_coeff ratio, keyed on p — same direct-set definition
    # (process_unit ∩ p of process_source_sink_eff) as _arithmetic._direct_flow_coef_ratio.  A zero
    # coefficient keeps its uncapped-edge meaning (ratio 1.0, unfolded); no warning here — the
    # DB-direct producer (p_slope_from_source) already logs the one zero-coefficient warning.
    process_unit_set = frozenset(
        _read_singles(input_dir / "process_unit.csv", provider=provider)
    )
    pss_eff_arcs = {
        p: (src, snk) for (p, src, snk) in
        _read_triples(solve_data_dir / "process_source_sink_eff.csv", provider=provider)
    }
    src_coef = _read_pair_value_dict(
        input_dir / "p_process_source_conversion_flow_coeff.csv", provider=provider)
    sink_coef = _read_pair_value_dict(
        input_dir / "p_process_sink_conversion_flow_coeff.csv", provider=provider)
    direct_ratio: dict[str, tuple[float, float]] = {}
    for p in process_unit_set & pss_eff_arcs.keys():
        src, snk = pss_eff_arcs[p]
        k_src = src_coef.get((p, src), 1.0)
        k_sink = sink_coef.get((p, snk), 1.0)
        direct_ratio[p] = (1.0, 1.0) if (k_src == 0.0 or k_sink == 0.0) else (k_src, k_sink)

    eff: dict[tuple[str, str, str], float] = {}
    min_load: dict[tuple[str, str, str], float] = {}
    eff_min: dict[tuple[str, str, str], float] = {}
    pdt_path = solve_data_dir / "pdtProcess.csv"
    pdt_df = provider.get(_provider_key(pdt_path))
    if pdt_df is not None:
        for row in pdt_df.iter_rows():
            if len(row) < 5:
                continue
            c0 = _cell_str(row[0])
            if not c0:
                continue
            try:
                v = float(row[4])
            except (ValueError, TypeError):
                continue
            c1, c2, c3 = _cell_str(row[1]), _cell_str(row[2]), _cell_str(row[3])
            key = (c0, c2, c3)  # (process, period, time)
            if c1 == "efficiency":
                eff[key] = v
            elif c1 == "min_load":
                min_load[key] = v
            elif c1 == "efficiency_at_min_load":
                eff_min[key] = v

    # pdtConversion_rate columns + intermediate conv_rate dict.
    conv_rate: dict[tuple[str, str, str], float] = {}
    cr_p: list[str] = []
    cr_d: list[str] = []
    cr_t: list[str] = []
    cr_v: list[str] = []
    for p in processes:
        for (d, t) in dt:
            e = eff.get((p, d, t), 0.0)
            v = 1.0 / e if e else 0.0
            conv_rate[(p, d, t)] = v
            cr_p.append(p)
            cr_d.append(d)
            cr_t.append(t)
            cr_v.append(repr(v))
    conv_frame = _utf8_frame({
        "process": cr_p, "period": cr_d, "time": cr_t, "value": cr_v,
    })

    # pdtProcess_section + intermediate slope dict (min_load_efficiency cells).
    mle_slope: dict[tuple[str, str, str], float] = {}
    sec_p: list[str] = []
    sec_d: list[str] = []
    sec_t: list[str] = []
    sec_v: list[str] = []
    for p in processes:
        if p not in process_minload:
            continue
        k_src, k_sink = direct_ratio.get(p, (1.0, 1.0))
        for (d, t) in dt:
            cr = conv_rate.get((p, d, t), 0.0)
            ml = min_load.get((p, d, t), 0.0)
            # No efficiency_at_min_load in this cell (pdtProcess resolves an unauthored one to 0, and 0 is
            # no usable efficiency): the efficiency (a flat curve, section 0), as ``_derived._process_flows._mle_eta_min``.
            em = eff_min.get((p, d, t)) or eff.get((p, d, t), 0.0)
            denom = 1.0 - ml
            # The float operations of ``_derived._process_flows._mle_section`` / ``_mle_slope`` in their order (byte parity with
            # the single solve); a flat curve (em = eff) gives a section of exactly 0.  Fold the direct-unit
            # ratio onto the unfolded section⁰/slope⁰ afterwards (#10 / Q12), same order as
            # ``_derived.p_section_from_source`` / ``p_slope_from_source``.
            v = ml * ((1.0 / em if em else 0.0) - cr) * (1.0 / denom) if (ml != 0.0 and denom) else 0.0
            slope0 = cr - v
            mle_slope[(p, d, t)] = slope0 * k_sink / k_src
            sec_p.append(p)
            sec_d.append(d)
            sec_t.append(t)
            sec_v.append(repr(v / k_src))
    section_frame = _utf8_frame({
        "process": sec_p, "period": sec_d, "time": sec_t, "value": sec_v,
    })

    # pdtProcess_slope.
    sl_p: list[str] = []
    sl_d: list[str] = []
    sl_t: list[str] = []
    sl_v: list[str] = []
    for p in processes:
        in_min = p in process_minload
        k_src, k_sink = direct_ratio.get(p, (1.0, 1.0))
        for (d, t) in dt:
            cr = conv_rate.get((p, d, t), 0.0)
            v = mle_slope.get((p, d, t), cr * k_sink / k_src) if in_min else cr * k_sink / k_src
            sl_p.append(p)
            sl_d.append(d)
            sl_t.append(t)
            sl_v.append(repr(v))
    slope_frame = _utf8_frame({
        "process": sl_p, "period": sl_d, "time": sl_t, "value": sl_v,
    })

    return conv_frame, section_frame, slope_frame


def emit_pdtConversion_rate_section_slope(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``pdtConversion_rate_section_slope`` to the Provider."""
    _conv, sec, slope = _derive_conversion_trio(
        input_dir, solve_data_dir, provider=provider,
    )
    _emit(provider, "solve_data/pdtProcess_section.csv", sec)
    _emit(provider, "solve_data/pdtProcess_slope.csv", slope)


def _read_pair_value_dict(path: Path,
                          *, provider: "object | None" = None,
                          ) -> dict[tuple[str, str], float]:
    """Read a ``(process, node, value)`` CSV into ``dict[(process, node)] = float(value)``.

    Mirrors :func:`_read_triples` but parses the third column as a float; used for the
    direct-unit ``conversion_flow_coeff`` fold (#10 / Q12) in :func:`_derive_conversion_trio`.
    """
    out: dict[tuple[str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 3:
            continue
        c0, c1 = _cell_str(row[0]), _cell_str(row[1])
        if not (c0 and c1):
            continue
        try:
            out[(c0, c1)] = float(row[2])
        except (ValueError, TypeError):
            continue
    return out
