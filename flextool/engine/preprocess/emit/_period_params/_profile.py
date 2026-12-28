"""``pdtProfile``."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _cell_str,
    _emit,
    _provider_key,
    _read_keyed4_float,
    _read_pairs,
    _read_pairs_to_dict,
    _read_singles,
)
from flextool.engine.preprocess.emit._pdt_lookup import (
    stochastic_members,
    _check_pre_reveal_reads_have_forecast,
    _check_forecast_covers_horizon,
    read_fan_for_d,
)
from flextool.engine.preprocess.emit._vectorize import (
    _value_lookup,
    build_entity_dt_grid,
    build_fold_frame,
    coalesce_value,
    collect_value_frame,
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
    step from the fan on (:func:`_check_forecast_covers_horizon`).  Called by :func:`derive_pdtProfile`."""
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
                                 *,
                                 provider: "object | None" = None,
                                 engine: str = "eager") -> pl.DataFrame:
    """Materialise the ``pdtProfile`` frame.

    The 5-branch cascade as vectorized polars (left-joins + ``coalesce`` in cascade-priority order + the
    group-by-sum folds), per roll over the roll's own window.  Columns ``profile, period, time, value``, all
    ``Utf8``; entity-major row order; ``repr(v)`` value cells.

    Entity key = ``profile`` (single Utf8 col), NO param axis.  Branches
    (priority): (1) stochastic fold, (2) parent-period fold, (3)
    ``pt_profile[(profile, time)]``, (4) ``p_profile[profile]``, (5)
    literal ``0.0``.  The ``pbt_profile`` key is a 4-tuple
    ``(profile, tb, ts, t)`` (NO param), so the fold key cols are the
    single ``["profile"]`` column.

    The lookups hold one row per key, the last value (``_value_lookup``).  ``pbt`` stays a dict: the coverage checks
    read it.
    """
    profiles = _read_singles(input_dir / "profile.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    # pbt / pt / p loaders.
    pbt_profile = _read_keyed4_float(solve_data_dir / "pbt_profile.csv", provider=provider)
    pt_lookup = _value_lookup(provider.get(_provider_key(solve_data_dir / "pt_profile.csv")), (0, 1), 2,
                              ["profile", "time"], "v_pt", nonempty_keys=True)
    p_lookup = _value_lookup(provider.get(_provider_key(input_dir / "p_profile.csv")), (0,), 1,
                             ["profile"], "v_p", nonempty_keys=True)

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
        .join(pt_lookup, on=["profile", "time"], how="left")
        .join(p_lookup, on=["profile"], how="left")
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
          derive_pdtProfile(
              input_dir, solve_data_dir, provider=provider))
