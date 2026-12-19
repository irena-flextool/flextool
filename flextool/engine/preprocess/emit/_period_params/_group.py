"""``pdGroup``, ``pdtGroup`` and ``pdtCommodity`` (row-wise and vectorized), with their group / commodity readers."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _cell_str,
    _emit,
    _provider_key,
    _read_pairs,
)
from flextool.engine.preprocess.emit._pdt_lookup import (
    stochastic_members,
    _anchor_fan_members,
    _check_pbt_branch_coverage,
    _check_pre_reveal_reads_have_forecast,
    _check_forecast_covers_horizon,
    _check_ungrouped_reads_have_realized_branch,
    _read_pbt,
    fold_over_tiers,
    inherit_pd_branch_periods,
    read_fan_for_d,
    ts_tiers,
)
from flextool.engine.preprocess.emit._vectorize import (
    build_entity_dt_grid,
    build_entity_period_grid,
    build_fold_frame,
    coalesce_value,
    collect_value_frame,
    lift_dict_to_lookup,
)
from flextool.engine.preprocess.emit._period_params._common import (
    _read_pairs_to_dict,
    _read_singles,
    _utf8_frame,
)


# ---------------------------------------------------------------------------
# Group / commodity period-param fallbacks and the inflow
# positive/negative split.
#
# Procedural shape with dict lookups in a nested loop — optimal for the
# per-row access pattern.  Output is byte-for-byte so the
# parity tests can ``filecmp``.
# ---------------------------------------------------------------------------


# flextool_base.dat L196-201 — group period param taxonomies.
_GROUP_PERIOD_PARAM: frozenset[str] = frozenset((
    "capacity_margin_absolute", "capacity_margin_relative", "co2_price", "co2_max_period", "co2_max_total",
    "inertia_limit", "invest_max_period", "invest_min_period",
    "max_cumulative_flow", "min_cumulative_flow", "non_synchronous_limit",
    "penalty_inertia", "penalty_non_synchronous",
    "max_instant_flow", "min_instant_flow", "penalty_capacity_margin",
    "retire_max_period", "retire_min_period",
    "cumulative_max_capacity", "cumulative_min_capacity",
))
_GROUP_TIME_PARAM: frozenset[str] = frozenset((
    "co2_price", "max_instant_flow", "min_instant_flow",
))
_GROUP_PARAM_DEFAULT_5000: frozenset[str] = frozenset((
    "penalty_inertia", "penalty_capacity_margin", "penalty_non_synchronous",
))


def _read_p_2(path: Path,
              *, provider: "object | None" = None,
              ) -> dict[tuple[str, str], float]:
    """Read a 3-col CSV ``(key1, key2, value)`` into a dict.

    Mirrors legacy ``_read_p_2`` (entity_period_calc_params.py L1965).
    """
    out: dict[tuple[str, str], float] = {}
    df = provider.get(_provider_key(path))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 3:
            continue
        c0, c1 = _cell_str(row[0]), _cell_str(row[1])
        if c0 and c1:
            try:
                out[(c0, c1)] = float(row[2])
            except (ValueError, TypeError):
                continue
    return out


def _read_pd_2(path: Path,
               *, provider: "object | None" = None,
               ) -> dict[tuple[str, str, str], float]:
    """Read a 4-col CSV ``(k1, k2, k3, value)`` into a dict."""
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



def _inherit_pd_2_branch_periods(pd_: dict, dt: "list[tuple[str, str]]", solve_data_dir: Path,
                                 *, key_cols: "list[str]",
                                 provider: "object | None") -> dict:
    """``pd_`` (``(entity, param, period) -> value``) with each stochastic branch period of ``dt``
    given its anchor period's entries (:func:`inherit_pd_branch_periods`).  Shared by the legacy
    and vectorized ``pdtGroup`` / ``pdtCommodity`` derives so both read the same dict."""
    pe_for_d = _read_pairs_to_dict(solve_data_dir / "period__branch.csv", key_col=1, provider=provider)
    return inherit_pd_branch_periods(pd_, pe_for_d, key_cols=key_cols, period_pos=2,
                                     periods=dict.fromkeys(d for d, _ in dt))

def _read_branches_for_d(period_branch_csv: Path,
                         *, provider: "object | None" = None,
                         ) -> dict[str, list[str]]:
    """``period__branch.csv`` is ``(branch_period, period)`` — index by
    the child period (column 1) and gather branch list."""
    out: dict[str, list[str]] = {}
    df = provider.get(_provider_key(period_branch_csv))
    if df is None:
        return out
    for row in df.iter_rows():
        if len(row) < 2:
            continue
        c0, c1 = _cell_str(row[0]), _cell_str(row[1])
        if c0 and c1:
            out.setdefault(c1, []).append(c0)
    return out


# ---------------------------------------------------------------------------
# write_pdGroup — flextool.mod L1115 (5-branch fallback).
# ---------------------------------------------------------------------------


def derive_pdGroup(input_dir: Path, solve_data_dir: Path,
                   *, provider: "object | None" = None) -> pl.DataFrame:
    """Materialise the ``pdGroup`` frame (5-branch fallback per (g, param, d)).

    Branches:
      1. ``pd_group[g, param, d]``                        — direct.
      2. ``sum_{db ∈ branches_for_d[d]} pd_group[g, param, db]`` — fold.
      3. ``p_group[g, param]``                            — scalar fallback.
      4. ``5000`` when ``param`` is a 5000-default penalty.
      5. ``0``.
    """
    pd_g = _read_pd_2(input_dir / "pd_group.csv", provider=provider)
    p_g = _read_p_2(input_dir / "p_group.csv", provider=provider)
    branches_for_d = _read_branches_for_d(
        solve_data_dir / "period__branch.csv", provider=provider,
    )
    groups = _read_singles(input_dir / "group.csv", provider=provider)
    period_in_use = _read_singles(
        solve_data_dir / "period_in_use_set.csv", provider=provider,
    )

    g_col: list[str] = []
    p_col: list[str] = []
    d_col: list[str] = []
    v_col: list[str] = []
    for g in groups:
        for param in _GROUP_PERIOD_PARAM:
            for d in period_in_use:
                if (g, param, d) in pd_g:
                    v = pd_g[(g, param, d)]
                else:
                    branched = [
                        pd_g[(g, param, db)]
                        for db in branches_for_d.get(d, ())
                        if (g, param, db) in pd_g
                    ]
                    if branched:
                        v = sum(branched)
                    elif (g, param) in p_g:
                        v = p_g[(g, param)]
                    elif param in _GROUP_PARAM_DEFAULT_5000:
                        v = 5000.0
                    else:
                        v = 0.0
                g_col.append(g)
                p_col.append(param)
                d_col.append(d)
                v_col.append(repr(v))
    return _utf8_frame({
        "group": g_col, "param": p_col, "period": d_col, "value": v_col,
    })


def derive_pdGroup_vectorized(input_dir: Path, solve_data_dir: Path,
                              *,
                              provider: "object | None" = None,
                              engine: str = "eager") -> pl.DataFrame:
    """Vectorized ``pdGroup`` derive — period-only, branch-sum, dedup-safe.

    Replaces the per-cell cascade loop in :func:`derive_pdGroup` with
    vectorized polars (left-joins + a group-by-sum for the branch fold +
    ``coalesce`` in cascade-priority order), still per roll over the
    roll's own window.  Output columns ``group, param, period, value``
    all ``Utf8`` (NO time axis), entity-major row order, ``repr(v)``
    value cells.

    Domain = ``group × _GROUP_PERIOD_PARAM`` (the live module frozenset,
    so iteration order matches legacy — S4) preserving order and
    duplicates; period axis = ``period_in_use`` (order + duplicates
    preserved).

    Cascade per ``(g, param, d)`` (5-branch):

    1. ``pd_group[g, param, d]``                                — direct.
    2. ``sum_{db ∈ branches_for_d[d], (g,param,db)∈pd_group}
        pd_group[g, param, db]``                               — fold,
       only when NON-empty.
    3. ``p_group[g, param]``                                   — scalar.
    4. ``5000`` when ``param ∈ _GROUP_PARAM_DEFAULT_5000``.
    5. ``0``.

    The branch-sum (D3 critique fix) is computed on the **de-duplicated**
    ``(group, param)`` set so a duplicated ``group`` entry in
    ``group.csv`` does NOT double-count the fold; the dup-preserving final
    grid then left-joins the per-``(group,param,period)`` sum back,
    re-expanding to every output row.
    """
    pd_g = _read_pd_2(input_dir / "pd_group.csv", provider=provider)
    p_g = _read_p_2(input_dir / "p_group.csv", provider=provider)
    branches_for_d = _read_branches_for_d(
        solve_data_dir / "period__branch.csv", provider=provider,
    )
    groups = _read_singles(input_dir / "group.csv", provider=provider)
    period_in_use = _read_singles(
        solve_data_dir / "period_in_use_set.csv", provider=provider,
    )

    key_cols = ["group", "param"]
    out_cols = [*key_cols, "period"]

    # Domain = group × _GROUP_PERIOD_PARAM, referencing the LIVE frozenset
    # object so iteration order matches the legacy loop (S4); preserve the
    # group list order + duplicates, never ``.unique()``.
    domain = [
        (g, param) for g in groups for param in list(_GROUP_PERIOD_PARAM)
    ]

    grid = build_entity_period_grid(
        domain, period_in_use, key_cols=key_cols,
    )

    # Branch 1 — direct pd_group[(g, param, d)].
    pd_df = lift_dict_to_lookup(pd_g, ["group", "param", "period"], "v_pd")

    # Branch 3 — scalar p_group[(g, param)].
    p_df = lift_dict_to_lookup(p_g, ["group", "param"], "v_p")

    # Branch 4 — 5000 default for the penalty params.
    def5000_params = list(_GROUP_PARAM_DEFAULT_5000)
    def5000_df = pl.DataFrame(
        {
            "param": def5000_params,
            "v_5000": [5000.0] * len(def5000_params),
        },
        schema={"param": pl.Utf8, "v_5000": pl.Float64},
    )

    # Branch 2 — branch-sum.  Expand (period d → branch period db),
    # preserving duplicate (d, db) rows (D2: duplicates must double-count
    # to match the legacy ``sum(...)`` over the branches list).
    exp_period: list[str] = []
    exp_db: list[str] = []
    for d in period_in_use:
        for db in branches_for_d.get(d, ()):
            exp_period.append(d)
            exp_db.append(db)
    exp = pl.DataFrame(
        {"period": exp_period, "db": exp_db},
        schema={"period": pl.Utf8, "db": pl.Utf8},
    )

    if exp.height > 0:
        pd_db = lift_dict_to_lookup(
            pd_g, ["group", "param", "db"], "v_pddb")
        # D3: de-dup the (group, param) set for the SUM ONLY so a
        # duplicated group does not double-count; the dup-preserving grid
        # re-expands the result back to every output row via the final
        # left-join.
        gp_unique = grid.select(["group", "param"]).unique()
        bsum = (
            gp_unique
            .join(exp, how="cross")
            # INNER join drops non-matching (g, param, db) → reproduces
            # both the ``if (g,param,db) in pd_g`` gate and the
            # ``if branched:`` non-empty gate.
            .join(pd_db, on=["group", "param", "db"], how="inner")
            .group_by(["group", "param", "period"])
            .agg(pl.col("v_pddb").sum().alias("v_branch"))
        )
    else:
        bsum = pl.DataFrame(
            {"group": [], "param": [], "period": [], "v_branch": []},
            schema={
                "group": pl.Utf8,
                "param": pl.Utf8,
                "period": pl.Utf8,
                "v_branch": pl.Float64,
            },
        )

    out = (
        grid
        .join(pd_df, on=["group", "param", "period"], how="left")
        .join(bsum, on=["group", "param", "period"], how="left")
        .join(p_df, on=["group", "param"], how="left")
        .join(def5000_df, on=["param"], how="left")
        .with_columns(
            coalesce_value([
                pl.col("v_pd"),      # branch 1 (direct)
                pl.col("v_branch"),  # branch 2 (branch-sum, non-empty)
                pl.col("v_p"),       # branch 3 (scalar)
                pl.col("v_5000"),    # branch 4 (5000 default set)
                pl.lit(0.0),         # branch 5 (default)
            ])
        )
    )
    return collect_value_frame(
        out, key_cols=out_cols, sort_cols=["__eo", "__po"], engine=engine,
    )


def emit_pdGroup(input_dir: Path, solve_data_dir: Path,
                  *, provider) -> None:
    """Emit ``pdGroup`` to the Provider."""
    _emit(provider, "solve_data/pdGroup.csv",
          derive_pdGroup_vectorized(
              input_dir, solve_data_dir, provider=provider))


# ---------------------------------------------------------------------------
# write_pdtGroup — flextool.mod L1126 (4-branch fallback: pt → pd → p → 0).
# ---------------------------------------------------------------------------


def derive_pdtGroup(input_dir: Path, solve_data_dir: Path,
                    *, provider: "object | None" = None) -> pl.DataFrame:
    """Materialise the ``pdtGroup`` frame.

    Branches: ``pt_group[g, param, t]`` → ``pd_group[g, param, d]`` →
    ``p_group[g, param]`` → 0.  A stochastic branch period without a
    ``pd_group`` row of its own uses its anchor period's.
    """
    pt_g = _read_pd_2(solve_data_dir / "pt_group.csv", provider=provider)  # same (k1, k2, k3, v) shape
    pd_g = _read_pd_2(input_dir / "pd_group.csv", provider=provider)
    p_g = _read_p_2(input_dir / "p_group.csv", provider=provider)
    groups = _read_singles(input_dir / "group.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)
    pd_g = _inherit_pd_2_branch_periods(pd_g, dt, solve_data_dir, key_cols=["group", "param", "period"],
                                        provider=provider)

    g_col: list[str] = []
    p_col: list[str] = []
    d_col: list[str] = []
    t_col: list[str] = []
    v_col: list[str] = []
    for g in groups:
        for param in _GROUP_TIME_PARAM:
            for (d, t) in dt:
                if (g, param, t) in pt_g:
                    v = pt_g[(g, param, t)]
                elif (g, param, d) in pd_g:
                    v = pd_g[(g, param, d)]
                elif (g, param) in p_g:
                    v = p_g[(g, param)]
                else:
                    v = 0.0
                g_col.append(g)
                p_col.append(param)
                d_col.append(d)
                t_col.append(t)
                v_col.append(repr(v))
    return _utf8_frame({
        "group": g_col, "param": p_col, "period": d_col, "time": t_col,
        "value": v_col,
    })


def derive_pdtGroup_vectorized(input_dir: Path, solve_data_dir: Path,
                               *,
                               provider: "object | None" = None,
                               engine: str = "eager") -> pl.DataFrame:
    """Vectorized ``pdtGroup`` derive — byte-parity with the legacy.

    Replaces the per-cell cascade loop in :func:`derive_pdtGroup` with
    vectorized polars (left-joins + ``coalesce`` in cascade-priority
    order), still per roll over the roll's own window.  Output is
    byte-identical to :func:`derive_pdtGroup`: columns ``group, param,
    period, time, value`` all ``Utf8``, entity-major row order,
    ``repr(v)`` value cells.

    Domain = ``group × _GROUP_TIME_PARAM`` (the live module frozenset, so
    iteration order matches legacy — S4) preserving order and duplicates,
    crossed with ``dt`` from ``steps_in_use``.

    Cascade (inline 4-branch, time-first):
    ``pt_group`` → ``pd_group`` → ``p_group`` → ``0.0``.
    """
    pt_g = _read_pd_2(solve_data_dir / "pt_group.csv", provider=provider)
    pd_g = _read_pd_2(input_dir / "pd_group.csv", provider=provider)
    p_g = _read_p_2(input_dir / "p_group.csv", provider=provider)
    groups = _read_singles(input_dir / "group.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)
    pd_g = _inherit_pd_2_branch_periods(pd_g, dt, solve_data_dir, key_cols=["group", "param", "period"],
                                        provider=provider)

    key_cols = ["group", "param"]
    out_cols = [*key_cols, "period", "time"]

    # Domain = group × _GROUP_TIME_PARAM, referencing the LIVE frozenset
    # object so iteration order matches the legacy loop (S4); preserve the
    # group list order + duplicates, never ``.unique()``.
    domain = [(g, param) for g in groups for param in list(_GROUP_TIME_PARAM)]

    grid = build_entity_dt_grid(domain, dt, key_cols=key_cols)

    pt_df = lift_dict_to_lookup(pt_g, ["group", "param", "time"], "v_pt")
    pd_df = lift_dict_to_lookup(pd_g, ["group", "param", "period"], "v_pd")
    p_df = lift_dict_to_lookup(p_g, ["group", "param"], "v_p")

    out = (
        grid
        .join(pt_df, on=["group", "param", "time"], how="left")
        .join(pd_df, on=["group", "param", "period"], how="left")
        .join(p_df, on=["group", "param"], how="left")
        .with_columns(
            coalesce_value([
                pl.col("v_pt"),   # branch 1 (time-first)
                pl.col("v_pd"),   # branch 2 (period)
                pl.col("v_p"),    # branch 3
                pl.lit(0.0),      # branch 4 (default)
            ])
        )
    )
    return collect_value_frame(out, key_cols=out_cols, engine=engine)


def emit_pdtGroup(input_dir: Path, solve_data_dir: Path,
                   *, provider) -> None:
    """Emit ``pdtGroup`` to the Provider."""
    _emit(provider, "solve_data/pdtGroup.csv",
          derive_pdtGroup_vectorized(
              input_dir, solve_data_dir, provider=provider))


# ---------------------------------------------------------------------------
# write_pdtCommodity — stochastic fold → parent-period fold → pt → pd → p → 0.
# ---------------------------------------------------------------------------

# commodityTimeParam = {price} (flextool_base.dat L134)
_COMMODITY_TIME_PARAM: tuple[str, ...] = ("price",)


class _CommodityFold:
    """The stochastic-time inputs of ``pdtCommodity``, shared by :func:`derive_pdtCommodity` and
    :func:`derive_pdtCommodity_vectorized`.

    ``pbt`` (``solve_data/pbt_commodity``, keys ``(commodity, param, branch, analysis_time, time)``; commodities
    with a price ladder are left out, their ``price`` is not used), the fold indexes of the solve, and ``stoch``: the
    commodities read per forecast branch -- those with a node (``commodity__node``) in a group with
    ``include_stochastics``.  Every other commodity reads the realized branch (the parent-period fold).  The input
    checks of the other stochastic-time readers run here.
    """

    def __init__(self, input_dir: Path, solve_data_dir: Path, commodities: list[str],
                 *, provider: "object | None") -> None:
        read = set(commodities) - set(_read_singles(solve_data_dir / "commodity_with_ladder.csv",
                                                    provider=provider))
        self.pbt = {k: v for k, v in _read_pbt(solve_data_dir / "pbt_commodity.csv", provider=provider).items()
                    if k[0] in read}
        self.stoch: set[str] = set()
        self.ts_for_d: dict[str, list[str]] = {}
        self.tb_for_d: dict[str, list[str]] = {}
        self.pe_for_d: dict[str, list[str]] = {}
        self.fan_for_d: "dict[str, list[str]]" = {}
        if not self.pbt:
            return
        stoch_nodes = stochastic_members(input_dir / "group__node.csv", input_dir / "groupIncludeStochastics.csv",
                                         provider=provider)
        self.stoch = {c for c, n in _read_pairs(input_dir / "commodity__node.csv", provider=provider)
                      if n in stoch_nodes}
        self.ts_for_d = _read_pairs_to_dict(solve_data_dir / "first_timesteps.csv", key_col=0, provider=provider)
        self.tb_for_d = _read_pairs_to_dict(solve_data_dir / "solve_branch__time_branch.csv", key_col=0,
                                            provider=provider)
        self.pe_for_d = _read_pairs_to_dict(solve_data_dir / "period__branch.csv", key_col=1, provider=provider)
        self.fan_for_d = read_fan_for_d(solve_data_dir, provider=provider)
        anchor_members = _anchor_fan_members(solve_data_dir / "period__branch.csv", provider=provider)
        _check_ungrouped_reads_have_realized_branch(self.pbt, 1, self.stoch, anchor_members, self.tb_for_d,
                                                    self.ts_for_d, fan_for_d=self.fan_for_d, kind="commodity")
        _check_pbt_branch_coverage(self.pbt, 1, anchor_members, self.tb_for_d, self.ts_for_d, self.fan_for_d,
                                   kind="commodity")
        _check_pre_reveal_reads_have_forecast(self.pbt, 1, self.stoch, self.tb_for_d, self.ts_for_d, self.pe_for_d,
                                              self.fan_for_d, solve_data_dir, provider=provider, kind="commodity")
        _check_forecast_covers_horizon(self.pbt, 1, self.stoch, self.tb_for_d, self.ts_for_d, self.pe_for_d,
                                       self.fan_for_d, solve_data_dir, provider=provider, kind="commodity")

    def get(self, c: str, param: str, d: str, t: str, tiers: "list[list[str]]") -> "float | None":
        """The folded value of the cell (branch 1, then branch 2), or ``None``."""
        if not self.pbt:
            return None
        if c in self.stoch:
            v = fold_over_tiers(self.pbt, (c, param), [self.tb_for_d.get(d, ())], tiers, t)
            if v is not None:
                return v
        pe_list = self.pe_for_d.get(d, ())
        if pe_list:
            return fold_over_tiers(self.pbt, (c, param), [self.tb_for_d.get(pe, ()) for pe in pe_list], tiers, t)
        return None


def derive_pdtCommodity(input_dir: Path, solve_data_dir: Path,
                        *, provider: "object | None" = None) -> pl.DataFrame:
    """Materialise the ``pdtCommodity`` frame.

    Domain: commodity × commodityTimeParam × dt.
    Branches: stochastic fold (a commodity of :attr:`_CommodityFold.stoch` on a forecast branch period) →
    parent-period fold (the realized branch) → ``pt_commodity`` → ``pd_commodity`` → ``p_commodity`` → 0.
    A stochastic branch period without a ``pd_commodity`` row of its own
    uses its anchor period's.
    """
    pt = _read_pd_2(solve_data_dir / "pt_commodity.csv", provider=provider)
    pd_ = _read_pd_2(input_dir / "pd_commodity.csv", provider=provider)
    p = _read_p_2(input_dir / "p_commodity.csv", provider=provider)
    commodities = _read_singles(input_dir / "commodity.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)
    pd_ = _inherit_pd_2_branch_periods(pd_, dt, solve_data_dir,
                                       key_cols=["commodity", "param", "period"], provider=provider)
    fold = _CommodityFold(input_dir, solve_data_dir, commodities, provider=provider)
    tiers_by_d = ({d: ts_tiers(d, fold.ts_for_d, fold.fan_for_d) for d in dict.fromkeys(d for d, _t in dt)}
                  if fold.pbt else {})

    c_col: list[str] = []
    p_col: list[str] = []
    d_col: list[str] = []
    t_col: list[str] = []
    v_col: list[str] = []
    for c in commodities:
        for param in _COMMODITY_TIME_PARAM:
            for (d, t) in dt:
                v = fold.get(c, param, d, t, tiers_by_d.get(d, []))
                if v is None:
                    v = pt.get((c, param, t))
                if v is None:
                    v = pd_.get((c, param, d))
                if v is None:
                    v = p.get((c, param), 0.0)
                c_col.append(c)
                p_col.append(param)
                d_col.append(d)
                t_col.append(t)
                v_col.append(repr(v))
    return _utf8_frame({
        "commodity": c_col, "param": p_col, "period": d_col, "time": t_col,
        "value": v_col,
    })


def derive_pdtCommodity_vectorized(input_dir: Path, solve_data_dir: Path,
                                   *,
                                   provider: "object | None" = None,
                                   engine: str = "eager") -> pl.DataFrame:
    """Vectorized ``pdtCommodity`` derive — byte-parity with the legacy.

    Replaces the per-cell cascade loop in :func:`derive_pdtCommodity`
    with vectorized polars (left-joins + ``coalesce`` in cascade-priority
    order), still per roll over the roll's own window.  Output is
    byte-identical to :func:`derive_pdtCommodity`: columns ``commodity,
    param, period, time, value`` all ``Utf8``, entity-major row order,
    ``repr(v)`` value cells.

    Cascade: the stochastic + parent-period fold (:func:`build_fold_frame` over :class:`_CommodityFold`), then
    inline time-first ``pt_commodity`` → ``pd_commodity`` → ``p_commodity`` → ``0.0``.
    """
    pt = _read_pd_2(solve_data_dir / "pt_commodity.csv", provider=provider)
    pd_ = _read_pd_2(input_dir / "pd_commodity.csv", provider=provider)
    p = _read_p_2(input_dir / "p_commodity.csv", provider=provider)
    commodities = _read_singles(input_dir / "commodity.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)
    pd_ = _inherit_pd_2_branch_periods(pd_, dt, solve_data_dir,
                                       key_cols=["commodity", "param", "period"], provider=provider)

    key_cols = ["commodity", "param"]
    out_cols = [*key_cols, "period", "time"]

    # Domain = commodity × _COMMODITY_TIME_PARAM, preserving legacy
    # iteration order (commodity-major, param from the tuple) and never
    # ``.unique()``-d.
    domain = [(c, param) for c in commodities for param in _COMMODITY_TIME_PARAM]

    grid = build_entity_dt_grid(domain, dt, key_cols=key_cols)

    pt_df = lift_dict_to_lookup(
        pt, ["commodity", "param", "time"], "v_pt")
    pd_df = lift_dict_to_lookup(
        pd_, ["commodity", "param", "period"], "v_pd")
    p_df = lift_dict_to_lookup(
        p, ["commodity", "param"], "v_p")

    fold = _CommodityFold(input_dir, solve_data_dir, commodities, provider=provider)
    fold_df = build_fold_frame(
        pbt=fold.pbt,
        pbt_key_cols=key_cols,
        out_key_cols=out_cols,
        ts_for_d=fold.ts_for_d,
        tb_for_d=fold.tb_for_d,
        pe_for_d=fold.pe_for_d,
        stoch_entities=fold.stoch,
        stoch_filter_cols=["commodity"],
        periods=[d for (d, _t) in dt],
        fan_for_d=fold.fan_for_d,
    )

    out = (
        grid
        .join(pt_df, on=["commodity", "param", "time"], how="left")
        .join(pd_df, on=["commodity", "param", "period"], how="left")
        .join(p_df, on=["commodity", "param"], how="left")
    )
    if fold_df is not None:
        out = out.join(fold_df, on=out_cols, how="left")
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias("v_fold"))
    out = out.with_columns(
        coalesce_value([
            pl.col("v_fold"),  # stochastic + parent-period fold
            pl.col("v_pt"),    # time-first
            pl.col("v_pd"),    # period
            pl.col("v_p"),     # constant
            pl.lit(0.0),       # default
        ])
    )
    return collect_value_frame(out, key_cols=out_cols, engine=engine)


def emit_pdtCommodity(input_dir: Path, solve_data_dir: Path,
                       *, provider) -> None:
    """Emit ``pdtCommodity`` to the Provider."""
    _emit(provider, "solve_data/pdtCommodity.csv",
          derive_pdtCommodity_vectorized(
              input_dir, solve_data_dir, provider=provider))
