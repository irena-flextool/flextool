"""``pdtNodeInflow`` (row-wise and vectorized) and the positive / negative inflow split."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.preprocess._provider_io import (
    _emit,
    _provider_key,
)
from flextool.engine.preprocess.emit._base_steps import read_new_step_base_steps
from flextool.engine.preprocess.emit._pdt_lookup import (
    built_in_state_labels,
    stochastic_members,
    _anchor_fan_members,
    _check_pbt_branch_coverage,
    _check_pre_reveal_reads_have_forecast,
    _check_forecast_covers_horizon,
    _check_ungrouped_reads_have_realized_branch,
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
    _cell_str,
    _read_pairs,
    _read_pairs_to_dict,
    _read_singles,
    _utf8_frame,
)


# ---------------------------------------------------------------------------
# write_pdtNodeInflow — flextool.mod L1325 (3-branch).
# ---------------------------------------------------------------------------


def _check_stochastic_inflow(pbt_inflow: dict[tuple[str, str, str, str], float],
                             stoch_node: set[str],
                             eligible_nodes: list[str],
                             solve_data_dir: Path,
                             tb_for_d: dict[str, list[str]],
                             ts_for_d: dict[str, list[str]],
                             fan_for_d: dict[str, list[str]],
                             pe_for_d: dict[str, list[str]],
                             *, provider: "object | None" = None,
                             steps: "list[tuple[str, str]] | None" = None) -> None:
    """The input checks of the other stochastic-time readers, for a node's stochastic ``inflow``.

    A node outside every ``include_stochastics`` group reads the realized branch's inflow on a fan's branch
    periods, so a forecasts-only fan cannot serve it; a node must author every active forecast of a fan, or
    none; before the reveal a period reads the forecast made when the solve or roll starts, which must cover it;
    and the forecast made at the fan start must cover every step from the fan on (items 255, 307).
    Shared by :func:`derive_pdtNodeInflow` and :func:`derive_pdtNodeInflow_vectorized`; *steps* is the reader's
    ``(period, time)`` grid when it is not ``steps_in_use`` (the capacity margin's peak demand).
    """
    eligible = set(eligible_nodes)
    keyed = {(n, "inflow", tb, ts, t): v for (n, tb, ts, t), v in pbt_inflow.items() if n in eligible}
    if not keyed:
        return
    anchor_members = _anchor_fan_members(solve_data_dir / "period__branch.csv", provider=provider)
    # A built-in storage's inflow is on its internal state node: the messages name the storage (D16).
    labels = built_in_state_labels(provider)
    _check_ungrouped_reads_have_realized_branch(keyed, 1, stoch_node, anchor_members, tb_for_d, ts_for_d,
                                                fan_for_d=fan_for_d, kind="node", labels=labels)
    _check_pbt_branch_coverage(keyed, 1, anchor_members, tb_for_d, ts_for_d, fan_for_d, kind="node",
                               labels=labels)
    _check_pre_reveal_reads_have_forecast(keyed, 1, stoch_node, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                          solve_data_dir, provider=provider, kind="node", steps=steps,
                                          labels=labels)
    _check_forecast_covers_horizon(keyed, 1, stoch_node, tb_for_d, ts_for_d, pe_for_d, fan_for_d,
                                          solve_data_dir, provider=provider, kind="node", labels=labels)


def derive_pdtNodeInflow(input_dir: Path, solve_data_dir: Path,
                         *, provider: "object | None" = None,
                         ) -> pl.DataFrame:
    """Materialise the ``pdtNodeInflow`` frame.

    Columns: ``node, period, time, value`` — all ``Utf8`` (value cells
    are ``repr(v)`` so int/float distinction round-trips byte-identically
    to the legacy ``fh.write(f"{n},{d},{t},{repr(v)}\\n")`` emission).

    Branches:
      1. Stochastic fold-in (``pbt_node_inflow`` over stochastic node).
      2. Parent-period fold-in (``pbt_node_inflow`` over parent periods).
      3. Deterministic additive sum of the 4 scaling methods:
         * ``scale_to_annual_flow``            — pfa[n,d] * pti[n,t]
         * ``scale_in_proportion``             — pfp[n,d] * pti[n,t]
         * ``scale_to_annual_and_peak_flow``   — slope[n,d] * pti[n,t] - section[n,d] * n(t)
           (n(t) = original time steps in solve step t, 1 without new_stepduration)
         * ``use_original``                    — pti[n,t]

    Domain: nodes whose method is anything BUT ``no_inflow``.  Non-
    balance-union nodes get 0 (mod L1280 guard).
    """
    nodes = _read_singles(input_dir / "node.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)

    inflow_method_pairs = frozenset(
        _read_pairs(solve_data_dir / "node__inflow_method.csv",
                    provider=provider)
    )
    n_balance = frozenset(
        _read_singles(solve_data_dir / "nodeBalance.csv", provider=provider)
    )
    n_balance_period = frozenset(
        _read_singles(solve_data_dir / "nodeBalancePeriod.csv",
                      provider=provider)
    )
    balance_union = n_balance | n_balance_period

    stoch_node = stochastic_members(
        input_dir / "group__node.csv",
        input_dir / "groupIncludeStochastics.csv",
        provider=provider,
    )

    ts_for_d = _read_pairs_to_dict(
        solve_data_dir / "first_timesteps.csv", key_col=0,
        provider=provider,
    )
    tb_for_d = _read_pairs_to_dict(
        solve_data_dir / "solve_branch__time_branch.csv", key_col=0,
        provider=provider,
    )
    # period__branch.csv stores (db, d) — child key column is 1.
    pe_for_d = _read_pairs_to_dict(
        solve_data_dir / "period__branch.csv", key_col=1,
        provider=provider,
    )

    # pbt_node_inflow{(n, branch, ts, t) → value}
    pbt_inflow: dict[tuple[str, str, str, str], float] = {}
    pbt_path = solve_data_dir / "pbt_node_inflow.csv"
    pbt_df = provider.get(_provider_key(pbt_path))
    if pbt_df is not None:
        for row in pbt_df.iter_rows():
            if len(row) < 5:
                continue
            c0, c1, c2, c3 = (_cell_str(row[0]), _cell_str(row[1]),
                              _cell_str(row[2]), _cell_str(row[3]))
            if c0 and c1 and c2 and c3:
                try:
                    pbt_inflow[(c0, c1, c2, c3)] = float(row[4])
                except (ValueError, TypeError):
                    continue

    # ptNode_inflow{(n, t) → value}
    pt_inflow: dict[tuple[str, str], float] = {}
    pti_path = solve_data_dir / "ptNode_inflow.csv"
    pti_df = provider.get(_provider_key(pti_path))
    if pti_df is not None:
        for row in pti_df.iter_rows():
            if len(row) < 3:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 and c1:
                try:
                    pt_inflow[(c0, c1)] = float(row[2])
                except (ValueError, TypeError):
                    continue

    # pdNode lookup limited to (annual_flow, peak_inflow).
    pdNode_af: dict[tuple[str, str], float] = {}
    pdNode_pk: dict[tuple[str, str], float] = {}
    pdn_path = solve_data_dir / "pdNode.csv"
    pdn_df = provider.get(_provider_key(pdn_path))
    if pdn_df is not None:
        for row in pdn_df.iter_rows():
            if len(row) < 4:
                continue
            c0 = _cell_str(row[0])
            if c0:
                try:
                    v = float(row[3])
                except (ValueError, TypeError):
                    continue
                c1, c2 = _cell_str(row[1]), _cell_str(row[2])
                if c1 == "annual_flow":
                    pdNode_af[(c0, c2)] = v
                elif c1 == "peak_inflow":
                    pdNode_pk[(c0, c2)] = v

    def _read_2_keyed_value(path: Path) -> dict[tuple[str, str], float]:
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

    pfa = _read_2_keyed_value(
        solve_data_dir / "period_flow_annual_multiplier.csv"
    )
    pfp = _read_2_keyed_value(
        solve_data_dir / "period_flow_proportional_multiplier.csv"
    )
    nos_slope = _read_2_keyed_value(solve_data_dir / "new_old_slope.csv")
    nos_section = _read_2_keyed_value(solve_data_dir / "new_old_section.csv")
    # Original time steps per solve step (``new_stepduration``; absent → 1):
    # the peak section is per original step.
    n_of, _absorbed = read_new_step_base_steps(solve_data_dir, provider=provider)

    eligible_nodes = [
        n for n in nodes if (n, "no_inflow") not in inflow_method_pairs
    ]
    fan_for_d = read_fan_for_d(solve_data_dir, provider=provider)
    _check_stochastic_inflow(pbt_inflow, stoch_node, eligible_nodes, solve_data_dir,
                             tb_for_d, ts_for_d, fan_for_d, pe_for_d, provider=provider)

    # ts tiers per period: d's own first step and the fan start, in ts_tiers order (per value cell).
    tiers_by_d = {d: ts_tiers(d, ts_for_d, fan_for_d) for d in dict.fromkeys(d for d, _t in dt)}
    nodes_col: list[str] = []
    periods_col: list[str] = []
    times_col: list[str] = []
    values_col: list[str] = []
    for n in eligible_nodes:
        is_stoch = n in stoch_node
        in_balance = n in balance_union
        has_scale_annual = (n, "scale_to_annual_flow") in inflow_method_pairs
        has_scale_proportion = (n, "scale_in_proportion") in inflow_method_pairs
        has_scale_peak = (n, "scale_to_annual_and_peak_flow") in inflow_method_pairs
        has_use_original = (n, "use_original") in inflow_method_pairs
        for (d, t) in dt:
            emit_v: float | None = None
            tiers = tiers_by_d[d]
            # Branch 1: stochastic fold-in.
            if is_stoch:
                emit_v = fold_over_tiers(pbt_inflow, (n,), [tb_for_d.get(d, ())], tiers, t)
            # Branch 2: parent-period fold-in.
            if emit_v is None:
                pe_list = pe_for_d.get(d, ())
                if pe_list:
                    emit_v = fold_over_tiers(pbt_inflow, (n,), [tb_for_d.get(pe, ()) for pe in pe_list],
                                             tiers, t)
            # Branch 3: deterministic additive sum.
            if emit_v is None:
                value = 0.0
                if in_balance:
                    pti = pt_inflow.get((n, t), 0.0)
                    if has_scale_annual and pdNode_af.get((n, d), 0.0):
                        value += pfa.get((n, d), 0.0) * pti
                    if has_scale_proportion and pdNode_af.get((n, d), 0.0):
                        value += pfp.get((n, d), 0.0) * pti
                    if (has_scale_peak
                            and pdNode_af.get((n, d), 0.0)
                            and pdNode_pk.get((n, d), 0.0)):
                        value += nos_slope.get((n, d), 0.0) * pti \
                                 - nos_section.get((n, d), 0.0) * n_of.get(t, 1.0)
                    if has_use_original:
                        value += pti
                emit_v = value
            nodes_col.append(n)
            periods_col.append(d)
            times_col.append(t)
            values_col.append(repr(emit_v))
    return _utf8_frame({
        "node": nodes_col,
        "period": periods_col,
        "time": times_col,
        "value": values_col,
    })


def derive_pdtNodeInflow_vectorized(input_dir: Path, solve_data_dir: Path,
                                    *,
                                    provider: "object | None" = None,
                                    engine: str = "eager",
                                    steps: "list[tuple[str, str]] | None" = None,
                                    pt_inflow: "dict[tuple[str, str], float] | None" = None,
                                    pbt_path: "Path | None" = None,
                                    per_original_step: bool = False) -> pl.DataFrame:
    """Vectorized ``pdtNodeInflow`` derive — parity with the legacy.

    The keyword overrides evaluate the same inflow on another grid (the capacity margin's peak demand over the
    period's original timeline, :mod:`._capacity_margin_peak`): ``steps`` replaces the ``(period, time)`` grid of
    ``steps_in_use``, ``pt_inflow`` the ``(node, time)`` inflow of ``ptNode_inflow``, ``pbt_path`` the stochastic
    ``pbt_node_inflow`` frame, and ``per_original_step`` counts the peak section once per step (every step is an
    original step).  Without them the output is the solve's ``pdtNodeInflow``.

    Replaces the per-cell 3-branch scalar cascade in
    :func:`derive_pdtNodeInflow` with vectorized polars, still per roll
    over the roll's own window.  Output is byte-identical to
    :func:`derive_pdtNodeInflow`: columns ``node, period, time, value``
    all ``Utf8``, entity-major row order, ``repr(v)`` value cells.

    This family composes two already-proven patterns:

    * the single-``node``-key grid + ``build_fold_frame`` fold skeleton
      (branches 1 & 2 — stochastic + parent-period fold, identical to
      :func:`derive_pdtProfile_vectorized`); and
    * the gated additive SUM of branch 3 (the four inflow-scaling
      methods), assembled membership-gated-left-join + ``fill_null(0.0)``
      with a signed-zero normalization (identical mechanics to
      :func:`_derive_varCost_pair_vectorized`).

    The fold (branches 1-2) takes priority over the branch-3 deterministic
    sum, which is always non-null (its 0.0 floor for non-balance / no-
    method nodes), so ``coalesce(v_fold, v_b3)`` reproduces the legacy
    ``emit_v`` priority exactly.

    The reader block is copied VERBATIM from :func:`derive_pdtNodeInflow`
    so the deduped dicts / stoch set / float parses are byte-for-byte
    identical, and the vectorized lookups are lifted from those dicts (not
    re-read from the CSVs).
    """
    # --- Step 1: reader block copied VERBATIM from derive_pdtNodeInflow ----
    nodes = _read_singles(input_dir / "node.csv", provider=provider)
    dt = (steps if steps is not None
          else _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider))

    inflow_method_pairs = frozenset(
        _read_pairs(solve_data_dir / "node__inflow_method.csv",
                    provider=provider)
    )
    n_balance = frozenset(
        _read_singles(solve_data_dir / "nodeBalance.csv", provider=provider)
    )
    n_balance_period = frozenset(
        _read_singles(solve_data_dir / "nodeBalancePeriod.csv",
                      provider=provider)
    )
    balance_union = n_balance | n_balance_period

    stoch_node = stochastic_members(
        input_dir / "group__node.csv",
        input_dir / "groupIncludeStochastics.csv",
        provider=provider,
    )

    ts_for_d = _read_pairs_to_dict(
        solve_data_dir / "first_timesteps.csv", key_col=0,
        provider=provider,
    )
    tb_for_d = _read_pairs_to_dict(
        solve_data_dir / "solve_branch__time_branch.csv", key_col=0,
        provider=provider,
    )
    # period__branch.csv stores (db, d) — child key column is 1.
    pe_for_d = _read_pairs_to_dict(
        solve_data_dir / "period__branch.csv", key_col=1,
        provider=provider,
    )

    # pbt_node_inflow{(n, branch, ts, t) → value}
    pbt_inflow: dict[tuple[str, str, str, str], float] = {}
    if pbt_path is None:
        pbt_path = solve_data_dir / "pbt_node_inflow.csv"
    pbt_df = provider.get(_provider_key(pbt_path))
    if pbt_df is not None:
        for row in pbt_df.iter_rows():
            if len(row) < 5:
                continue
            c0, c1, c2, c3 = (_cell_str(row[0]), _cell_str(row[1]),
                              _cell_str(row[2]), _cell_str(row[3]))
            if c0 and c1 and c2 and c3:
                try:
                    pbt_inflow[(c0, c1, c2, c3)] = float(row[4])
                except (ValueError, TypeError):
                    continue

    # ptNode_inflow{(n, t) → value}
    pti_df = None
    if pt_inflow is None:
        pt_inflow = {}
        pti_path = solve_data_dir / "ptNode_inflow.csv"
        pti_df = provider.get(_provider_key(pti_path))
    if pti_df is not None:
        for row in pti_df.iter_rows():
            if len(row) < 3:
                continue
            c0, c1 = _cell_str(row[0]), _cell_str(row[1])
            if c0 and c1:
                try:
                    pt_inflow[(c0, c1)] = float(row[2])
                except (ValueError, TypeError):
                    continue

    # pdNode lookup limited to (annual_flow, peak_inflow).
    pdNode_af: dict[tuple[str, str], float] = {}
    pdNode_pk: dict[tuple[str, str], float] = {}
    pdn_path = solve_data_dir / "pdNode.csv"
    pdn_df = provider.get(_provider_key(pdn_path))
    if pdn_df is not None:
        for row in pdn_df.iter_rows():
            if len(row) < 4:
                continue
            c0 = _cell_str(row[0])
            if c0:
                try:
                    v = float(row[3])
                except (ValueError, TypeError):
                    continue
                c1, c2 = _cell_str(row[1]), _cell_str(row[2])
                if c1 == "annual_flow":
                    pdNode_af[(c0, c2)] = v
                elif c1 == "peak_inflow":
                    pdNode_pk[(c0, c2)] = v

    def _read_2_keyed_value(path: Path) -> dict[tuple[str, str], float]:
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

    pfa = _read_2_keyed_value(
        solve_data_dir / "period_flow_annual_multiplier.csv"
    )
    pfp = _read_2_keyed_value(
        solve_data_dir / "period_flow_proportional_multiplier.csv"
    )
    nos_slope = _read_2_keyed_value(solve_data_dir / "new_old_slope.csv")
    nos_section = _read_2_keyed_value(solve_data_dir / "new_old_section.csv")
    # Original time steps per solve step (``new_stepduration``; absent → 1):
    # the peak section is per original step.
    n_of, _absorbed = read_new_step_base_steps(solve_data_dir, provider=provider)
    if per_original_step:
        n_of = {}

    eligible_nodes = [
        n for n in nodes if (n, "no_inflow") not in inflow_method_pairs
    ]
    fan_for_d = read_fan_for_d(solve_data_dir, provider=provider)
    _check_stochastic_inflow(pbt_inflow, stoch_node, eligible_nodes, solve_data_dir,
                             tb_for_d, ts_for_d, fan_for_d, pe_for_d, provider=provider, steps=steps)

    # --- Step 2: grid + fold (branches 1 & 2), pdtProfile-shaped ----------
    key_cols = ["node"]
    out_cols = [*key_cols, "period", "time"]
    periods = [d for (d, _t) in dt]

    grid = build_entity_dt_grid(
        [(n,) for n in eligible_nodes], dt, key_cols=key_cols)

    fold = build_fold_frame(
        pbt=pbt_inflow,
        pbt_key_cols=["node"],
        out_key_cols=out_cols,
        ts_for_d=ts_for_d,
        tb_for_d=tb_for_d,
        pe_for_d=pe_for_d,
        stoch_entities=stoch_node,
        stoch_filter_cols=["node"],
        periods=periods,
        fan_for_d=fan_for_d,
    )

    # --- Step 3: branch 3 — deterministic gated additive sum --------------
    # Lift the Float64 value lookups from the deduped dicts.
    pti_df_lk = lift_dict_to_lookup(pt_inflow, ["node", "time"], "v_pti")
    pfa_df = lift_dict_to_lookup(pfa, ["node", "period"], "v_pfa")
    pfp_df = lift_dict_to_lookup(pfp, ["node", "period"], "v_pfp")
    slope_df = lift_dict_to_lookup(nos_slope, ["node", "period"], "v_slope")
    sect_df = lift_dict_to_lookup(nos_section, ["node", "period"], "v_sect")
    nstep_df = lift_dict_to_lookup(n_of, ["time"], "v_nstep")
    af_df = lift_dict_to_lookup(pdNode_af, ["node", "period"], "v_af")
    pk_df = lift_dict_to_lookup(pdNode_pk, ["node", "period"], "v_pk")

    # Per-node Boolean membership frames with EXPLICIT schema (an empty set
    # must NOT yield an all-Null frame).  The four ``has_*`` gates are
    # per-node memberships ``(n, method) ∈ inflow_method_pairs``.
    def _bool_frame(names: "set[str] | list[str]", col: str) -> pl.DataFrame:
        names = list(names)
        return pl.DataFrame(
            {"node": names, col: [True] * len(names)},
            schema={"node": pl.Utf8, col: pl.Boolean},
        )

    in_bal_df = _bool_frame(balance_union, "__in_bal")
    m_ann_df = _bool_frame(
        {n for (n, m) in inflow_method_pairs
         if m == "scale_to_annual_flow"}, "__m_ann")
    m_prop_df = _bool_frame(
        {n for (n, m) in inflow_method_pairs
         if m == "scale_in_proportion"}, "__m_prop")
    m_peak_df = _bool_frame(
        {n for (n, m) in inflow_method_pairs
         if m == "scale_to_annual_and_peak_flow"}, "__m_peak")
    m_orig_df = _bool_frame(
        {n for (n, m) in inflow_method_pairs
         if m == "use_original"}, "__m_orig")

    out = (
        grid
        .join(in_bal_df, on=["node"], how="left")
        .join(m_ann_df, on=["node"], how="left")
        .join(m_prop_df, on=["node"], how="left")
        .join(m_peak_df, on=["node"], how="left")
        .join(m_orig_df, on=["node"], how="left")
        .join(pti_df_lk, on=["node", "time"], how="left")
        .join(pfa_df, on=["node", "period"], how="left")
        .join(pfp_df, on=["node", "period"], how="left")
        .join(slope_df, on=["node", "period"], how="left")
        .join(sect_df, on=["node", "period"], how="left")
        .join(nstep_df, on=["time"], how="left")
        .join(af_df, on=["node", "period"], how="left")
        .join(pk_df, on=["node", "period"], how="left")
    )

    pti = pl.col("v_pti").fill_null(0.0)
    # Gate on the VALUE being non-zero (NEVER ``is_not_null``): a real
    # 0.0-valued af / pk key must gate the term OFF, matching the legacy
    # ``if ... pdNode_af.get((n, d), 0.0):`` truthiness guard.
    af_ok = pl.col("v_af").fill_null(0.0) != 0.0
    pk_ok = pl.col("v_pk").fill_null(0.0) != 0.0

    t_ann = (
        pl.when(pl.col("__m_ann").fill_null(False) & af_ok)
        .then(pl.col("v_pfa").fill_null(0.0) * pti)
        .otherwise(0.0)
    )
    t_prop = (
        pl.when(pl.col("__m_prop").fill_null(False) & af_ok)
        .then(pl.col("v_pfp").fill_null(0.0) * pti)
        .otherwise(0.0)
    )
    t_peak = (
        pl.when(pl.col("__m_peak").fill_null(False) & af_ok & pk_ok)
        .then(pl.col("v_slope").fill_null(0.0) * pti
              - pl.col("v_sect").fill_null(0.0) * pl.col("v_nstep").fill_null(1.0))
        .otherwise(0.0)
    )
    t_orig = (
        pl.when(pl.col("__m_orig").fill_null(False))
        .then(pti)
        .otherwise(0.0)
    )
    # Fixed add order (matches legacy :330-340).
    branch3 = t_ann + t_prop + t_peak + t_orig
    # Non-balance-union nodes get the 0.0 floor (legacy L328 guard).
    v_b3 = (
        pl.when(pl.col("__in_bal").fill_null(False))
        .then(branch3)
        .otherwise(0.0)
    )
    # Signed-zero normalization: the legacy seeds ``value = 0.0`` so any
    # ``±0.0`` term collapses to ``+0.0`` (legacy never emits ``"-0.0"``);
    # the peak term ``slope*pti - section`` can produce ``-0.0``.  Wrap
    # ``when(== 0.0).then(lit(0.0))`` (NOT ``lit(0.0) + sum`` — that form
    # leaves ``-0.0`` across rows; proven broken in the varCost round).
    v_b3 = (
        pl.when(v_b3 == 0.0)
        .then(pl.lit(0.0))
        .otherwise(v_b3)
    )

    # --- Step 4: coalesce (fold-priority) + collect -----------------------
    if fold is not None:
        out = out.join(fold, on=out_cols, how="left")
    else:
        out = out.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("v_fold"))

    out = out.with_columns(
        coalesce_value([
            pl.col("v_fold"),   # branches 1-2 (stoch + parent fold)
            v_b3,               # branch 3 (always non-null = 0.0 floor)
        ])
    )
    return collect_value_frame(out, key_cols=out_cols, engine=engine)


def emit_pdtNodeInflow(input_dir: Path, solve_data_dir: Path,
                        *, provider) -> None:
    """Emit ``pdtNodeInflow`` to the Provider."""
    _emit(provider, "solve_data/pdtNodeInflow.csv",
          derive_pdtNodeInflow_vectorized(
              input_dir, solve_data_dir, provider=provider))


# ---------------------------------------------------------------------------
# write_p_positive_negative_inflow — flextool.mod L1672 / L1675.
# ---------------------------------------------------------------------------


def _derive_positive_negative_inflow(
    input_dir: Path, solve_data_dir: Path,
    *, provider: "object | None" = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build both ``p_positive_inflow`` and ``p_negative_inflow`` frames
    from a single read of the real inflow: ``pdtNodeInflow_unmargined.csv``
    when an energy margin left it on the Provider (refreshed by every solve
    before this split runs), else ``pdtNodeInflow.csv``.  The dumped CSVs use
    the real demand, like the model's frames (no loader reads them)."""
    nodes = _read_singles(input_dir / "node.csv", provider=provider)
    dt = _read_pairs(solve_data_dir / "steps_in_use.csv", provider=provider)
    inflow_method_pairs = frozenset(
        _read_pairs(solve_data_dir / "node__inflow_method.csv",
                    provider=provider)
    )
    no_inflow_nodes = frozenset(
        n for n in nodes if (n, "no_inflow") in inflow_method_pairs
    )

    pdt_inflow: dict[tuple[str, str, str], float] = {}
    pdtni_df = provider.get(_provider_key(solve_data_dir / "pdtNodeInflow_unmargined.csv"))
    if pdtni_df is None:
        pdtni_df = provider.get(_provider_key(solve_data_dir / "pdtNodeInflow.csv"))
    if pdtni_df is not None:
        for row in pdtni_df.iter_rows():
            if len(row) < 4:
                continue
            c0, c1, c2 = _cell_str(row[0]), _cell_str(row[1]), _cell_str(row[2])
            if c0 and c1 and c2:
                try:
                    pdt_inflow[(c0, c1, c2)] = float(row[3])
                except (ValueError, TypeError):
                    continue

    pos_n: list[str] = []
    pos_d: list[str] = []
    pos_t: list[str] = []
    pos_v: list[str] = []
    for n in nodes:
        if n in no_inflow_nodes:
            continue
        for (d, t) in dt:
            v = pdt_inflow.get((n, d, t), 0.0)
            pos_n.append(n)
            pos_d.append(d)
            pos_t.append(t)
            pos_v.append(repr(v if v >= 0 else 0.0))
    pos_frame = _utf8_frame({
        "node": pos_n, "period": pos_d, "time": pos_t, "value": pos_v,
    })

    neg_n: list[str] = []
    neg_d: list[str] = []
    neg_t: list[str] = []
    neg_v: list[str] = []
    for n in nodes:
        for (d, t) in dt:
            if n in no_inflow_nodes:
                cell = "0.0"
            else:
                v = pdt_inflow.get((n, d, t), 0.0)
                cell = repr(v if v < 0 else 0.0)
            neg_n.append(n)
            neg_d.append(d)
            neg_t.append(t)
            neg_v.append(cell)
    neg_frame = _utf8_frame({
        "node": neg_n, "period": neg_d, "time": neg_t, "value": neg_v,
    })

    return pos_frame, neg_frame


def emit_p_positive_negative_inflow(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``p_positive_negative_inflow`` to the Provider."""
    pos, neg = _derive_positive_negative_inflow(
        input_dir, solve_data_dir, provider=provider,
    )
    _emit(provider, "solve_data/p_positive_inflow.csv", pos)
    _emit(provider, "solve_data/p_negative_inflow.csv", neg)
