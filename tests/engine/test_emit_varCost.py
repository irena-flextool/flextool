"""The ``varCost`` pair and the four ``pssdt_varCost`` filters.

The ``varCost`` pair (``pdtProcess__source__sink__dt_varCost`` basic +
``_alwaysProcess``) is not a coalesce cascade — it is a membership-gated
sum of three terms::

    v = 0.0
    if (p, src) ∈ proc_src: v += pdt_src[(p, src, d, t)]
    if (p, snk) ∈ proc_snk: v += pdt_snk[(p, snk, d, t)]
    basic:  v += pdt[(p, d, t)]                            # unconditional
    always: if (p, snk) ∈ proc_snk or (p, snk) ∈ proc_src:
                v += pdt[(p, d, t)]

The four ``pssdt_varCost_*`` filters are key-only coordinate predicates
(value ≠ 0, membership-gated) — no value column.  Synthetic providers author
non-zero ``other_operational_cost`` so every term, gate and predicate fires.
"""
from __future__ import annotations

import polars as pl

from flextool.engine.preprocess.emit._period_params import (
    _derive_pssdt_varCost_filters,
    _derive_varCost_pair,
)


def test_synthetic_varCost_pair(tmp_path):
    """A synthetic fixture exercising every term / gate path of the pair:

    * **src-only term:** ``(pA, s1, k1)`` — ``(pA, s1) ∈ proc_src`` with a
      ``pdt_src`` value; ``(pA, k1) ∉ proc_snk``; no ``pdt`` → v = src.
    * **snk-only term:** ``(pB, s2, k2)`` — ``(pB, k2) ∈ proc_snk`` with a
      ``pdt_snk`` value; ``(pB, s2) ∉ proc_src``; no ``pdt`` → v = snk.
    * **src + snk:** ``(pC, s3, k3)`` — both memberships + both values.
    * **src + snk + pdt (3-term):** ``(pD, s4, k4)`` — both memberships +
      both values + a ``pdt[(pD, d, t)]`` value (basic adds it).
    * **(p, src) ∉ proc_src ⇒ src gated OFF:** ``(pE, s5, k5)`` has a
      ``pdt_src`` value but NO ``proc_src`` arc → src term excluded.
    * **basic-vs-always pdt-gate DIVERGENCE:** ``(pF, s6, k6)`` with a
      ``pdt[(pF, d, t)]`` value where ``(pF, k6) ∉ proc_snk`` AND
      ``(pF, k6) ∉ proc_src`` → basic adds pdt, always gates it OFF → the
      two outputs differ for this cell.

    ``pss_always`` includes ``pF`` so the divergence row is in the always
    domain.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    # process_source_sink (basic domain).
    put("solve_data", "process_source_sink", pl.DataFrame({
        "process": ["pA", "pB", "pC", "pD", "pE", "pF"],
        "source": ["s1", "s2", "s3", "s4", "s5", "s6"],
        "sink": ["k1", "k2", "k3", "k4", "k5", "k6"],
    }))
    # process_source_sink_alwaysProcess: include pF so the pdt-gate
    # divergence is in the always domain (and pD for a 3-term always cell).
    put("solve_data", "process_source_sink_alwaysProcess", pl.DataFrame({
        "process": ["pD", "pF"],
        "source": ["s4", "s6"],
        "sink": ["k4", "k6"],
    }))
    # process__source membership (proc_src): pA, pC, pD have src arcs; pE
    # does NOT (src term gated OFF), pF does NOT (so the always pdt gate's
    # proc_src branch is also OFF for k6 — k6 not a source either).
    put("input", "process__source", pl.DataFrame({
        "process": ["pA", "pC", "pD"],
        "source": ["s1", "s3", "s4"],
    }))
    # process__sink membership (proc_snk): pB, pC, pD have snk arcs; pF
    # does NOT (so the always pdt gate's proc_snk branch is OFF for k6).
    put("input", "process__sink", pl.DataFrame({
        "process": ["pB", "pC", "pD"],
        "sink": ["k2", "k3", "k4"],
    }))
    # pdtProcess_source (other_operational_cost): src term values.
    put("solve_data", "pdtProcess_source", pl.DataFrame({
        "process": ["pA", "pC", "pD", "pE"],
        "source": ["s1", "s3", "s4", "s5"],
        "param": ["other_operational_cost"] * 4,
        "period": ["d1"] * 4,
        "time": ["t1"] * 4,
        "value": [3.0, 5.0, 7.0, 9.0],
    }))
    # pdtProcess_sink (other_operational_cost): snk term values.
    put("solve_data", "pdtProcess_sink", pl.DataFrame({
        "process": ["pB", "pC", "pD"],
        "sink": ["k2", "k3", "k4"],
        "param": ["other_operational_cost"] * 3,
        "period": ["d1"] * 3,
        "time": ["t1"] * 3,
        "value": [11.0, 13.0, 17.0],
    }))
    # pdtProcess (other_operational_cost): process-level pdt term values.
    # pD (3-term) and pF (basic-vs-always divergence) carry a value.
    put("solve_data", "pdtProcess", pl.DataFrame({
        "process": ["pD", "pF"],
        "param": ["other_operational_cost"] * 2,
        "period": ["d1"] * 2,
        "time": ["t1"] * 2,
        "value": [19.0, 23.0],
    }))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1"], "time": ["t1"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"

    basic, always = _derive_varCost_pair(inp, sdd, provider=provider)

    # Every term path landed where expected.
    lb = {(r[0], r[1], r[2]): r[5] for r in basic.iter_rows()}
    assert lb[("pA", "s1", "k1")] == repr(3.0), lb        # src only
    assert lb[("pB", "s2", "k2")] == repr(11.0), lb       # snk only
    assert lb[("pC", "s3", "k3")] == repr(5.0 + 13.0), lb  # src + snk
    assert lb[("pD", "s4", "k4")] == repr(7.0 + 17.0 + 19.0), lb  # 3-term
    assert lb[("pE", "s5", "k5")] == repr(0.0), lb        # src gated OFF
    assert lb[("pF", "s6", "k6")] == repr(23.0), lb       # basic adds pdt

    la = {(r[0], r[1], r[2]): r[5] for r in always.iter_rows()}
    # always: pD pdt gated ON ((pD, k4) ∈ proc_snk) → same 3-term.
    assert la[("pD", "s4", "k4")] == repr(7.0 + 17.0 + 19.0), la
    # always: pF pdt gated OFF ((pF, k6) ∉ proc_snk and ∉ proc_src) → only
    # src + snk, and pF has neither → 0.0.  This DIVERGES from basic (23.0).
    assert la[("pF", "s6", "k6")] == repr(0.0), la
    assert lb[("pF", "s6", "k6")] != la[("pF", "s6", "k6")], (
        "basic-vs-always pdt-gate divergence not exercised")


def test_synthetic_pssdt_varCost_filters(tmp_path):
    """A synthetic fixture making all four filters non-empty and exercising
    each predicate, including value==0 exclusion and membership exclusion:

    * **noEff:** ``(pN, sN, kN)`` has ``varcost ≠ 0`` → kept; a sibling
      cell with ``varcost == 0`` → excluded.
    * **eff_unit_source:** ``(pS, sS, kS)`` ∈ proc_src + ``pdt_src ≠ 0`` →
      kept; ``(pS2, sS2, kS2)`` has ``pdt_src ≠ 0`` but ∉ proc_src →
      excluded (membership gate).
    * **eff_unit_sink:** ``(pK, sK, kK)`` ∈ proc_snk + ``pdt_snk ≠ 0`` →
      kept.
    * **eff_connection:** ``(pE, sE, kE)`` has ``pdt ≠ 0`` (no membership
      gate) → kept; a cell with ``pdt == 0`` → excluded.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    # noEff domain: the varcost-predicate filter (filter 1).
    put("solve_data", "process_source_sink_noEff", pl.DataFrame({
        "process": ["pN", "pZ"],
        "source": ["sN", "sZ"],
        "sink": ["kN", "kZ"],
    }))
    # eff domain: filters 2/3/4 all read this domain.
    put("solve_data", "process_source_sink_eff", pl.DataFrame({
        "process": ["pS", "pS2", "pK", "pE", "pE0"],
        "source": ["sS", "sS2", "sK", "sE", "sE0"],
        "sink": ["kS", "kS2", "kK", "kE", "kE0"],
    }))
    # varCost values (filter 1 predicate): pN ≠ 0 kept, pZ == 0 excluded.
    put("solve_data", "pdtProcess__source__sink__dt_varCost", pl.DataFrame({
        "process": ["pN", "pZ"],
        "source": ["sN", "sZ"],
        "sink": ["kN", "kZ"],
        "period": ["d1", "d1"],
        "time": ["t1", "t1"],
        "value": [4.0, 0.0],
    }))
    # proc_src membership: pS in, pS2 NOT (excluded by membership gate).
    put("input", "process__source", pl.DataFrame({
        "process": ["pS"],
        "source": ["sS"],
    }))
    # proc_snk membership: pK in.
    put("input", "process__sink", pl.DataFrame({
        "process": ["pK"],
        "sink": ["kK"],
    }))
    # pdt_src (filter 2 value): pS ≠ 0 (kept), pS2 ≠ 0 (but ∉ proc_src).
    put("solve_data", "pdtProcess_source", pl.DataFrame({
        "process": ["pS", "pS2"],
        "source": ["sS", "sS2"],
        "param": ["other_operational_cost"] * 2,
        "period": ["d1"] * 2,
        "time": ["t1"] * 2,
        "value": [5.0, 6.0],
    }))
    # pdt_snk (filter 3 value): pK ≠ 0 (kept).
    put("solve_data", "pdtProcess_sink", pl.DataFrame({
        "process": ["pK"],
        "sink": ["kK"],
        "param": ["other_operational_cost"],
        "period": ["d1"],
        "time": ["t1"],
        "value": [8.0],
    }))
    # pdt (filter 4 value, no gate): pE ≠ 0 (kept), pE0 == 0 (excluded).
    put("solve_data", "pdtProcess", pl.DataFrame({
        "process": ["pE", "pE0"],
        "param": ["other_operational_cost"] * 2,
        "period": ["d1"] * 2,
        "time": ["t1"] * 2,
        "value": [9.0, 0.0],
    }))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1"], "time": ["t1"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"

    # Each filter is non-empty and exercises its predicate.
    no_eff, eff_src, eff_snk, eff_conn = _derive_pssdt_varCost_filters(
        inp, sdd, provider=provider)
    assert no_eff.height == 1 and no_eff.row(0)[0] == "pN", no_eff
    assert eff_src.height == 1 and eff_src.row(0)[0] == "pS", eff_src
    assert eff_snk.height == 1 and eff_snk.row(0)[0] == "pK", eff_snk
    assert eff_conn.height == 1 and eff_conn.row(0)[0] == "pE", eff_conn


def test_synthetic_varCost_branch_period_inherits_anchor(tmp_path):
    """``other_operational_cost`` keyed by the anchor period ``d1`` only must
    reach its stochastic branch period ``d1_b`` through the per-side emit
    (``pdtProcess_source`` / ``_sink``, #55) into the varCost pair and the
    ``pssdt_varCost_eff_unit_*`` domains.

    The per-side frames are produced by the per-side derive from an
    anchor-only ``pd`` (no hand-written ``d1_b`` rows), then fed to the
    varCost producers; before #55 the ``d1_b`` cells were 0 and the
    branch-period domain rows were missing.
    """
    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.engine.preprocess.emit._pdt_params import (
        derive_pdtProcess_sink,
        derive_pdtProcess_source,
    )

    provider = FlexDataProvider()

    def put(parent: str, stem: str, df: pl.DataFrame) -> None:
        provider.put(f"{parent}/{stem}", df)
        provider.put(stem, df)

    occ = "other_operational_cost"
    for side, node, value in (("source", "sA", 2.0), ("sink", "kA", 3.0)):
        put("input", f"pbt_process_{side}", pl.DataFrame(schema={
            "process": pl.Utf8, side: pl.Utf8, "param": pl.Utf8,
            "branch": pl.Utf8, "time_start": pl.Utf8, "time": pl.Utf8,
            "value": pl.Float64}))
        put("input", f"pd_process_{side}", pl.DataFrame({
            "process": ["u"], side: [node], "param": [occ], "period": ["d1"],
            "value": [value]}))
        put("input", f"pt_process_{side}", pl.DataFrame(schema={
            "process": pl.Utf8, side: pl.Utf8, "param": pl.Utf8,
            "time": pl.Utf8, "value": pl.Float64}))
        put("input", f"p_process_{side}", pl.DataFrame(schema={
            "process": pl.Utf8, side: pl.Utf8, "param": pl.Utf8,
            "value": pl.Float64}))
        put("solve_data", f"process_{side}_sourceSinkTimeParam_in_use",
            pl.DataFrame({"process": ["u"], side: [node], "param": [occ]}))
    put("solve_data", "first_timesteps", pl.DataFrame({
        "period": ["d1", "d1_b"], "time_start": ["t1", "t1"]}))
    put("solve_data", "solve_branch__time_branch", pl.DataFrame({
        "period": ["d1"], "branch": ["b1"]}))
    put("solve_data", "period__branch", pl.DataFrame({
        "period": ["d1", "d1"], "branch": ["d1", "d1_b"]}))
    put("input", "group__process", pl.DataFrame(schema={
        "group": pl.Utf8, "process": pl.Utf8}))
    put("input", "groupIncludeStochastics", pl.DataFrame(schema={
        "group": pl.Utf8}))
    put("solve_data", "steps_in_use", pl.DataFrame({
        "period": ["d1", "d1_b"], "time": ["t1", "t1"]}))

    inp = tmp_path / "input"
    sdd = tmp_path / "solve_data"
    put("solve_data", "pdtProcess_source", derive_pdtProcess_source(inp, sdd, provider=provider))
    put("solve_data", "pdtProcess_sink", derive_pdtProcess_sink(inp, sdd, provider=provider))
    put("solve_data", "pdtProcess", pl.DataFrame(schema={
        "process": pl.Utf8, "param": pl.Utf8, "period": pl.Utf8,
        "time": pl.Utf8, "value": pl.Utf8}))
    arc = {"process": ["u"], "source": ["sA"], "sink": ["kA"]}
    put("solve_data", "process_source_sink", pl.DataFrame(arc))
    put("solve_data", "process_source_sink_alwaysProcess", pl.DataFrame(arc))
    put("solve_data", "process_source_sink_noEff", pl.DataFrame(schema={
        "process": pl.Utf8, "source": pl.Utf8, "sink": pl.Utf8}))
    put("solve_data", "process_source_sink_eff", pl.DataFrame(arc))
    put("input", "process__source", pl.DataFrame({"process": ["u"], "source": ["sA"]}))
    put("input", "process__sink", pl.DataFrame({"process": ["u"], "sink": ["kA"]}))

    basic, always = _derive_varCost_pair(inp, sdd, provider=provider)
    # basic: src 2.0 (u, sA) ∈ proc_src + snk 3.0 (u, kA) ∈ proc_snk, no pdt
    # → 5.0 in d1 and, inherited, in d1_b.
    lb = {r[3]: r[5] for r in basic.iter_rows()}
    assert lb == {"d1": repr(5.0), "d1_b": repr(5.0)}, lb
    # always: same arc in the always domain, same two gated terms, pdt empty
    # → 5.0 in both periods.
    la = {r[3]: r[5] for r in always.iter_rows()}
    assert la == {"d1": repr(5.0), "d1_b": repr(5.0)}, la

    put("solve_data", "pdtProcess__source__sink__dt_varCost", basic)
    _no_eff, eff_src, eff_snk, _eff_conn = _derive_pssdt_varCost_filters(
        inp, sdd, provider=provider)
    assert set(eff_src["period"].to_list()) == {"d1", "d1_b"}, eff_src
    assert set(eff_snk["period"].to_list()) == {"d1", "d1_b"}, eff_snk


def test_value_lookup_reads_like_the_row_scan():
    """The lookup the varCost emits read their ``other_operational_cost`` rows through: the rows of the named
    parameter only; one row per key with the key's LAST value, in the order of the keys' first rows; a value that is
    not a number (text, null) drops its row; a null key cell is the key ``""``.  Rows (process, param, period, time,
    value), all text as the emit writes them:

        pA other_operational_cost p1 t1 "1.5"   -> (pA, p1, t1) 1.5, replaced below
        pA efficiency             p1 t1 "0.4"   -> other parameter: dropped
        pB other_operational_cost p1 t1 "x"     -> not a number: dropped
        pA other_operational_cost p1 t1 "2.5"   -> (pA, p1, t1) = 2.5 (last wins)
        pC other_operational_cost p1 null "3"   -> (pC, p1, "") = 3.0
    """
    from flextool.engine.preprocess.emit._period_params._entity_period import _value_lookup

    df = pl.DataFrame({
        "process": ["pA", "pA", "pB", "pA", "pC"],
        "param": ["other_operational_cost", "efficiency", "other_operational_cost", "other_operational_cost",
                  "other_operational_cost"],
        "period": ["p1"] * 5,
        "time": ["t1", "t1", "t1", "t1", None],
        "value": ["1.5", "0.4", "x", "2.5", "3"],
    })
    got = _value_lookup(df, (0, 2, 3), 4, ["process", "period", "time"], "v",
                        param=(1, "other_operational_cost"))
    assert got.schema == {"process": pl.Utf8, "period": pl.Utf8, "time": pl.Utf8, "v": pl.Float64}
    assert got.rows() == [("pA", "p1", "t1", 2.5), ("pC", "p1", "", 3.0)]
    # Non-empty keys only (the varCost frame the filters read): the null-time row goes.
    keyed = _value_lookup(df, (0, 2, 3), 4, ["process", "period", "time"], "v", nonempty_keys=True)
    assert keyed.rows() == [("pA", "p1", "t1", 2.5)]
    assert _value_lookup(None, (0,), 1, ["process"], "v").height == 0
