"""Cross-region coupling: :class:`Coupling` pairs of half-flows and their region columns, the master's
directed arcs (:class:`_ArcMaster`, :func:`_build_arcs`) and the reverse half-flow columns.

Part of :mod:`flextool.engine.solve._benders` (see the package docstring)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from polar_high import WarmProblem

from flextool.engine.solve._region_filter import HalfFlow, RegionSplit


@dataclass
class Coupling:
    """One cross-region ``(p, source, sink)`` coupling pair.

    Pairs an export half-flow with the matching import half-flow and
    carries the per-region ``v_flow`` column ids for each cell of the
    arc.  This is the SHARED decomposition substrate consumed by
    :func:`_build_arcs` (and re-exported for tests).  The dual-subgradient
    ``lam`` multipliers that the old Lagrangian scheme stored here are NOT
    part of the Benders contract and have been dropped.

    A region↔master coupling arc (master-hosted mode) is SINGLE-SIDED:
    the master side has no half-flow (the master keeps the whole original
    arc natively), so exactly one of ``export_region`` / ``import_region``
    is ``None`` (= the master) and that side's cols array is empty.
    """

    pipeline_key: tuple[str, str, str]
    export_region: str | None
    import_region: str | None
    export_cols: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    import_cols: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    # The region (and master) column family: ``v_flow``, or ``v_flow_back`` for the reverse direction of a
    # one-variable connection (half-flows with ``one_var``, item 301), whose cols are its v_flow_back columns.
    var: str = "v_flow"


def _identify_coupling_cols(
    splits: list[RegionSplit],
    warm: list[WarmProblem],
    master_endpoints: "frozenset[str] | set[str]" = frozenset(),
) -> list[Coupling]:
    """Pair :class:`HalfFlow`s on ``(p, source, sink)`` and resolve the
    ``v_flow`` column ids per region.  Used by :func:`_build_arcs` and by
    the decomposition tests directly.

    With a non-empty ``master_endpoints`` (the master-hosted nodes and the
    units the master holds whole, :func:`_region_filter.master_units`) the
    pair requirement relaxes to SINGLE-SIDED for region↔master arcs: a
    half-flow whose off-region terminal is one of them has no matching
    half-flow on the other side (the master keeps the whole original arc),
    so it yields a Coupling with the master side ``None``/empty.  With the
    default empty set the behaviour is byte-identical to the historical
    pair-only path.
    """
    region_idx = {s.region: i for i, s in enumerate(splits)}
    out = _couplings_of(splits, warm, region_idx, master_endpoints, "v_flow")
    # The reverse direction of the one-variable connections: their v_flow_back columns, paired the same way.
    return out + _couplings_of(splits, warm, region_idx, master_endpoints, "v_flow_back")


def _couplings_of(splits, warm, region_idx, master_endpoints, var: str) -> list[Coupling]:
    """The couplings of column family *var* (:func:`_identify_coupling_cols`): every half-flow for
    ``v_flow``, the ``one_var`` half-flows for ``v_flow_back``."""
    by_e: dict[tuple, tuple[str, list[HalfFlow]]] = {}
    by_i: dict[tuple, tuple[str, list[HalfFlow]]] = {}
    for s in splits:
        for hf in s.half_flows:
            if var == "v_flow_back" and not hf.one_var:
                continue
            key = (hf.original_p, hf.original_source, hf.original_sink)
            (by_e if hf.side == "export" else by_i).setdefault(
                key, (s.region, []))[1].append(hf)

    def _cols(vf, hf):
        return (vf.frame.filter(
            (pl.col("p") == hf.virtual_p)
            & (pl.col("source") == hf.virtual_arc_source)
            & (pl.col("sink") == hf.virtual_arc_sink)
        ).sort("d", "t"))["col_id"].to_numpy().astype(np.int64)

    out: list[Coupling] = []
    for key, (er, hfs_e) in by_e.items():
        if key not in by_i:
            # Single-sided EXPORT half-flow: a region node feeding a
            # master-hosted sink or a process the master holds (region↔master
            # arc).  Anything else unpaired keeps today's silent skip.
            if key[2] in master_endpoints or key[0] in master_endpoints:
                v_flow_e = warm[region_idx[er]]._p._vars[var]
                e_cols = _cols(v_flow_e, hfs_e[0])
                if e_cols.size == 0:
                    raise RuntimeError(
                        f"Benders: empty coupling columns for "
                        f"region↔master arc {key!r} (export side)."
                    )
                out.append(Coupling(
                    pipeline_key=key, export_region=er, import_region=None,
                    export_cols=e_cols, var=var,
                ))
            continue
        ir, hfs_i = by_i[key]
        v_flow_e = warm[region_idx[er]]._p._vars[var]
        v_flow_i = warm[region_idx[ir]]._p._vars[var]
        ehf, ihf = hfs_e[0], hfs_i[0]
        e_cols, i_cols = _cols(v_flow_e, ehf), _cols(v_flow_i, ihf)
        if e_cols.size == 0 or i_cols.size == 0:
            raise RuntimeError(
                f"Benders: empty coupling columns for arc {key!r} "
                f"(export={e_cols.size}, import={i_cols.size}).")
        if e_cols.size != i_cols.size:
            raise RuntimeError(
                f"Benders: pair size mismatch for {key!r}: "
                f"export={e_cols.size} vs import={i_cols.size}.")
        out.append(Coupling(
            pipeline_key=key, export_region=er, import_region=ir,
            export_cols=e_cols, import_cols=i_cols, var=var,
        ))
    # Single-sided IMPORT half-flows: a master-hosted source (or a unit
    # the master holds) feeding a region node.  Every by_i key already
    # paired above was handled in the by_e loop.
    for key, (ir, hfs_i) in by_i.items():
        if key in by_e:
            continue
        if key[1] not in master_endpoints and key[0] not in master_endpoints:
            continue
        v_flow_i = warm[region_idx[ir]]._p._vars[var]
        i_cols = _cols(v_flow_i, hfs_i[0])
        if i_cols.size == 0:
            raise RuntimeError(
                f"Benders: empty coupling columns for region↔master "
                f"arc {key!r} (import side)."
            )
        out.append(Coupling(
            pipeline_key=key, export_region=None, import_region=ir,
            import_cols=i_cols, var=var,
        ))
    return out


@dataclass
class _ArcMaster:
    """Master-side bookkeeping for one cross-region directed arc.

    For a region↔master coupling arc (master-hosted mode) exactly one of
    ``export_region`` / ``import_region`` is ``None`` — that side is the
    MASTER (no region pin columns; its pin-cols array is empty).
    """

    key: tuple  # (p, source, sink)
    conn: str  # the connection entity == key[0]
    export_region: str | None
    import_region: str | None
    # Ordered (by d,t) dim-tuples + master flow col-ids for f[arc, d, t].
    dim_tuples: list[tuple]
    f_col_ids: np.ndarray  # master f columns, aligned to dim_tuples
    # Per-region pinned-column ids (in the REGION's v_flow var), aligned to
    # dim_tuples.  Export region pins the export half-flow; import the import.
    export_pin_cols: np.ndarray
    import_pin_cols: np.ndarray
    # Column family of the region pins and of the master ``f_col_ids``: ``v_flow``, or ``v_flow_back`` for the
    # reverse direction of a one-variable connection.  Such a back arc's ``key`` is its direction of travel
    # ``(p, sink, source)`` (a one-variable connection has no arc of its own that way; it is the key a ``regular``
    # connection's reverse arc has), while ``dim_tuples`` keep the original ``(p, source, sink, d, t)``: the
    # master's v_flow_back index.
    var: str = "v_flow"
    # False for an arc of a unit the master holds whole (_region_filter.master_units): its flow is not bounded by
    # ``existing + invested`` per arc (a unit's input arc has no such bound), so the capacity clamp leaves it alone;
    # the master LP's own rows keep it feasible.
    capacity_bounded: bool = True


def _build_arcs(
    splits, warm,
    master_hosted_nodes: "frozenset[str] | set[str]" = frozenset(),
    master_units: "frozenset[str] | set[str]" = frozenset(),
) -> list[_ArcMaster]:
    """Discover the cross-region directed arcs + per-region pin columns.

    ``master_hosted_nodes`` and ``master_units`` (the units the master holds
    whole) are the master's endpoints for :func:`_identify_coupling_cols`:
    non-empty, region↔master arcs come back SINGLE-SIDED (one region side
    ``None``) and the ``(d, t)`` dim-tuples are recovered from whichever
    region side exists.  An arc of a master unit is not capacity-clamped
    (``_ArcMaster.capacity_bounded``)."""
    couplings = _identify_coupling_cols(
        splits, warm, master_endpoints=frozenset(master_hosted_nodes) | frozenset(master_units)
    )
    region_idx = {s.region: i for i, s in enumerate(splits)}
    arcs: list[_ArcMaster] = []
    for cpl in couplings:
        # Recover the (d,t) dim-tuples in the export region's column order
        # (import region's for a master→region single-sided arc — the only
        # region side that exists there).
        if cpl.export_region is not None:
            vf = warm[region_idx[cpl.export_region]]._p._vars[cpl.var]
            side_cols = cpl.export_cols
        else:
            vf = warm[region_idx[cpl.import_region]]._p._vars[cpl.var]
            side_cols = cpl.import_cols
        hf_rows = vf.frame.filter(
            pl.col("col_id").is_in(side_cols)
        ).sort("d", "t")
        # Master arc dims use the ORIGINAL (p, source, sink) triple.
        p, s, k = cpl.pipeline_key
        dim_tuples = [
            (p, s, k, r["d"], r["t"]) for r in hf_rows.iter_rows(named=True)
        ]
        arcs.append(
            _ArcMaster(
                # A back arc (v_flow_back) is keyed by its direction of travel, sink -> source.
                key=cpl.pipeline_key if cpl.var == "v_flow" else (p, k, s),
                conn=p,
                export_region=cpl.export_region,
                import_region=cpl.import_region,
                dim_tuples=dim_tuples,
                f_col_ids=np.zeros(len(dim_tuples), dtype=np.int64),  # filled by master
                export_pin_cols=cpl.export_cols.astype(np.int64),
                import_pin_cols=cpl.import_cols.astype(np.int64),
                var=cpl.var,
                capacity_bounded=p not in master_units,
            )
        )
    return arcs


def _reverse_cols(split, warm: WarmProblem) -> np.ndarray:
    """All half-flow v_flow columns in ``split`` whose virtual arc is a
    REVERSE cross-region direction (so we pin them to 0).

    Only ``v_flow`` columns: the ``v_flow_back`` columns of a one-variable connection's half-flows are pinned
    through their own couplings (:func:`_couplings_of`), never to 0 here."""
    vf = warm._p._vars["v_flow"]
    # A reverse half-flow is one whose (original_source, original_sink) is the
    # reverse of a forward coupling; but simpler: pin EVERY half-flow that is
    # not a forward-pinned one.  We compute forward virtual cols separately, so
    # here gather all half-flow virtual cols and let the caller subtract.
    cols = []
    for hf in split.half_flows:
        sub = vf.frame.filter(
            (pl.col("p") == hf.virtual_p)
            & (pl.col("source") == hf.virtual_arc_source)
            & (pl.col("sink") == hf.virtual_arc_sink)
        )
        cols.append(sub["col_id"].to_numpy().astype(np.int64))
    return np.concatenate(cols) if cols else np.zeros(0, dtype=np.int64)
