"""The ``nodeGroupDispatch`` sets: the processes fully inside a group and the twelve dispatch sets."""
from __future__ import annotations

from pathlib import Path

import polars as pl
from flextool.engine.preprocess._provider_io import (
    _emit,
)
from flextool.engine.preprocess.emit._arc_unions._common import (
    _read_n_col_csv,
    _read_n_col_rows,
    _read_pairs_csv,
    _read_singles_csv,
    _read_singles_list,
    _rows_to_frame,
    _rows_to_frame_2,
)


# ---- write_node_group_dispatch_process_fully_inside (mod L1789-1794) ------

def derive_node_group_dispatch_process_fully_inside(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> pl.DataFrame:
    """For each ``g ∈ nodeGroupDispatch`` × ``p ∈ process``, include if
    BOTH some source and some sink of ``p`` are in ``group__node[g]``
    AND ``p`` is not a self-loop (no ``(p, n, n)`` in ``process_source_sink``).
    """
    ngd = _read_singles_list(
        input_dir / "nodeGroupDispatch.csv", provider=provider,
    )
    procs = _read_singles_list(
        input_dir / "process.csv", provider=provider,
    )
    process_source_pairs = _read_n_col_rows(
        input_dir / "process__source.csv", ["process", "source"],
        provider=provider,
    )
    process_sink_pairs = _read_n_col_rows(
        input_dir / "process__sink.csv", ["process", "sink"],
        provider=provider,
    )
    gn = _read_n_col_rows(
        input_dir / "group__node.csv", ["group", "node"], provider=provider,
    )
    triples = _read_n_col_rows(
        solve_data_dir / "process_source_sink.csv",
        ["process", "source", "sink"],
        provider=provider,
    )

    nodes_in_g: dict[str, set[str]] = {}
    for g, n in gn:
        nodes_in_g.setdefault(g, set()).add(n)
    sources_of_p: dict[str, set[str]] = {}
    for p, src in process_source_pairs:
        sources_of_p.setdefault(p, set()).add(src)
    sinks_of_p: dict[str, set[str]] = {}
    for p, snk in process_sink_pairs:
        sinks_of_p.setdefault(p, set()).add(snk)
    self_loop_processes = frozenset(
        p for p, src, snk in triples if src == snk
    )

    rows: list[tuple[str, str]] = []
    for g in ngd:
        gnodes = nodes_in_g.get(g, set())
        if not gnodes:
            continue
        for p in procs:
            if p in self_loop_processes:
                continue
            srcs = sources_of_p.get(p, set())
            snks = sinks_of_p.get(p, set())
            if (srcs & gnodes) and (snks & gnodes):
                rows.append((g, p))
    return _rows_to_frame_2(rows, ("group", "process"))


def emit_node_group_dispatch_process_fully_inside(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``node_group_dispatch_process_fully_inside`` to the Provider."""
    _emit(provider, "solve_data/nodeGroupDispatch__process_fully_inside.csv",
          derive_node_group_dispatch_process_fully_inside(
              input_dir, solve_data_dir, provider=provider,
          ))


# ---- write_node_group_dispatch_sets (mod L1596-1657) ----------------------


def _compute_node_group_dispatch_sets(
    input_dir: Path, solve_data_dir: Path,
    *,
    provider: "object | None" = None,
) -> dict[str, tuple[tuple[str, ...], list[tuple[str, ...]]]]:
    """One shared scan; returns ``{filename → (header, rows)}`` for the
    12 nodeGroupDispatch CSVs.
    """
    ngd = _read_singles_csv(
        input_dir / "nodeGroupDispatch.csv", provider=provider,
    )
    fag = frozenset(_read_singles_csv(
        input_dir / "flowAggregator.csv", provider=provider,
    ))
    p_unit = frozenset(_read_singles_csv(
        input_dir / "process_unit.csv", provider=provider,
    ))
    p_conn = frozenset(_read_singles_csv(
        input_dir / "process_connection.csv", provider=provider,
    ))

    g_nodes_acc: dict[str, dict[str, None]] = {}
    for g, n in _read_pairs_csv(
        input_dir / "group__node.csv", provider=provider,
    ):
        g_nodes_acc.setdefault(g, {})[n] = None
    g_nodes: dict[str, frozenset[str]] = {
        g: frozenset(d.keys()) for g, d in g_nodes_acc.items()
    }

    # flowGroup_process_node restricted to flowAggregator groups: (p, n) → [ga, ...]
    pn_to_aggregators: dict[tuple[str, str], list[str]] = {}
    for g, p, n in _read_n_col_csv(
        input_dir / "flowGroup__process__node.csv", 3, provider=provider,
    ):
        if g in fag:
            pn_to_aggregators.setdefault((p, n), []).append(g)

    pss_always = _read_n_col_csv(
        solve_data_dir / "process_source_sink_alwaysProcess.csv", 3,
        provider=provider,
    )
    fully_inside = frozenset(_read_pairs_csv(
        solve_data_dir / "nodeGroupDispatch__process_fully_inside.csv",
        provider=provider,
    ))

    def _emit_4tuple(*, kind: frozenset[str], side: str,
                     not_aggregated: bool) -> list[tuple[str, ...]]:
        out: list[tuple[str, ...]] = []
        for g in ngd:
            gnodes = g_nodes.get(g, frozenset())
            if not gnodes:
                continue
            for p, src, sink in pss_always:
                if p not in kind:
                    continue
                if (g, p) in fully_inside:
                    continue
                n = sink if side == "sink" else src
                if n not in gnodes:
                    continue
                if not_aggregated and (p, n) in pn_to_aggregators:
                    continue
                out.append((g, p, src, sink))
        return out

    def _emit_5tuple(*, kind: frozenset[str], side: str
                     ) -> list[tuple[str, ...]]:
        out: list[tuple[str, ...]] = []
        for g in ngd:
            gnodes = g_nodes.get(g, frozenset())
            if not gnodes:
                continue
            for p, src, sink in pss_always:
                if p not in kind:
                    continue
                if (g, p) in fully_inside:
                    continue
                n = sink if side == "sink" else src
                if n not in gnodes:
                    continue
                for ga in pn_to_aggregators.get((p, n), ()):
                    out.append((g, ga, p, src, sink))
        return out

    rows1 = _emit_4tuple(kind=p_unit, side="sink", not_aggregated=True)
    rows2 = _emit_4tuple(kind=p_unit, side="source", not_aggregated=True)
    rows3 = _emit_5tuple(kind=p_unit, side="sink")
    rows4 = _emit_5tuple(kind=p_unit, side="source")
    rows5 = _emit_4tuple(kind=p_conn, side="source", not_aggregated=True)
    rows6 = _emit_4tuple(kind=p_conn, side="sink", not_aggregated=True)
    rows8 = _emit_5tuple(kind=p_conn, side="sink")
    rows9 = _emit_5tuple(kind=p_conn, side="source")

    # Set 7 — projection of 5 ∪ 6 to (g, connection).
    seen7: dict[tuple[str, str], None] = {}
    for g, p, _, _ in rows5:
        seen7.setdefault((g, p), None)
    for g, p, _, _ in rows6:
        seen7.setdefault((g, p), None)
    # Set 10 — projection of 8 ∪ 9 to (g, ga).
    seen10: dict[tuple[str, str], None] = {}
    for g, ga, _, _, _ in rows8:
        seen10.setdefault((g, ga), None)
    for g, ga, _, _, _ in rows9:
        seen10.setdefault((g, ga), None)
    # Set 11 — projection of rows3 to (g, ga).
    seen11: dict[tuple[str, str], None] = {}
    for g, ga, _, _, _ in rows3:
        seen11.setdefault((g, ga), None)
    # Set 12 — projection of rows4 to (g, ga).
    seen12: dict[tuple[str, str], None] = {}
    for g, ga, _, _, _ in rows4:
        seen12.setdefault((g, ga), None)

    return {
        "nodeGroupDispatch__process__unit__to_node_Not_in_aggregate.csv": (
            ("group", "process", "unit", "node"), rows1,
        ),
        "nodeGroupDispatch__process__node__to_unit_Not_in_aggregate.csv": (
            ("group", "process", "node", "unit"), rows2,
        ),
        "nodeGroupDispatch__group_aggregate__process__unit__to_node.csv": (
            ("group", "group_aggregate", "unit", "source", "sink"), rows3,
        ),
        "nodeGroupDispatch__group_aggregate__process__node__to_unit.csv": (
            ("group", "group_aggregate", "unit", "source", "sink"), rows4,
        ),
        "nodeGroupDispatch__process__node__to_connection_Not_in_aggregate.csv": (
            ("group", "process", "node", "connection"), rows5,
        ),
        "nodeGroupDispatch__process__connection__to_node_Not_in_aggregate.csv": (
            ("group", "process", "connection", "node"), rows6,
        ),
        "nodeGroupDispatch__connection_Not_in_aggregate.csv": (
            ("group", "connection"), list(seen7.keys()),
        ),
        "nodeGroupDispatch__group_aggregate__process__connection__to_node.csv": (
            ("group", "group_aggregate", "connection", "source", "sink"), rows8,
        ),
        "nodeGroupDispatch__group_aggregate__process__node__to_connection.csv": (
            ("group", "group_aggregate", "connection", "source", "sink"), rows9,
        ),
        "nodeGroupDispatch__group_aggregate_Connection.csv": (
            ("group", "group_aggregate"), list(seen10.keys()),
        ),
        "nodeGroupDispatch__group_aggregate_Unit_to_group.csv": (
            ("group", "group_aggregate"), list(seen11.keys()),
        ),
        "nodeGroupDispatch__group_aggregate_Group_to_unit.csv": (
            ("group", "group_aggregate"), list(seen12.keys()),
        ),
    }


def emit_node_group_dispatch_sets(
    input_dir: Path, solve_data_dir: Path,
    *, provider,
) -> None:
    """Emit ``node_group_dispatch_sets`` to the Provider."""
    by_file = _compute_node_group_dispatch_sets(
        input_dir, solve_data_dir, provider=provider,
    )
    for fname, (header, rows) in by_file.items():
        _emit(provider, f"solve_data/{fname}", _rows_to_frame(rows, header))
