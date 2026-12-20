"""BlockLayout — per-solve node blocks of the group ``new_stepduration`` feature.

Loads the per-solve block frames that ``flextool/engine/preprocess/emit/_blocks.py`` emits:

* ``entity_block``           — ``(entity, block)``: each node's ``new_stepduration`` group, else ``default``
* ``block_duration``         — ``(block, step_duration)``: each block's nominal step
* ``block_step_duration``    — ``(block, period, step, step_duration)``: the default block's steps
* ``block_period_time_last`` — ``(block, period, step)``: the default block's last step of each period

The model reads the node -> group map, the group step durations and the default block's period boundaries.  The
coarse steps of a coarse node are cut from the solve's own steps by
``flextool.engine.preprocess.params._coarse.coarse_node_frames``.
Units and connections have no block: their flows and online status stay at the solve's step.

Ambiguous group memberships raise ``FlexToolConfigError``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import polars as pl

from flextool.engine.input._solve_state import FlexToolConfigError


# ---------------------------------------------------------------------------
# Public constants & schema
# ---------------------------------------------------------------------------


DEFAULT_BLOCK = "default"


# The per-solve block CSV stems written by
# ``flextool.engine.preprocess.emit._blocks.emit_block_data`` and consumed by
# :meth:`BlockLayout.load_from_solve_data` (as ``solve_data/<stem>``
# Provider keys).  Tests that build a Provider from a dumped
# ``solve_data/`` folder seed only these stems (unrelated artefacts like
# ``solve_progress.csv`` have a ragged shape the strict reader rejects).
_BLOCK_CSV_STEMS: tuple[str, ...] = (
    "entity_block",
    "block_duration",
    "block_step_duration",
    "block_period_time_last",
)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_group_membership(
    group_unit: Iterable[tuple[str, str]],
    group_connection: Iterable[tuple[str, str]],
    group_node: Iterable[tuple[str, str]],
    resolution_groups: dict[str, float],
    decomposition_groups: dict[str, str],
) -> None:
    """Reject configurations with ambiguous block / region membership.

    Mirrors ``flextool/engine/_blocks.validate_group_membership``
    1:1.  Each entity may belong to at most one resolution-group and
    at most one decomposition-group.  Reserve participants may sit in a
    resolution-group: the reserve rows stay on the solve's steps (a coarse
    process holds one reserve per coarse step, ``model/_reserve``).

    Raises:
        FlexToolConfigError: on any of the rule violations.
    """
    res_set = set(resolution_groups.keys())
    decomp_set = {g for g, m in decomposition_groups.items() if m and m != "none"}

    entity_res: dict[str, list[str]] = defaultdict(list)
    entity_decomp: dict[str, list[str]] = defaultdict(list)

    for members in (group_unit, group_connection, group_node):
        for g, e in members:
            if g in res_set:
                entity_res[e].append(g)
            if g in decomp_set:
                entity_decomp[e].append(g)

    errors: list[str] = []
    for e, gs in entity_res.items():
        if len(gs) > 1:
            errors.append(
                f"entity '{e}' is a member of multiple resolution-groups "
                f"({sorted(set(gs))}); each entity may belong to at most "
                f"one group with new_stepduration set."
            )
    for e, gs in entity_decomp.items():
        if len(gs) > 1:
            errors.append(
                f"entity '{e}' is a member of multiple decomposition-groups "
                f"({sorted(set(gs))}); each entity may belong to at most "
                f"one group with decomposition_method != 'none'."
            )

    if errors:
        raise FlexToolConfigError("; ".join(errors))


@dataclass
class BlockLayout:
    """Per-solve node block layout.

    Attributes
    ----------
    node_block : dict[str, str]
        ``node_name → block_name``.
    block_step_duration : dict[str, float]
        ``block_name → hours per step``.  ``DEFAULT_BLOCK`` always
        present.
    per_block_timeline : dict
        ``block → period → [(step, duration)]`` from ``block_step_duration_frame``.
    entity_block_frame : pl.DataFrame
        Columns ``(entity, block)``.
    block_duration_frame : pl.DataFrame
        Columns ``(block, step_duration)``.
    block_step_duration_frame : pl.DataFrame
        Columns ``(block, period, step, step_duration)``.
    block_period_time_last_frame : pl.DataFrame
        Columns ``(block, period, step)``.
    """

    # --- Internal bookkeeping --------------------------------------------
    node_block: dict[str, str] = field(default_factory=dict)
    block_step_duration: dict[str, float] = field(default_factory=dict)
    # Per-block (period → [(step, duration)]) timeline.
    per_block_timeline: dict[str, dict[str, list[tuple[str, float]]]] = field(
        default_factory=dict,
    )

    # --- Output frames ----------------------------------------------------
    entity_block_frame: pl.DataFrame = field(default_factory=pl.DataFrame)
    block_duration_frame: pl.DataFrame = field(default_factory=pl.DataFrame)
    block_step_duration_frame: pl.DataFrame = field(default_factory=pl.DataFrame)
    block_period_time_last_frame: pl.DataFrame = field(default_factory=pl.DataFrame)

    # ------------------------------------------------------------------
    # Provider load — the per-solve block frames (solve_data/ keys)
    # ------------------------------------------------------------------

    @classmethod
    def load_from_solve_data(
        cls,
        solve_data_dir,
        *,
        missing_ok: bool = True,
        provider: "object | None" = None,
    ) -> "BlockLayout":
        """Load a ``BlockLayout`` from a :class:`FlexDataProvider`.

        The per-solve block frames live in the Provider after the cascade's
        preprocessing pass (``emit._blocks.emit_block_data``).  Callers MUST pass *provider*; ``provider=None`` raises
        ``ValueError`` (this method never reads ``solve_data/`` on disk).

        Parameters
        ----------
        solve_data_dir : Path
            Retained for symmetry with the legacy signature; unused.
            The classmethod never reads disk — it is Provider-only.
        missing_ok : bool
            When True (default), missing Provider keys produce empty
            frames.  When False, raise ``KeyError`` on the first
            missing key.
        provider :
            :class:`FlexDataProvider` to serve frames from.  Required.

        Returns
        -------
        BlockLayout
            Populated layout.  ``per_block_timeline`` is reconstructed
            from ``block_step_duration_frame`` rows.
        """
        if provider is None:
            raise ValueError(
                "BlockLayout.load_from_solve_data requires a FlexDataProvider; "
                "it never reads solve_data/ on disk."
            )

        def _read(name: str, schema: dict) -> pl.DataFrame:
            stem = name.removesuffix(".csv")
            k = f"solve_data/{stem}"
            if provider.has(k):
                df = provider.get(k)
                # Coerce dtypes — Provider may carry Utf8 for
                # numeric columns when the writer's _empty_frame
                # shortcut hits.
                for col, dt in schema.items():
                    if col in df.columns and df.schema[col] != dt:
                        df = df.with_columns(
                            pl.col(col).cast(dt, strict=False),
                        )
                return df
            if missing_ok:
                return pl.DataFrame(schema=schema)
            raise KeyError(
                f"BlockLayout.load_from_solve_data: provider has no "
                f"key for '{name}' (tried 'solve_data/{stem}' and "
                f"'{stem}')."
            )

        layout = cls()
        layout.entity_block_frame = _read(
            "entity_block.csv",
            {"entity": pl.Utf8, "block": pl.Utf8},
        )
        layout.block_duration_frame = _read(
            "block_duration.csv",
            {"block": pl.Utf8, "step_duration": pl.Float64},
        )
        layout.block_step_duration_frame = _read(
            "block_step_duration.csv",
            {
                "block": pl.Utf8, "period": pl.Utf8,
                "step": pl.Utf8, "step_duration": pl.Float64,
            },
        )
        layout.block_period_time_last_frame = _read(
            "block_period_time_last.csv",
            {"block": pl.Utf8, "period": pl.Utf8, "step": pl.Utf8},
        )

        # Reconstruct internal bookkeeping dicts from frames so callers
        # can index by entity name.
        if layout.entity_block_frame.height > 0:
            layout.node_block = dict(zip(
                layout.entity_block_frame["entity"].to_list(),
                layout.entity_block_frame["block"].to_list(),
            ))
        # block_step_duration: dict[block → nominal step] from block_duration (the default block's entry is the
        # solve's step as the emitter resolved it).
        bsd = layout.block_step_duration_frame
        bd = layout.block_duration_frame
        if bd.height > 0:
            layout.block_step_duration = dict(bd.select("block", "step_duration").iter_rows())
        if bsd.height > 0:
            # per_block_timeline reconstruction.
            for row in bsd.iter_rows(named=True):
                blk = row["block"]
                period = row["period"]
                layout.per_block_timeline.setdefault(blk, {}).setdefault(
                    period, [],
                ).append((row["step"], row["step_duration"]))
        return layout

    # ------------------------------------------------------------------
    # Convenience accessors for downstream consumers
    # ------------------------------------------------------------------

    def is_empty(self) -> bool:
        """Return True if the layout carries no block data at all
        (every frame is empty).  Useful for the ``missing_ok`` branch
        of the CSV-loading bridge."""
        return (
            self.entity_block_frame.height == 0
            and self.block_step_duration_frame.height == 0
        )


__all__ = [
    "DEFAULT_BLOCK",
    "BlockLayout",
    "validate_group_membership",
]
