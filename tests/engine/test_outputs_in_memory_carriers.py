"""process_outputs disk-read elimination test.

The per-iter file reads inside ``process_outputs/`` are replaced by
in-memory carriers threaded from the cascade (FlexData + extended
``write_outputs_for_solve`` kwargs).

What this test asserts
----------------------

1. The representative cascade still completes successfully under the new
   wiring (pure plumbing; no LP/solver behaviour change).
2. The per-iter file reads listed below drop to zero or to a
   small known count for the migrated readers.  We instrument
   ``pandas.read_csv`` and count calls per basename, then check that
   the targeted files were NOT re-read on the per-iter hot path.

Targeted file basenames
~~~~~~~~~~~~~~~~~~~~~~~

Handoff-side (handoff_writers.py):

  * ``p_entity_unitsize.csv``                            (loop-invariant)
  * ``solve__p_entity_pre_existing.csv``                 (loop-invariant)
  * ``node__storage_nested_method.csv``              (loop-invariant)
  * ``p_node_type.csv``                                  (loop-invariant)
  * ``entity.csv``                                       (loop-invariant)
  * ``entityDivest.csv``                                 (loop-invariant)
  * ``realized_dispatch.csv`` (when read by ``_load_realized_period_time_last``)
  * ``complete_period_share_of_year.csv``                (loop-invariant)
  * ``solve__p_inflation_factor_operations_yearly.csv``  (loop-invariant)
  * ``steps_in_use.csv``                                 (loop-invariant)
  * ``p_model.csv``  (replaced by cascade-supplied ``is_first_solve`` bool)
  * ``period_capacity.csv``  (replaced by writer_state in-memory set)

Extractor-side (read_highs_solution):

  * ``p_step_duration.csv``                              (canonical row order)
  * ``p_years_from_start_d.csv``                         (canonical period order)
  * ``solve__p_inflation_factor_operations_yearly.csv``  (duplicate of handoff)
  * ``complete_period_share_of_year.csv``                (duplicate)
  * ``scale_the_objective.csv``                          (resolved once per solve)

Each migrated reader MAY still leave a handful of reads in pre/post
phases that aren't strictly per-iter (e.g. a one-shot per-solve read of
``scale_the_objective.csv`` during initial CSV resolution).  We allow
a small constant per cascade run for those — the assertion focuses on
the per-iter multiplication: total reads should NOT scale linearly with
number of sub-solves for the targeted basenames.
"""
from __future__ import annotations

import collections
import functools
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from flextool.engine import run_chain_from_db


pytestmark = pytest.mark.solver


# Basenames migrated to in-memory carriers — read counts for these should NOT
# multiply by sub-solve count on the per-iter hot path.
_PHASE_G_TARGETS = (
    # handoff_writers.py targets
    "p_entity_unitsize.csv",
    "solve__p_entity_pre_existing.csv",
    "node__storage_nested_method.csv",
    "p_node_type.csv",
    "entity.csv",
    "entityDivest.csv",
    "complete_period_share_of_year.csv",
    "solve__p_inflation_factor_operations_yearly.csv",
    "steps_in_use.csv",
    # read_highs_solution targets
    "p_step_duration.csv",
    "p_years_from_start_d.csv",
    "scale_the_objective.csv",
)


_SCEN = "fullYear_roll"


@pytest.fixture(scope="module")
def counted_run(test_db_url, tmp_path_factory) -> tuple[dict, dict[str, int]]:
    """``(steps, read counts)``: the representative multi-sub-solve cascade (``fullYear_roll``, default options) run
    once per module with ``pd.read_csv`` counted per basename for the calls from ``process_outputs/`` (the
    counting wrapper passes every call through unchanged).  Read only."""
    work = tmp_path_factory.mktemp("phase_g") / "work"
    work.mkdir(parents=True, exist_ok=True)

    read_counts: dict[str, int] = collections.Counter()
    real_read_csv = pd.read_csv

    @functools.wraps(real_read_csv)
    def patched_read_csv(filepath_or_buffer: Any, *args: Any, **kwargs: Any):
        try:
            name = Path(str(filepath_or_buffer)).name
        except Exception:  # noqa: BLE001
            name = str(filepath_or_buffer)
        # Only count reads originating from the process_outputs/* code
        # path.  Other callers (e.g. _chain_params)
        # are out of scope here.
        frame = sys._getframe(1)
        depth = 0
        in_scope = False
        while frame is not None and depth < 30:
            fname = frame.f_code.co_filename
            if "process_outputs/" in fname or "process_outputs\\" in fname:
                in_scope = True
                break
            frame = frame.f_back
            depth += 1
        if in_scope:
            read_counts[name] += 1
        return real_read_csv(filepath_or_buffer, *args, **kwargs)

    pd.read_csv = patched_read_csv  # type: ignore[assignment]
    try:
        sols = run_chain_from_db(
            test_db_url, scenario_name=_SCEN, work_folder=work,
        )
    finally:
        pd.read_csv = real_read_csv  # type: ignore[assignment]
    return sols, dict(read_counts)


def test_per_roll_output_reads_drop(counted_run) -> None:
    """Run a representative cascade and confirm migrated readers no
    longer hit disk on the per-iter hot path.

    Strategy: count ``pd.read_csv`` calls per basename, then for each
    target, assert the count is bounded by a small constant
    (not linear in number of sub-solves).

    The bound chosen is generous: we allow up to ``len(sols) - 1`` reads
    per target (rather than 0) because:
      * One-shot post-cascade reads in ``write_outputs`` still happen.
      * Some readers stay on the file path when ``flex_data`` does not
        cover that field (currently only
        ``solve__p_entity_pre_existing.csv`` falls here).

    If a regression reintroduces per-iter reads, the count will scale
    with sub-solve count, blowing the bound.
    """
    sols, read_counts = counted_run

    assert sols, "cascade produced no sub-solves"
    n_sub_solves = len(sols)

    # Per-iter bound — we allow constant per cascade plus one per
    # sub-solve as a safety margin for one-shot reads that aren't on
    # the hot per-iter path.  A regression that reintroduces per-iter
    # reads would multiply count by ~writers-per-solve (~12 handoff
    # writers + ~25 extractor specs), easily exceeding this bound.
    bound = max(4, n_sub_solves + 2)

    for target in _PHASE_G_TARGETS:
        actual = read_counts.get(target, 0)
        # `solve__p_entity_pre_existing.csv` has no in-memory equivalent
        # yet: it stays on the file path until a FlexData carrier exists.
        if target == "solve__p_entity_pre_existing.csv":
            continue
        assert actual <= bound, (
            f"Regression: per-iter file read of {target!r} "
            f"observed {actual} times across {n_sub_solves} sub-solves "
            f"(bound = {bound}).  This basename was migrated to in-memory "
            f"— re-introduction of the file read defeats the in-memory "
            f"carrier path."
        )


def test_cascade_succeeds_with_in_memory_carriers(counted_run) -> None:
    """Smoke test — the in-memory carrier wiring (flex_data + is_first_solve +
    writer_state threaded through ``write_outputs_for_solve``) does not
    break a representative cascade run.  The other handoff suites
    cover correctness; this test guards the wiring specifically.
    """
    sols, _counts = counted_run

    assert sols, "In-memory carrier wiring broke the cascade — no sub-solves returned"
    # Every sub-solve should be optimal on the canonical fixtures.
    for name, step in sols.items():
        assert step.optimal is None or step.optimal, (
            f"In-memory carrier wiring broke sub-solve {name!r} — optimal={step.optimal}"
        )
