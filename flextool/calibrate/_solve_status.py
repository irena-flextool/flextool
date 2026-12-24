"""Solve-success detection for the energy-margin calibrator and the net-load iteration.

Each iteration runs a solve through the ``flextool-run`` supervisor (:mod:`flextool.calibrate._solve`) and then
reads the per-node unserved-energy slack from the produced outputs.  Before it can trust those numbers it must
answer one question: **did this solve succeed and write its results?**

The run says so itself: its run record ``_run_status.json`` in the result folder holds the run's state and the
state of its parquet (:mod:`flextool.run_record`), and the exit code follows the same verdict (0 for a run whose
solves were accepted and whose outputs were written; 3 when writing the results failed, its parquet ``partial``;
1 for a failed solve).  :func:`assess_solve` requires all three:

* exit code 0 (``None``: not given, then the record decides alone);
* a run record whose results are usable (:func:`flextool.run_record.results_usable`: state ``succeeded``, parquet
  ``written``) — a folder without a record fails, every calibrator solve writes one;
* every required output parquet present, readable and with at least one row.

This module never solves and never touches the network: it is a pure post-hoc reader of a solve's output folder.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from flextool.run_record import read_status_file, results_usable, unusable_reason

logger = logging.getLogger(__name__)

# The calibrator's load-bearing signals: per-period node up-slack (unserved
# energy) and the discounted per-entity node cost table (its 'upward slack
# penalty' category is the monetised slack).  Held as REGISTRY keys — the
# on-disk filenames are resolved through the parquet-bundle registry so a
# schema/rename breaks loudly *here* rather than silently missing a file.
# Only ``node_slack_up_d_e`` is a robust success gate: it is *dense* — one
# row per period for every balance node, emitted unconditionally
# (out_node.py, ``v.q_state_up`` clipped ≥0) — so a valid solve NEVER omits
# it, even at zero slack.  ``cost_node_discounted_d_ec`` is deliberately NOT
# a default requirement: out_costs.py skips a node cost category with an
# ``if not pieces: continue`` guard, so a legitimate solve can omit that
# table → it would cause a false FAIL.  The calibrator READS it for the
# penalty M€, but presence of the slack table is the success signal.
_DEFAULT_REQUIRED_KEYS: tuple[str, ...] = (
    "node_slack_up_d_e",
)


def _registry_filename(key: str) -> str:
    """Resolve a processed-output *key* to its on-disk parquet basename.

    Validated against
    :data:`flextool.process_outputs._output_meta.OUTPUT_TRANSFORM` — the
    single-source registry of every processed output table name (the same
    keys ``write_outputs`` uses when it writes ``<key>.parquet``).  We use
    this rather than
    :data:`flextool.engine.output._parquet_bundle.REGISTRY`, whose
    processed-output coverage is documented as REPRESENTATIVE / incomplete
    by design (``cost_node_discounted_d_ec`` is absent there).  A key not in
    the registry raises loudly here instead of silently looking for a file
    that can never exist — so a schema rename that updates ``OUTPUT_TRANSFORM``
    surfaces as a clear error at the calibrator boundary.
    """
    from flextool.process_outputs._output_meta import OUTPUT_TRANSFORM

    if key not in OUTPUT_TRANSFORM:
        raise KeyError(
            f"{key!r} is not a registered FlexTool output "
            "(flextool.process_outputs._output_meta.OUTPUT_TRANSFORM). "
            "The calibrator's required-output default is stale; update "
            "_DEFAULT_REQUIRED_KEYS or pass required_outputs explicitly."
        )
    return f"{key}.parquet"


def default_required_outputs() -> tuple[str, ...]:
    """The default required-output filenames, resolved via the registry.

    Returns the ``*.parquet`` basenames the calibrator minimally needs to
    trust a solve: the node up-slack and the discounted node-cost table.
    """
    return tuple(_registry_filename(k) for k in _DEFAULT_REQUIRED_KEYS)


def _normalise_required(
    required_outputs: Sequence[str] | None,
) -> list[str]:
    """Normalise the caller's required-output list to ``*.parquet`` basenames.

    Accepts either REGISTRY keys (e.g. ``"node_slack_up_d_e"``) or explicit
    filenames (e.g. ``"node_slack_up_d_e.parquet"``); a bare key is resolved
    through the registry, a ``*.parquet`` name is taken verbatim.  ``None``
    yields :func:`default_required_outputs`.
    """
    if required_outputs is None:
        return list(default_required_outputs())
    resolved: list[str] = []
    for item in required_outputs:
        name = str(item)
        if name.endswith(".parquet"):
            resolved.append(name)
        else:
            resolved.append(_registry_filename(name))
    return resolved


@dataclass
class OutputCheck:
    """One required output file of a solve's result folder: whether it is there and how many rows it has."""

    filename: str
    present: bool
    num_rows: int | None
    detail: str

    @property
    def ok(self) -> bool:
        """Whether this output counts toward completeness: present, a readable parquet, at least one row."""
        return self.present and (self.num_rows or 0) > 0


@dataclass
class SolveOutcome:
    """Verdict on a completed (or crashed) FlexTool solve run.

    ``succeeded``        — whether the caller may consume this run's results.
    ``reason``           — human-readable justification for the verdict.
    ``exit_code``        — the subprocess exit code, if the caller supplied it.
    ``per_solve``        — the required outputs' evidence (:class:`OutputCheck` list).
    ``outputs_complete`` — whether every required output was present and non-empty.
    """

    succeeded: bool
    reason: str
    exit_code: int | None
    per_solve: list[OutputCheck] = field(default_factory=list)
    outputs_complete: bool = False


def _parquet_num_rows(path: Path) -> int | None:
    """Row count of a parquet file via footer metadata, or ``None``.

    Reads only the parquet footer (no column data), so it is cheap even for
    large tables.  A missing/truncated/corrupt file (e.g. a partial write
    from an interrupted run) returns ``None`` — the caller treats that as an
    incomplete output, i.e. a failure signal, not a crash.
    """
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(str(path)).metadata.num_rows)
    except Exception as exc:  # noqa: BLE001 - any read error ⇒ "not usable"
        logger.debug("Could not read parquet row count for %s: %s", path, exc)
        return None


def _check_output(output_dir: Path, filename: str) -> OutputCheck:
    """Assess a single required output file inside *output_dir*."""
    path = output_dir / filename
    if not path.is_file():
        return OutputCheck(filename=filename, present=False, num_rows=None, detail="missing")
    num_rows = _parquet_num_rows(path)
    if num_rows is None:
        return OutputCheck(filename=filename, present=True, num_rows=None,
                           detail="present but unreadable/corrupt as parquet")
    if num_rows == 0:
        return OutputCheck(filename=filename, present=True, num_rows=0, detail="present but empty (0 rows)")
    return OutputCheck(filename=filename, present=True, num_rows=num_rows, detail="present, non-empty")


def assess_solve(
    output_dir: Path | str,
    *,
    exit_code: int | None = None,
    required_outputs: Sequence[str] | None = None,
) -> SolveOutcome:
    """Decide whether a FlexTool solve run succeeded and wrote usable results (see the module docstring).

    Parameters
    ----------
    output_dir:
        The run's result folder, ``<output_location>/output_parquet/<subdir>/``: its ``_run_status.json`` and
        ``*.parquet`` files.
    exit_code:
        The subprocess exit code; anything but 0 fails (3: writing the results failed).  ``None``: not supplied.
    required_outputs:
        Output keys or ``*.parquet`` filenames that must be present and non-empty.  Defaults to
        ``node_slack_up_d_e`` (:func:`default_required_outputs`).
    """
    out_dir = Path(output_dir)
    required = _normalise_required(required_outputs)
    checks = [_check_output(out_dir, fn) for fn in required]
    outputs_complete = bool(checks) and all(c.ok for c in checks)

    def failed(reason: str) -> SolveOutcome:
        return SolveOutcome(succeeded=False, reason=reason, exit_code=exit_code, per_solve=checks,
                            outputs_complete=outputs_complete)

    if exit_code not in (None, 0):
        what = "writing the results failed" if exit_code == 3 else "the run failed"
        return failed(f"exit code {exit_code}: {what} (see the run log in {out_dir}).")
    if not out_dir.is_dir():
        return failed(f"output folder {out_dir} does not exist: the solve wrote no results.")
    status = read_status_file(out_dir, strict=True)
    if status is None:
        return failed(f"no run record (_run_status.json) in {out_dir}: the run did not record its results.")
    if not results_usable(status):
        return failed(f"the run record says its results are not usable: {unusable_reason(status)}.")
    if not outputs_complete:
        detail = "; ".join(f"{c.filename}: {c.detail}" for c in checks if not c.ok)
        return failed(f"required output(s) missing or empty [{detail}].")
    return SolveOutcome(
        succeeded=True,
        reason="the run succeeded, wrote its parquet and every required output has rows.",
        exit_code=exit_code,
        per_solve=checks,
        outputs_complete=True,
    )


__all__ = [
    "OutputCheck",
    "SolveOutcome",
    "assess_solve",
    "default_required_outputs",
]
