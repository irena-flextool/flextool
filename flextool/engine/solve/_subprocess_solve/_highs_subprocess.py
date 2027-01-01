"""The HiGHS ``--save-memory`` path: the warm-start first-transfer A/B gate and its cold probe, the HiGHS
option files of the child, the style=0 ``.sol`` reader and the child's status files, the basis cache
folder and :func:`_solve_highs_subprocess`.

Part of :mod:`flextool.engine.solve._subprocess_solve` (see the package docstring)."""
from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, NamedTuple

import numpy as np

from flextool._child_python import child_env, python_module_argv
from flextool.engine.solve._acceptance import LIMIT_SHIM_STATUSES
from flextool.engine.solve._subprocess_solve._common import (
    SolveOutcomeError,
    SubprocessSolutionMismatch,
    _check_command_lines,
    _col_names_from_vars,
    _remove_old_results,
    _SolHighsShim,
)

if TYPE_CHECKING:
    from polar_high import Problem, Solution

    from flextool.run_options import RunOptions


# Warm-start first-transfer A/B margin.  A supplied basis disables HiGHS'
# presolve, so a *far* / stale seed can make the warm solve SLOWER than a
# cold (presolve-on) solve (Landmine B).  On a family's first warm
# transfer we time a cold reference run and only keep injecting the basis
# when the warm run's wall time is within ``(1 + _WARM_AB_MARGIN)`` of the
# cold time; otherwise the fingerprint is marked ``.nowarm`` and future
# solves go cold.  Env-tunable; a NEGATIVE value forces a regression
# verdict (used by tests to exercise the disable path deterministically).
_WARM_AB_MARGIN = float(os.environ.get("FLEXTOOL_WARM_AB_MARGIN", "0.10"))


def _warm_ab_margin() -> float:
    """Effective A/B margin, re-read from the environment at decision time.

    Falls back to the import-time :data:`_WARM_AB_MARGIN` default when the
    env var is unset or unparseable.  Read at runtime (not once at import)
    so ``FLEXTOOL_WARM_AB_MARGIN`` stays tunable within a live process —
    the gate fires at most once per fingerprint, so the cost is trivial.
    """
    try:
        return float(
            os.environ.get("FLEXTOOL_WARM_AB_MARGIN", str(_WARM_AB_MARGIN))
        )
    except (TypeError, ValueError):
        return _WARM_AB_MARGIN


def _touch_marker(path: Path, logger: logging.Logger | None) -> None:
    """Best-effort create an empty warm-start decision marker file.

    Markers (``<fp>.nowarm`` / ``<fp>.abtested``) live in the persistent
    basis cache dir and record the first-transfer A/B verdict.  A write
    failure is logged and non-fatal — the gate degrades to re-probing on
    the next solve, never breaking the solve itself.
    """
    try:
        path.write_text("", encoding="utf-8")
    except OSError as exc:
        if logger is not None:
            logger.warning(
                "save_memory: warm-start marker write failed for %s (%s)",
                path, exc,
            )


def _run_cold_probe(
    *,
    mps_path: Path,
    options_json: Path,
    probe_sol: Path,
    probe_stats: Path,
    logger: logging.Logger | None,
    threads: int | None = None,
) -> tuple[float | None, bool]:
    """Spawn a throwaway COLD child solve purely to measure its wall time.

    Used by the first-transfer A/B gate (see :data:`_WARM_AB_MARGIN`).
    The child runs with the SAME ``--mps`` / ``--options-json`` but a throwaway
    ``--solution`` and ``--stats`` and NO ``--warm-basis`` — a pure cold
    reference solve.  Its solution is discarded; only ``run_time`` matters.

    Returns ``(run_time, ended)``: the cold ``run_time`` in seconds, or
    ``None`` when the probe could not run or produced no usable time; and
    whether the probe child ran to its end.  A probe that could not be
    started (including a stale result file that cannot be removed), was
    stopped by a signal, ended with any exit code other than 0 or 1, or
    ended with exit code 1 without writing its stats (an exception in the
    child, or a Windows ``taskkill /F``) is not a measurement: the caller
    records no verdict, so the family is probed again.  The probe's own files are removed first, so an earlier run's
    stats in the persistent work folder are never read as this probe's.
    Fully defensive — never raises.
    """
    try:
        _remove_old_results([probe_sol, probe_stats])
        probe_cmd = [
            *python_module_argv("flextool.cli.cmd_solve_mps"),
            "--mps", str(mps_path),
            "--solution", str(probe_sol),
            "--options-json", str(options_json),
            "--stats", str(probe_stats),
        ]
        if threads is not None:
            probe_cmd += ["--threads", str(threads)]
        cp = subprocess.run(probe_cmd, env=child_env())
        if cp.returncode not in (0, 1):
            if logger is not None:
                logger.warning(
                    "save_memory: the cold A/B probe %s",
                    _describe_child_exit(cp.returncode),
                )
            return None, False
        if not probe_stats.exists():
            # ``cmd_solve_mps`` writes the stats at the end of every normal run (exit 0 or 1).  Exit 1 without
            # them is an uncaught exception in the child or, on Windows, a ``taskkill /F`` / Task Manager
            # stop: not a measurement, so no verdict.
            if cp.returncode == 1:
                if logger is not None:
                    logger.warning(
                        "save_memory: the cold A/B probe ended without writing its stats "
                        "(it crashed or was stopped; exit code 1)"
                    )
                return None, False
            return None, True
        pstats = json.loads(probe_stats.read_text(encoding="utf-8"))
        rt = pstats.get("run_time")
        if rt is None:
            return None, True
        return float(rt), True
    except Exception as exc:  # noqa: BLE001 - probe is measurement-only
        if logger is not None:
            logger.warning("save_memory: the cold A/B probe could not run (%s)", exc)
        return None, False


def _describe_child_exit(returncode: int) -> str:
    """How a child process ended, for an error message: the signal that stopped it
    (POSIX: a negative exit code), a Windows status code in hex, else the exit code."""
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        hint = " (often the out-of-memory killer)" if name == "SIGKILL" else ""
        return f"was stopped by {name}{hint}"
    if returncode > 0xFFFF:
        # A Windows status such as 0xC0000005 (access violation) or 0xC0000409 (abort).  Windows has no
        # out-of-memory killer: a child out of memory ends with 0xC0000017 (STATUS_NO_MEMORY) or exit 1.
        hint = " (out of memory)" if returncode == 0xC0000017 else ""
        return f"failed with exit code 0x{returncode:08X}{hint}"
    return f"failed with exit code {returncode}"


# ---------------------------------------------------------------------------
# HiGHS .opt formatting / .sol parsing helpers (existing)
# ---------------------------------------------------------------------------


def _format_opt_value(v: object) -> str:
    """Render *v* in HiGHS .opt file syntax (``key=value`` per line)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _highs_option_pairs(options: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """The ``--save-memory`` HiGHS options as ``(name, value text)`` pairs in order (:func:`_format_opt_value`)."""
    return [(str(k), _format_opt_value(v)) for k, v in (options or {}).items()]


def _write_highs_option_files(pairs: list[tuple[str, str]], opts_path: Path, json_path: Path) -> None:
    """Write the HiGHS option *pairs* for the ``--save-memory`` child: ``<solve>.options.json`` (``[[name, text],
    ...]``, what the child applies, ``--options-json``) and ``<solve>.opt`` (``key=value`` lines: the record, and
    ``--options`` for a replay by hand)."""
    lines = [f"{k}={v}" for k, v in pairs]
    _check_command_lines("highs", "option-file line", lines, len(pairs))
    with open(opts_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(f"{line}\n")
    json_path.write_text(json.dumps([[k, v] for k, v in pairs]), encoding="utf-8")


def _read_objective_from_sol(sol_path: Path) -> float:
    """Parse the ``Objective <value>`` line from a HiGHS style=0 sol file.

    ``highspy.Highs.getObjectiveValue()`` only reflects the most recent
    ``run()`` and is zero after a bare ``readModel + readSolution``, so
    we read the value the subprocess wrote directly.  Returns ``0.0``
    when the line is absent (caller should treat as non-optimal).
    """
    try:
        with open(sol_path, encoding="utf-8") as f:
            for line in f:
                if line.startswith("Objective "):
                    return float(line.split(None, 1)[1])
    except (OSError, ValueError):
        pass
    return 0.0


def _parse_highs_sol(
    sol_path: Path,
    n_cols: int,
    n_rows: int,
    *,
    require_primal: bool,
    facts: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse a HiGHS style=0 ``.sol`` of a generic-name MPS into dense arrays.

    The MPS was written by ``Problem.write_mps(emit_names=False)``, so
    column ``col_id=j`` is ``C{j+1:07d}`` and constraint row ``i`` is
    ``R{i+2:07d}``.  Returns ``(col_value, col_dual, row_dual)`` indexed by
    ``col_id`` / constraint row id — the same dense layout an in-process
    solve gives.  The real names are not in the file; the caller takes them
    from the Problem.

    Every name in the file is checked against the generic name expected at
    its position, and each section must hold exactly *n_cols* columns /
    *n_rows* rows.  Any difference raises :class:`SubprocessSolutionMismatch`
    (a column the reader dropped or moved would otherwise shift every later
    value onto the wrong variable).  A section HiGHS writes as ``None`` (no
    primal / dual solution, e.g. an infeasible or interrupted solve) leaves
    zeros; with *require_primal* (the child reported an optimal solve) a
    missing primal section raises instead.

    The HiGHS style=0 file format (see ``Highs::writeSolution``)::

        Model status
        <status>

        # Primal solution values
        Feasible | Infeasible | None
        Objective <value>
        # Columns <N>
        <name> <value>
        ...
        # Rows <M>
        <name> <value>
        ...

        # Dual solution values
        Feasible | Infeasible | None
        # Columns <N>
        <name> <dual>
        ...
        # Rows <M>
        <name> <dual>
        ...

        # Basis
        HiGHS_basis_file v2
        Valid | None          (into *facts* ``basis_valid`` when *facts* is given; the rest is ignored)

    *facts* also gets ``dual_valid``: whether the file has dual values.
    """
    col_value = np.zeros(n_cols, dtype=np.float64)
    col_dual = np.zeros(n_cols, dtype=np.float64)
    row_dual = np.zeros(n_rows, dtype=np.float64)
    row_value = np.zeros(n_rows, dtype=np.float64)  # parsed, checked, discarded
    targets = {
        ("primal", "col"): col_value,
        ("primal", "row"): row_value,
        ("dual", "col"): col_dual,
        ("dual", "row"): row_dual,
    }

    def _mismatch(detail: str) -> SubprocessSolutionMismatch:
        return SubprocessSolutionMismatch(
            f"HiGHS solution file {sol_path} does not match the LP written "
            f"for it ({n_cols} columns, {n_rows} rows): {detail}. The values "
            "cannot be mapped back to the model's variables safely, so the "
            "solve is stopped."
        )

    section: str | None = None
    bucket: str | None = None
    arr: np.ndarray | None = None
    pos = 0
    counts: dict[tuple[str, str], int] = {}

    def _close_bucket() -> None:
        if section is not None and bucket is not None:
            want = n_cols if bucket == "col" else n_rows
            if pos != want:
                raise _mismatch(
                    f"the {section} {bucket} section has {pos} entries, "
                    f"expected {want}"
                )
            counts[(section, bucket)] = pos

    with open(sol_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith(("# Primal solution", "# Dual solution", "# Basis")):
                    _close_bucket()
                    bucket, arr = None, None
                    if line.startswith("# Basis"):
                        section = None
                        if facts is not None:
                            # ``HiGHS_basis_file v2`` then ``Valid`` or ``None`` (no basis: an interior point
                            # without crossover).
                            status = [s for s in (fh.readline().strip(), fh.readline().strip()) if s]
                            facts["basis_valid"] = (status[-1] == "Valid") if status else None
                        break
                    section = "primal" if line.startswith("# Primal") else "dual"
                    continue
                if line.startswith(("# Columns", "# Rows")) and section is not None:
                    _close_bucket()
                    bucket = "col" if line.startswith("# Columns") else "row"
                    pos = 0
                    arr = targets[(section, bucket)]
                    want = n_cols if bucket == "col" else n_rows
                    try:
                        declared = int(line.split()[2])
                    except (IndexError, ValueError):
                        declared = None
                    if declared != want:
                        raise _mismatch(
                            f"the {section} {bucket} section declares "
                            f"{line.split(None, 2)[-1]!r} entries, expected {want}"
                        )
                    continue
                continue
            if arr is None:
                # Status / ``Objective`` / ``Feasible`` / ``None`` lines.
                continue
            sp = line.split()
            if len(sp) != 2:
                raise _mismatch(f"unreadable line {line!r}")
            name, val_s = sp
            if bucket == "col":
                expected = f"C{pos + 1:07d}"
            else:
                expected = f"R{pos + 2:07d}"
            if name != expected:
                raise _mismatch(
                    f"{section} {bucket} entry {pos} is named {name!r}, "
                    f"expected {expected!r}"
                )
            if pos >= arr.shape[0]:
                raise _mismatch(f"more {section} {bucket} entries than expected")
            try:
                arr[pos] = float(val_s)
            except ValueError as exc:
                raise _mismatch(f"unreadable value in line {line!r}") from exc
            pos += 1
    _close_bucket()
    # HiGHS writes a section's column and row values together; one without
    # the other means a truncated file.
    for sec in ("primal", "dual"):
        has_col = (sec, "col") in counts
        has_row = (sec, "row") in counts
        if has_col != has_row:
            raise _mismatch(
                f"the {sec} section has only its "
                f"{'column' if has_col else 'row'} values"
            )
    if facts is not None:
        facts["dual_valid"] = ("dual", "col") in counts
    if require_primal and ("primal", "col") not in counts:
        raise _mismatch("the solve reported optimal but the file has no primal values")
    return col_value, col_dual, row_dual


#: The model-status line of a HiGHS style=0 solution file (HiGHS 1.15, ``Highs.modelStatusToString``) of a solve that
#: did not end optimal, as FlexTool's status names (``_acceptance._SHIM_MODEL_STATUS`` maps each to its HiGHS model
#: status).  ``Solution limit reached`` is HiGHS's one status for its node, leaf, stall-node and improving-solution
#: limits.
_HIGHS_SOL_STATUSES = {
    "Time limit reached": "TIME_LIMIT",
    "Solution limit reached": "SOLUTION_LIMIT",
    "Iteration limit reached": "ITERATION_LIMIT",
    "Target for objective reached": "OBJECTIVE_TARGET",
    "Bound on objective reached": "OBJECTIVE_BOUND",
    "Memory limit reached": "MEM_LIMIT",
    "Infeasible": "INFEASIBLE",
    "Unbounded": "UNBOUNDED",
    "Primal infeasible or unbounded": "INF_OR_UNBD",
    "Interrupted by user": "INTERRUPTED",
    "Interrupted by HiGHS": "HIGHS_INTERRUPT",
    "Unknown": "UNKNOWN",
    "Not Set": "NOT_SET",
    "Load error": "LOAD_ERROR",
    "Model error": "MODEL_ERROR",
    "Presolve error": "PRESOLVE_ERROR",
    "Solve error": "SOLVE_ERROR",
    "Postsolve error": "POSTSOLVE_ERROR",
    "Empty": "MODEL_EMPTY",
}


def _highs_sol_status(sol_path: Path) -> tuple[str, bool]:
    """How a non-optimal HiGHS child solve ended, from its style=0 solution file: the status
    (:data:`_HIGHS_SOL_STATUSES`, else ``OTHER``) and whether the file's primal is ``Feasible``.  Reads the
    file's first lines only."""
    try:
        with open(sol_path, encoding="utf-8") as fh:
            head = [fh.readline().strip() for _ in range(6)]
    except OSError:
        return "OTHER", False
    model_status = head[1] if len(head) > 1 and head[0] == "Model status" else ""
    primal_status = next(
        (head[i + 1] for i, line in enumerate(head[:-1]) if line == "# Primal solution values"), "",
    )
    return _HIGHS_SOL_STATUSES.get(model_status, "OTHER"), primal_status == "Feasible"


def _highs_sol_is_optimal(sol_path: Path) -> bool:
    """Whether the solve of a style=0 solution file ended optimal, from its second line."""
    with open(sol_path, encoding="utf-8") as fh:
        return [fh.readline().strip() for _ in range(2)] == ["Model status", "Optimal"]


def _read_highs_mip_gap(gap_path: Path) -> float | None:
    """The relative MIP gap the HiGHS child wrote (``--mip-gap``), else ``None`` when the file is missing or
    unreadable.  A non-finite value (an LP, or no incumbent) is returned as is; the acceptance check treats it
    as "no gap"."""
    try:
        return float(gap_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _read_highs_primal_feasible(path: Path) -> bool | None:
    """The HiGHS child's primal-feasibility verdict in the user-scaled problem it solved (``--primal-feasible``),
    else ``None`` when the child wrote none (no user scaling, not a limit stop, or the best-effort write
    failed)."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return {"1": True, "0": False}.get(text)


def _read_highs_diagnostics(path: Path, obj_offset: float) -> "tuple[Any, float] | None":
    """The ``SolveDiagnostics`` and the primal feasibility tolerance of a HiGHS child solve that ended ``Unknown``
    (``cmd_solve_mps --diagnostics``), else ``None`` when the child wrote none or the file is not readable.  The
    objective gets the MPS's objective constant back, as the in-process diagnostics have it."""
    import math

    import highspy
    from polar_high.engine import SolveDiagnostics

    try:
        facts = json.loads(path.read_text(encoding="utf-8"))
        status = getattr(highspy.HighsModelStatus, facts["model_status_name"])
        diag = SolveDiagnostics(
            model_status=status,
            model_status_name=facts["model_status_name"],
            primal_feasible=bool(facts["primal_feasible"]),
            dual_feasible=bool(facts["dual_feasible"]),
            num_primal_infeasibilities=int(facts["num_primal_infeasibilities"]),
            num_dual_infeasibilities=int(facts["num_dual_infeasibilities"]),
            max_primal_infeasibility=float(facts["max_primal_infeasibility"]),
            max_relative_primal_infeasibility=float(facts["max_relative_primal_infeasibility"]),
            max_dual_infeasibility=float(facts["max_dual_infeasibility"]),
            primal_dual_objective_error=float(facts["primal_dual_objective_error"]),
            objective_value=float(facts["objective_value"]) + obj_offset,
            mip_gap=math.inf if facts.get("mip_gap") is None else float(facts["mip_gap"]),
            user_bound_scale=int(facts.get("user_bound_scale", 0)),
            user_objective_scale=int(facts.get("user_objective_scale", 0)),
            user_scaled_num_primal_infeasibilities=facts.get("user_scaled_num_primal_infeasibilities"),
            user_scaled_max_primal_infeasibility=facts.get("user_scaled_max_primal_infeasibility"),
        )
        return diag, float(facts["primal_feasibility_tolerance"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def resolve_basis_cache_dir(work_folder: Path | str | None, run_options: "RunOptions | None" = None) -> Path:
    """The warm-start basis cache directory; created if missing.

    ``--basis-cache-dir`` / ``FLEXTOOL_BASIS_CACHE_DIR`` (``run_options``; ``None`` reads the environment) >
    ``<work_folder>/basis_cache`` > ``<tmp>/flextool_basis_cache``.  The in-process ``.nbasis`` cache and the
    subprocess ``.bas`` cache share it.
    """
    from flextool.run_options import RunOptions

    options = run_options if run_options is not None else RunOptions.from_env()
    configured = options.value("basis_cache_dir")
    if configured:
        cache_dir = Path(configured)
    elif work_folder is not None:
        cache_dir = Path(work_folder) / "basis_cache"
    else:
        cache_dir = Path(tempfile.gettempdir()) / "flextool_basis_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


# ---------------------------------------------------------------------------
# The second solve of a problem with integers, for the prices
# ---------------------------------------------------------------------------


class SecondSolve(NamedTuple):
    """What the child made of the problem with its integers fixed, which it solves after the problem itself (``Solution.second_solve`` of the integer solution)."""

    #: As it ended, accepted or not; its variables still have the integer flag.  None without one.
    solution: "Solution | None"
    #: What went wrong, and the same in a few words.
    problem: str = ""
    status: str = ""
    #: With the reading of its solution.
    seconds: float = 0.0
    #: Why there is none: the solution of the problem itself has values that are not whole numbers.
    why_not: str = ""


class _SecondSolveFiles(NamedTuple):
    """The files between the parent and the child for it (``cmd_solve_mps --second-solve``, in this order)."""

    request: Path
    first_end: Path
    solution: Path
    diagnostics: Path
    end: Path

    @classmethod
    def beside(cls, stem: Path) -> "_SecondSolveFiles":
        return cls(*(Path(f"{stem}.{name}") for name in (
            "second.request.json", "second.first_end.json", "second.sol", "second.diagnostics.json", "second.end.json")))

    def first_solve(self) -> dict | None:
        """What the child wrote when everything of the integer solve was on disk, else None: it did not get there."""
        return self._read(self.first_end)

    def read(self, first: dict | None, returncode: int, read_solution: "Callable[..., Solution]") -> "SecondSolve | None":
        """The second solve of a child that ended with *returncode*; None where none followed the first.  *read_solution* reads a
        solution file with its diagnostics.  Whatever is wrong with it is told, never raised: the integer solution stands."""
        nothing = "the HiGHS process wrote nothing of it"
        if first is None:
            return SecondSolve(None, nothing, nothing)
        if first["why_not"]:
            return SecondSolve(None, why_not=first["why_not"])
        if not first["second_solve"]:
            return None
        seconds, begun = max(time.time() - first["time"], 0.0), time.perf_counter()
        solution, end = None, self._read(self.end)
        if end is None:
            # An exit code that is not that of the integer solve: it was stopped or crashed.
            status = problem = nothing if returncode == first["exit_code"] else f"the HiGHS process {_describe_child_exit(returncode)}"
        elif end["problem"]:
            status, problem = "an error of the solver", end["problem"]
        else:
            status = problem = ""
            try:
                solution = read_solution(self.solution, self.diagnostics)
            except Exception as exc:  # noqa: BLE001 - the integer solution stands
                status, problem = "its solution cannot be read", f"{type(exc).__name__}: {exc}"
        return SecondSolve(solution, problem, status, seconds + time.perf_counter() - begun)

    def remove(self) -> None:
        for path in self:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    @staticmethod
    def _read(path: Path) -> dict | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None


# ---------------------------------------------------------------------------
# HiGHS subprocess path (the original ``solve_via_subprocess`` body)
# ---------------------------------------------------------------------------


def _solve_highs_subprocess(
    problem: "Problem",
    options: dict[str, Any] | None,
    *,
    solve_name: str,
    logger: logging.Logger | None,
    work_folder: Path | None,
    run_options: "RunOptions | None" = None,
    pre_run_check: Any = None,
    second_solve: "Callable[..., dict] | None" = None,
) -> "Solution":
    """HiGHS-specific subprocess path (unchanged contract).

    *second_solve* ``(variables, constraints) -> dict``: the child solves the problem
    with integers once more with them fixed (``_orchestration._fixed_integers``), in the
    model that it has; the result is ``Solution.second_solve`` (:class:`SecondSolve`) of the
    integer solution that is returned.  From the end of the integer solve on, a child that
    fails or is stopped costs the prices only.

    Writes MPS via :meth:`Problem.write_mps` with GENERIC names
    (``emit_names=False``: column ``col_id=j`` is ``C{j+1:07d}``, constraint
    row ``i`` is ``R{i+2:07d}``), spawns :mod:`flextool.cli.cmd_solve_mps`,
    and parses the .sol back via :func:`_parse_highs_sol`, which places
    every value by its generic-name index into dense ``col_id`` / row-id
    arrays and raises :class:`SubprocessSolutionMismatch` when a name or a
    count does not line up.  The real constraint-row names come from the
    Problem's canonical matrix, taken before the release; the column names
    from the ``_vars`` that survive it (:func:`_col_names_from_vars`).  Real names never
    go through the whitespace-delimited MPS / .sol, so an entity name with
    a space (``Battery Farm``) cannot split into a different column.  The
    arrays are wrapped in :class:`_SolHighsShim` — no parent-side
    ``highspy.Highs.readModel`` (which used to dominate cold-path RSS).

    **Warm-start arm** (opt-in, active only when the save-memory
    subprocess path runs *and* ``--warm-start`` / ``FLEXTOOL_WARM_START=1`` is set): a native
    HiGHS ``.bas`` basis is cached in a persistent directory that
    survives the per-solve ``out_dir`` cleanup, keyed by the MPS
    structural fingerprint (``problem._last_mps_fingerprint``).  On a
    subsequent solve of the same structural model the cached basis is
    injected via the child's ``--warm-basis`` (readBasis); every
    warm-start run also captures a fresh basis (``--basis`` to a unique
    tmp, atomically published via ``os.replace`` on success) and a stats
    sidecar (``--stats``) for later measurement.  Every step is
    defensive: a missing fingerprint, a rejected/garbage basis, or any
    exception falls back to a correct cold solve.  Warm-start never
    breaks a solve.  This ``.bas`` cache is a separate branch from the
    in-memory ``WarmProblem`` reuse gate in ``_orchestration._cascade``.

    **First-transfer A/B gate** (Landmine B): a supplied basis disables
    HiGHS' presolve, so a stale/far seed can make the warm solve SLOWER
    than a cold (presolve-on) one.  On a fingerprint's FIRST warm
    transfer (cache hit, no verdict marker yet) we run one extra cold
    timing PROBE child (throwaway ``.probe.sol`` / ``.probe.stats.json``,
    no ``--warm-basis``) alongside the normal warm main run, then compare
    wall times (``run_time`` from each stats sidecar).  Two marker files
    in the cache dir record the verdict: ``<fp>.abtested`` (warm within
    ``(1 + _WARM_AB_MARGIN)`` of cold → keep injecting, never re-probe)
    or ``<fp>.nowarm`` (warm regressed → solve cold from now on, still
    refreshing the captured basis).  If the probe can't produce a time we
    write ``.abtested`` and proceed warm (no perpetual re-probing).  The
    main run's Solution is always returned unchanged — the probe only
    informs the decision, so the returned result is correct regardless of
    the timing verdict.  Marker writes are best-effort and non-fatal.
    """
    from polar_high import Solution

    from flextool.run_options import RunOptions

    if run_options is None:
        run_options = RunOptions.from_env()
    from flextool._thread_budget import run_budget

    child_threads = run_budget(run_options)[0]
    cleanup = work_folder is None
    if work_folder is not None:
        out_dir = Path(work_folder) / "solve_data" / "subprocess"
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(tempfile.mkdtemp(prefix="flextool_subprocess_"))

    # One file-name token strictly inside ``out_dir`` (no ``/``, ``\\`` or ``..`` escapes), as the commercial path.
    safe_name = re.sub(r"[^\w.\-]", "_", solve_name) or "solve"
    mps_path = out_dir / f"{safe_name}.mps"
    sol_path = out_dir / f"{safe_name}.sol"
    opts_path = out_dir / f"{safe_name}.opt"
    options_json = out_dir / f"{safe_name}.options.json"
    gap_path = out_dir / f"{safe_name}.mipgap"
    feasible_path = out_dir / f"{safe_name}.primalfeasible"
    diagnostics_path = out_dir / f"{safe_name}.diagnostics.json"
    second_files = _SecondSolveFiles.beside(out_dir / safe_name)

    # Warm-start basis-cache slots (populated only with warm start on;
    # declared here so the ``finally`` cleanup can reference them safely).
    warm_cached: Path | None = None
    warm_tmp_bas: Path | None = None
    warm_stats_path: Path | None = None
    # First-transfer A/B gate slots.
    warm_probe_sol: Path | None = None
    warm_probe_stats: Path | None = None
    warm_nowarm_marker: Path | None = None
    warm_abtested_marker: Path | None = None
    warm_first_transfer = False
    warm_cold_time: float | None = None
    warm_probe_ended = True
    warm_run_time: float | None = None

    try:
        if logger is not None:
            logger.info(
                "save_memory: building LP for %r, writing MPS to %s",
                solve_name, mps_path,
            )

        # The LP's column count and real constraint-row names, in the exact
        # order write_mps writes them (``canonicalise`` is cached, so
        # write_mps reuses this matrix).  The row names must be taken now:
        # the release drops ``_cstrs`` and the matrix.  They wait out the
        # child solve as one compact Arrow string column rather than a
        # Python list.  Column names survive the release in ``_vars`` and
        # are rebuilt after the solve.
        import polars as pl

        canonical = problem.canonicalise()
        n_lp_cols = int(canonical.n_cols)
        constraints = problem.cstr_index()   # for ``Solution.dual``; the release drops it too
        real_row_names = pl.Series("row_names", canonical.row_names, dtype=pl.String)
        del canonical
        # Generic, whitespace-safe names in the file (see the docstring);
        # the solution is mapped back by generic-name index below.
        # The MPS file carries no objective constant (``add_obj_constant``);
        # the solver's objective leaves it out and the Solution adds it back.
        obj_offset = float(getattr(problem, "_obj_offset", 0.0) or 0.0)
        # The scaling guard's roll recheck (``pre_run_check``) runs inside the
        # write, on the LP the file will hold, before anything is written; the
        # options it returns (a per-roll ``user_bound_scale``) join the child's
        # option file, written after it.
        hook_options = problem.write_mps(
            str(mps_path), release=True, emit_names=False, pre_run_check=pre_run_check,
        ) or {}
        child_options = {**dict(options or {}), **hook_options}
        _write_highs_option_files(_highs_option_pairs(child_options), opts_path, options_json)

        cmd = [
            *python_module_argv("flextool.cli.cmd_solve_mps"),
            "--mps", str(mps_path),
            "--solution", str(sol_path),
            "--options-json", str(options_json),
            "--mip-gap", str(gap_path),
            "--primal-feasible", str(feasible_path),
            "--diagnostics", str(diagnostics_path),
            # The run's thread budget sizes the child's polars pool (read before polars is imported); the
            # child's HiGHS threads come from the options.
            "--threads", str(child_threads),
        ]

        # Before the request below is written: these are files of an earlier solve of the same name.
        _remove_old_results(second_files)
        if second_solve is not None:
            second_files.request.write_text(json.dumps(second_solve(problem._vars, constraints)), encoding="utf-8")
            cmd += ["--second-solve", *map(str, second_files)]

        # --- Warm-start arm (opt-in) ------------------------------------
        # Keyed by the MPS structural fingerprint.  Everything here is
        # defensive: on any hiccup we drop the warm slots and solve cold.
        # The fingerprint is polar-high's hash of the REAL name-set (also
        # with ``emit_names=False``, polar-high >= 3.12.4).  The cached
        # ``.bas`` carries the MPS's generic names, which HiGHS' readBasis
        # matches by name, i.e. by col_id / row position: a hit needs the
        # same name-set built in the same order, which the deterministic
        # model build gives.  A basis saved by an older FlexTool (real
        # names, ``phbasis-v1`` key) misses once and is replaced.
        if run_options.value("warm_start"):
            try:
                fp = getattr(problem, "_last_mps_fingerprint", None)
                if fp is None:
                    if logger is not None:
                        logger.debug(
                            "save_memory: no MPS fingerprint — warm-start "
                            "skipped for %r", solve_name,
                        )
                else:
                    cache_dir = resolve_basis_cache_dir(work_folder, run_options)
                    warm_cached = cache_dir / f"{fp}.bas"
                    warm_nowarm_marker = cache_dir / f"{fp}.nowarm"
                    warm_abtested_marker = cache_dir / f"{fp}.abtested"
                    warm_stats_path = out_dir / f"{safe_name}.stats.json"

                    if warm_cached.exists():
                        if warm_nowarm_marker.exists():
                            # This family regressed on its first A/B —
                            # never inject the basis (solve cold); still
                            # refresh the captured basis below.
                            if logger is not None:
                                logger.info(
                                    "save_memory: warm-start disabled "
                                    "(.nowarm) for %s — solving cold", fp,
                                )
                        elif warm_abtested_marker.exists():
                            # Verdict already recorded as beneficial —
                            # trust it, inject warm, no A/B probe.
                            cmd += ["--warm-basis", str(warm_cached)]
                            if logger is not None:
                                logger.info(
                                    "save_memory: warm-basis cache hit %s "
                                    "(.abtested — trusting warm)", fp,
                                )
                        else:
                            # FIRST warm transfer for this fingerprint: run
                            # a cold timing probe now, then inject warm for
                            # the main run and decide the verdict afterwards.
                            warm_first_transfer = True
                            warm_probe_sol = (
                                out_dir / f"{safe_name}.probe.sol"
                            )
                            warm_probe_stats = (
                                out_dir / f"{safe_name}.probe.stats.json"
                            )
                            warm_cold_time, warm_probe_ended = _run_cold_probe(
                                mps_path=mps_path,
                                options_json=options_json,
                                probe_sol=warm_probe_sol,
                                probe_stats=warm_probe_stats,
                                logger=logger,
                                threads=child_threads,
                            )
                            cmd += ["--warm-basis", str(warm_cached)]
                            if logger is not None:
                                logger.info(
                                    "save_memory: warm-basis cache hit %s "
                                    "(first transfer — A/B probing, "
                                    "cold_time=%s)", fp, warm_cold_time,
                                )
                    # Always refresh the cache this run: capture a fresh
                    # basis to a per-process tmp (atomic publish on success),
                    # plus a stats sidecar for later measurement.
                    warm_tmp_bas = cache_dir / f"{fp}.bas.tmp.{os.getpid()}"
                    cmd += [
                        "--basis", str(warm_tmp_bas),
                        "--stats", str(warm_stats_path),
                    ]
            except Exception as exc:  # noqa: BLE001 - fail safe to cold
                if logger is not None:
                    logger.warning(
                        "save_memory: warm-start setup failed (%s) — "
                        "solving cold", exc,
                    )
                warm_cached = warm_tmp_bas = warm_stats_path = None
                warm_probe_sol = warm_probe_stats = None
                warm_first_transfer = False

        if logger is not None:
            logger.info(
                "save_memory: spawning subprocess HiGHS for %r", solve_name,
            )
        # The work folder persists across runs and same-named solves: a solution, gap or stats file left by an
        # earlier one must not be read as this solve's when the child writes none (killed, crashed; the gap
        # write is best-effort).
        _remove_old_results([sol_path, gap_path, feasible_path, diagnostics_path, warm_stats_path])
        returncode = child_end = subprocess.run(cmd, env=child_env()).returncode
        first_solve = second_files.first_solve()
        if first_solve is not None:
            returncode = first_solve["exit_code"]   # the integer solve is complete; only the one after it can have failed
        # Exit 0 is optimal and 1 not optimal (``cmd_solve_mps``); any other code is a crash or a signal
        # (POSIX: negative).  Exit 1 is also an uncaught exception in the child, and on Windows a
        # ``taskkill /F`` / Task Manager stop: without a solution file it is a failure too.  Checked before
        # the warm-start steps, so a stopped run neither publishes a basis nor records an A/B verdict.
        if returncode not in (0, 1):
            failure = _describe_child_exit(returncode)
        elif not sol_path.is_file():
            failure = (
                f"ended without writing a solution (it crashed, for example out of memory, or was stopped; "
                f"exit code {returncode})"
            )
        else:
            failure = None
        if failure is not None:
            if warm_tmp_bas is not None:
                try:
                    warm_tmp_bas.unlink(missing_ok=True)
                except OSError:
                    pass
            kept = (
                f"MPS+options preserved at {out_dir} for inspection" if not cleanup
                else "its temporary files are removed"
            )
            raise SolveOutcomeError(
                f"the HiGHS child (--save-memory) for solve {solve_name!r} {failure}; {kept}"
            )
        optimal = returncode == 0

        # --- Warm-start publish + measurement ---------------------------
        if warm_tmp_bas is not None:
            try:
                if optimal and warm_tmp_bas.exists():
                    # Atomic publish (write-tmp-then-rename); tmp and cache
                    # share a directory so this is a same-FS rename.
                    os.replace(str(warm_tmp_bas), str(warm_cached))
                    if logger is not None:
                        logger.info(
                            "save_memory: published warm-basis cache %s",
                            warm_cached.name,
                        )
                else:
                    # Failed/partial solve — never publish; drop the tmp.
                    if warm_tmp_bas.exists():
                        warm_tmp_bas.unlink()
            except Exception as exc:  # noqa: BLE001 - non-fatal
                if logger is not None:
                    logger.warning(
                        "save_memory: warm-basis publish failed (%s) — "
                        "cache not updated", exc,
                    )
                try:
                    if warm_tmp_bas.exists():
                        warm_tmp_bas.unlink()
                except OSError:
                    pass
        if warm_stats_path is not None:
            try:
                if warm_stats_path.exists():
                    stats = json.loads(warm_stats_path.read_text())
                    rt = stats.get("run_time")
                    warm_run_time = float(rt) if rt is not None else None
                    if logger is not None:
                        logger.info(
                            "save_memory: warm-start stats for %r — "
                            "simplex_iters=%s warm_basis_used=%s run_time=%s",
                            solve_name,
                            stats.get("simplex_iteration_count"),
                            stats.get("warm_basis_used"),
                            warm_run_time,
                        )
            except Exception as exc:  # noqa: BLE001 - measurement only
                if logger is not None:
                    logger.warning(
                        "save_memory: warm-start stats parse failed (%s)",
                        exc,
                    )

        # --- First-transfer A/B verdict ---------------------------------
        # Decide whether warm-start helped this family.  A supplied basis
        # disables presolve, so compare wall times: keep injecting only
        # when warm is within (1 + margin) of cold, else mark ``.nowarm``.
        # No usable timing → trust warm and stop re-probing (``.abtested``).
        if warm_first_transfer and not warm_probe_ended:
            # The cold probe was stopped or crashed: no measurement, so no
            # verdict; the next solve of this family probes again.
            if logger is not None:
                logger.warning(
                    "save_memory: the cold A/B probe for %s did not finish — "
                    "no warm-start verdict recorded", fp,
                )
        elif warm_first_transfer:
            try:
                cold_t = warm_cold_time
                warm_t = warm_run_time
                if (
                    cold_t is not None and cold_t >= 0.0
                    and warm_t is not None and warm_t >= 0.0
                ):
                    if warm_t > cold_t * (1.0 + _warm_ab_margin()):
                        _touch_marker(warm_nowarm_marker, logger)
                        if logger is not None:
                            logger.info(
                                "warm-start regressed for %s "
                                "(warm=%ss vs cold=%ss) — disabling future "
                                "injection", fp, warm_t, cold_t,
                            )
                    else:
                        _touch_marker(warm_abtested_marker, logger)
                        if logger is not None:
                            logger.info(
                                "save_memory: warm-start confirmed "
                                "beneficial for %s (warm=%ss vs cold=%ss)",
                                fp, warm_t, cold_t,
                            )
                else:
                    # Probe gave no usable time — trust warm, don't re-probe.
                    _touch_marker(warm_abtested_marker, logger)
                    if logger is not None:
                        logger.debug(
                            "save_memory: A/B probe produced no usable time "
                            "for %s — trusting warm (.abtested)", fp,
                        )
            except Exception as exc:  # noqa: BLE001 - gating is best-effort
                if logger is not None:
                    logger.warning(
                        "save_memory: warm-start A/B gating failed (%s) — "
                        "no verdict recorded", exc,
                    )
        if logger is not None:
            logger.info(
                "save_memory: subprocess complete (exit=%d, optimal=%s); "
                "reading solution from %s",
                returncode, optimal, sol_path,
            )

        # Parse the .sol directly — no parent-side ``Highs.readModel``.
        # The .sol carries the primal + duals under the generic names; each
        # value goes to the col_id / row id its
        # name encodes, and any name or count that does not line up with
        # the LP raises (never a silent shift onto other variables).
        col_names = _col_names_from_vars(problem)
        if len(col_names) != n_lp_cols:
            raise SubprocessSolutionMismatch(
                f"solve {solve_name!r}: the variables name {len(col_names)} "
                f"columns but the LP written to {mps_path} has {n_lp_cols}"
            )
        row_names = real_row_names.to_list()
        del real_row_names

        def read_solution(path: Path, diagnostics: Path, *, optimal: bool) -> "Solution":
            facts: dict = {}
            col_value, col_dual, row_dual = _parse_highs_sol(
                path, len(col_names), len(row_names), require_primal=optimal, facts=facts,
            )
            sol = Solution(
                optimal=optimal,
                obj=_read_objective_from_sol(path) + obj_offset,
                col_value=col_value,
                row_dual=row_dual,
                col_dual=col_dual,
                col_names=col_names,
                row_names=row_names,
                vars=dict(problem._vars),
                highs=_SolHighsShim(
                    col_value=col_value, col_dual=col_dual, row_dual=row_dual, dual_valid=facts["dual_valid"],
                ),
                obj_offset=obj_offset,
                constraints=constraints,
            )
            # The child exits 0 for kOptimal, 1 otherwise; a non-optimal solve
            # is told apart by the status and primal lines of its solution file
            # (``Solution limit reached`` + ``Feasible``: a MIP stopped at its
            # node limit with an incumbent).  The acceptance check judges a limit
            # as in-process HiGHS's and records the solve's model status.
            sol.shim_status, sol.shim_primal_feasible = ("OPTIMAL", True) if optimal else _highs_sol_status(path)
            if sol.shim_status == "UNKNOWN":
                # Judged on the child's counters as the in-process check judges the live handle's (near-optimal
                # acceptance of an interior-point solve without crossover).
                read = _read_highs_diagnostics(diagnostics, obj_offset)
                if read is not None:
                    sol.shim_diagnostics, sol.shim_primal_feasibility_tolerance = read
            sol.shim_solver = "highs"
            # Whether the solve ended at a vertex (a valid basis) or inside (interior point without crossover).
            sol.shim_basis_valid = facts.get("basis_valid")
            return sol

        sol = read_solution(sol_path, diagnostics_path, optimal=optimal)
        if sol.shim_status in LIMIT_SHIM_STATUSES:
            # With user scaling, the verdict in the space HiGHS solved (the child's sidecar); the solution
            # file's line is HiGHS's verdict after removing that scaling.
            solved_space = _read_highs_primal_feasible(feasible_path)
            if solved_space is not None:
                sol.shim_primal_feasible = solved_space
        # The gap HiGHS stopped at, named in the limit warning; also of an optimal end (``_lp_solver.CostBound``).
        sol.shim_mip_gap = _read_highs_mip_gap(gap_path)
        if second_solve is not None:
            sol.second_solve = second_files.read(
                first_solve, child_end, lambda path, diagnostics: read_solution(path, diagnostics, optimal=_highs_sol_is_optimal(path)))
        return sol
    finally:
        second_files.remove()
        if cleanup:
            paths = [mps_path, sol_path, opts_path, options_json, gap_path, feasible_path, diagnostics_path]
            # The warm-start stats sidecar and A/B probe throwaways live
            # inside ``out_dir`` — sweep them too so the ``rmdir`` below
            # succeeds.  The cache itself (``warm_cached`` / ``warm_tmp_bas``)
            # and the verdict markers live OUTSIDE ``out_dir`` and survive.
            if warm_stats_path is not None:
                paths.append(warm_stats_path)
            if warm_probe_sol is not None:
                paths.append(warm_probe_sol)
            if warm_probe_stats is not None:
                paths.append(warm_probe_stats)
            for p in paths:
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
            try:
                out_dir.rmdir()
            except OSError:
                pass
