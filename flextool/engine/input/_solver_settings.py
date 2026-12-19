"""The solver configuration of a solve: HiGHS option overrides, the solver selection and invocation settings, and
the per-solve multi-solver dispatch configuration.  Held by :class:`~flextool.engine.input._solve_config.SolveConfig`
(re-exported there)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Solver-config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class HiGHSConfig:
    """HiGHS solver option overrides — solve-level dispatch.

    Each field is keyed by solve name; values are the raw strings stored
    in Spine (e.g. ``"on"`` / ``"off"`` / ``"choose"``).  ``HiGHSProblem``
    converts them at solve time.
    """

    presolve: dict[str, str]
    method: dict[str, str]
    parallel: dict[str, str]


@dataclass
class SolverSettings:
    """Solver selection + invocation settings, keyed by solve name.

    *arguments* is the per-solve HiGHS option overrides Map authored
    on the ``solver_arguments`` parameter (1d-map of HiGHS option name
    → value).  Read into the effective-options resolver via
    :func:`flextool.engine.solve._solver_dispatch._resolve_effective_highs_options`
    where it is overlaid on top of ``solver_config/highs.opt`` and
    below the CLI overrides.  Empty when no solve authored an entry.

    *precommand* is ``solver_precommand`` per database solve, kept only to
    warn that it is not run (item 236 A3: FlexTool never runs a command stored
    in a database).
    """

    solvers: dict[str, str]
    precommand: dict[str, str]
    arguments: dict[str, dict[str, str]]


@dataclass
class SolverConfig:
    """Per-solve multi-solver dispatch configuration (v52 schema).

    Holds the solver-selection parameters introduced by the
    v52 migration (see ``specs/flextool-multi-solver-handoff.md``
    Step 1).  Defaults match the v52 parameter definition defaults so
    a solve that does not author any ``solver_*`` parameter still
    constructs a meaningful :class:`SolverConfig` (HiGHS via the
    direct in-process API, no convenience knobs set, "normal" log).

    Fields
    ------
    name
        Solver name; one of polar-high's ``available_solvers``
        ("highs", "gurobi", "cplex", "xpress", "copt").  Default
        ``"highs"``.
    options
        Free-form key→value dict forwarded raw to the solver.  Empty
        by default; user populates via the ``solver_arguments``
        1d-map parameter (Batch C.2: the legacy ``solver_options``
        Map was folded into ``solver_arguments`` and removed).
    mip_gap
        Relative MIP gap (``solve.solver_mip_gap``); ``None`` means
        solver default.  Translated to each solver's native parameter
        name by
        :func:`flextool.engine.solve._solver_dispatch.resolve_commercial_options`
        and ``build_solver_options``.  A time limit or thread count comes
        from ``solver_arguments`` (the solver's own name) or the run's
        flags (``--solver-time-limit``, ``--threads``); the database's
        ``solver_time_limit`` / ``solver_threads`` were removed in v56.
        The solver's log level comes from the run's ``--solver-log-level``
        flag; the database's ``solver_log_level`` was removed in v56.
    """

    name: str = "highs"
    options: dict[str, Any] = field(default_factory=dict)
    mip_gap: float | None = None
