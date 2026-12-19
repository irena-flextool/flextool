"""The user-facing errors of the solver dispatch (:class:`FlexToolUserError`, :class:`FlexToolSolveOutcomeError`)
and each solver's native names of the three convenience knobs (:data:`_PARAM_MAP`).

Part of :mod:`flextool.engine.solve._solver_dispatch` (see the package docstring)."""
from __future__ import annotations


# ---------------------------------------------------------------------------
# User-facing error type
# ---------------------------------------------------------------------------


class FlexToolUserError(Exception):
    """Raised for user-actionable misconfiguration of the multi-solver
    dispatch.

    Carries a message intended for direct surfacing to the user — installer
    hint, license hint, or "switch the solver" hint.  ``__cause__`` carries
    the underlying polar-high exception for debugging.
    """


class FlexToolSolveOutcomeError(FlexToolUserError):
    """The solver ran and ended without a usable solution (infeasible, unbounded, a limit, stopped by the
    watchdog): a :class:`FlexToolUserError` for every caller, which the final solve of a Benders solve tells
    apart from a configuration or licence error (``_subprocess_solve.SolveOutcomeError`` on the commercial
    path)."""


# Per-solver native parameter names for the three "convenience" knobs
# normalised by FlexTool.  Anything outside these three goes through
# untranslated via ``SolverConfig.options``.  The one table for the
# database knob (``solve.solver_mip_gap``) and the operator layer
# (``--solver-time-limit`` / ``--solver-mip-gap`` and their environment
# twins).  The names are the ones each CLI takes: CPLEX's interactive
# ``set`` spelling (``mip tolerances mipgap``, not the Python API's
# dotted path), Xpress controls in upper case as in its templates.
_PARAM_MAP: dict[str, dict[str, str]] = {
    "highs":  {"time_limit": "time_limit", "mip_gap": "mip_rel_gap",          "threads": "threads"},
    "gurobi": {"time_limit": "TimeLimit",  "mip_gap": "MIPGap",                "threads": "Threads"},
    "cplex":  {"time_limit": "timelimit",  "mip_gap": "mip tolerances mipgap", "threads": "threads"},
    "xpress": {"time_limit": "MAXTIME",    "mip_gap": "MIPRELSTOP",            "threads": "THREADS"},
    "copt":   {"time_limit": "TimeLimit",  "mip_gap": "RelGap",                "threads": "Threads"},
}
