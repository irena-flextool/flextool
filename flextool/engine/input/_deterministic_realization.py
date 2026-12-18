"""The deterministic realization of a dispatch solve with ``stochastic_branches``: the solve reads only its
``realized: yes`` branch (``dispatch_realization_method`` ``deterministic``, the default).  Called by
``SolveConfig.from_db`` once the solves are made."""
from __future__ import annotations

from flextool.engine.input._market_config import MARKET_DESIGN
from flextool.engine.input._solve_config import is_investment_solve
from flextool.engine.input._solve_state import FlexToolConfigError


def apply_deterministic_realization(cfg) -> None:
    """Make each solve with ``stochastic_branches`` that runs ``deterministic`` a deterministic solve.

    The forecasts, ``invest_solve_branching_method`` and the realization solve are ignored: the solve's
    ``stochastic_branches`` rows move to ``SolveConfig.deterministic_branches`` (the solve then reads only its
    ``realized: yes`` branch, flattened into one timeline, ``native_run_model`` step 3.7), and
    ``SolveConfig.invest_branching_method_for`` reads it as ``operations_only``.  A dispatch solve runs
    ``deterministic`` when its method is blank, absent or ``deterministic``, with one warning W-0593 per database solve (a solve of a 2-D period map is named
    by the solve the user wrote).  An investment solve (:func:`is_investment_solve`) never does: it does not read
    the method and solves its forecasts.  Raises :class:`FlexToolConfigError` naming the solve when no
    row says ``realized: yes`` (the same exact match as the stochastic pass), or when the ``realized: yes``
    rows name more than one branch (one realized series per solve, as for ``within_solve``).  Only a blank,
    absent or ``deterministic`` value counts; an unknown value is left for ``_dispatch_realization_raw_guard``.
    A market design's own ``stochastic_branches`` are dropped (it is not solved; its stages read theirs).  Over
    the solves the model runs (``SolveConfig.solves_in_run``, after the 2-D map split)."""
    from flextool import run_warnings

    warned: set[str] = set()
    for s in cfg.solves_in_run():
        rows = cfg.stochastic_branches.get(s) or []
        raw = cfg.dispatch_realization_method.get(s)
        # A realization solve has no rows here (engine-spawned ones drop stochastic_branches, an author-declared
        # one is deterministic; a realization roll's forecasts come from its plan), so it is never made
        # deterministic.
        method = str("" if raw is None else raw).strip().lower()
        name = cfg.map2d_duplicate_of.get(s, (s,))[0]
        if cfg.solve_modes.get(s) == MARKET_DESIGN:
            # A market design is not solved itself: its stages read their own branches, so its own are not read
            # (an upgraded separate_dispatch solve keeps them).
            cfg.stochastic_branches.pop(s, None)
            continue
        if is_investment_solve(cfg, s):
            continue
        if not rows or method not in ("", "deterministic"):
            continue
        realized = list(dict.fromkeys(row[1] for row in rows if len(row) > 3 and row[3] == "yes"))
        if not realized:
            raise FlexToolConfigError(
                f"Solve '{name}' has stochastic_branches and dispatch_realization_method deterministic (the "
                "default of a dispatch solve since FlexTool 4.7.0), "
                "but no branch with realized: yes. Mark the branch that holds "
                "the realized data with realized: yes, or set dispatch_realization_method within_solve to "
                "solve the forecasts.")
        if len(realized) > 1:
            raise FlexToolConfigError(
                f"Solve '{name}' has stochastic_branches and dispatch_realization_method deterministic, and its "
                f"realized: yes rows name different branches: {', '.join(repr(str(b)) for b in realized)}. "
                "A deterministic solve reads one realized series: name the same branch in every realized: yes "
                "row. Check stochastic_branches.")
        cfg.deterministic_branches[s] = cfg.stochastic_branches.pop(s)
        if name not in warned and s not in cfg.delay_realized_stages:
            warned.add(name)
            run_warnings.warn("W-0593", solve=name)
