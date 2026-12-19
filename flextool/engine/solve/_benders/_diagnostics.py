"""Benders self-checks and plain-English failure diagnostics: the failure message format, the cut checks,
the rendering of the coordinator's structured exceptions and the boundary-penalty precondition.

Part of :mod:`flextool.engine.solve._benders` (see the package docstring)."""
from __future__ import annotations

from typing import NoReturn

import numpy as np
import polars as pl

from polar_high.benders import BendersBoundInvalid, BendersStalled
from polar_high.benders import _check_cuts_satisfied as _ph_check_cuts_satisfied
from polar_high.benders import _cut_separates as _ph_cut_separates

from flextool.engine.preprocess.flex_data import FlexData
from flextool.engine.solve._benders._coupling import _ArcMaster


def _benders_failure_message(summary: str, meaning: str, how_to_avoid: str) -> str:
    """Format a Benders hard-failure into a plain-English diagnostic: a one-line
    technical summary, what it means for the user, and how to avoid it."""
    return (
        f"{summary}\n\n"
        f"What this means:\n  {meaning}\n\n"
        f"How to avoid it:\n  {how_to_avoid}"
    )


def _stall_worst_offenders(
    autarky_by_region: dict[str, float],
    region_costs: dict[str, float],
) -> tuple[str, float, str, float]:
    """Pick the ROOT and SYMPTOM node groups for the stall diagnostic.

    Both are derived purely from two ``{region: cost}`` maps — no solver state —
    so this is unit-testable in isolation (à la ``_check_cuts_satisfied``).

    * **Root** = ``argmax_r |autarky_r|``: the node group whose STAND-ALONE cost
      dominates — the one that cannot meet its own demand without imports.  Its
      ``autarky_ratio`` is ``|autarky_root| / max(1, second-largest |autarky|)``
      (how many times larger than the next node group; ``1.0`` when there is
      only one).
    * **Symptom** = ``argmax_r ratio_r``, ``ratio_r = |region_cost_r| /
      max(1, |autarky_r|)``: the node group forced worst into penalty/slack flow
      at the failing iteration.  ``max(1, ·)`` guards a near-zero-autarky node
      group from dividing by ~0.

    Returns ``(root, autarky_ratio, symptom, symptom_ratio)``.  Ties break on
    name (``sorted``) for determinism.  Empty inputs are not expected (the loop
    only calls this with a populated bootstrap), but degrade gracefully to
    ``("", 1.0, "", 1.0)``.
    """
    if not autarky_by_region:
        return "", 1.0, "", 1.0

    # Root: largest |autarky|, ties broken by name.
    ranked = sorted(
        autarky_by_region.items(), key=lambda kv: (-abs(kv[1]), kv[0])
    )
    root, root_autarky = ranked[0]
    second = abs(ranked[1][1]) if len(ranked) > 1 else 0.0
    autarky_ratio = abs(root_autarky) / max(1.0, second)

    # Symptom: largest current-cost / autarky ratio, ties broken by name.
    def _ratio(name: str) -> float:
        return abs(region_costs.get(name, 0.0)) / max(1.0, abs(autarky_by_region[name]))

    symptom = min(
        autarky_by_region, key=lambda name: (-_ratio(name), name)
    )
    symptom_ratio = _ratio(symptom)
    return root, autarky_ratio, symptom, symptom_ratio


def _cut_separates(
    cost_r: float,
    slopes: dict[int, float],
    f_out: dict[int, float],
    f_sep: dict[int, float],
    eta_r: float,
) -> bool:
    """In-out separation test: does the cut GENERATED at the interior
    ``f_sep`` strictly separate the master vertex ``(f_out, eta_r)``?

    Delegated verbatim to the coordinator's
    :func:`polar_high.benders._cut_separates` — the arithmetic (row-scale
    ``tol_sep``, load-bearing against livelock on a degenerate vertex) moved
    there with the loop.  This wrapper keeps the FlexTool-side unit-test
    surface (and its ``eta_r`` vocabulary) stable."""
    return _ph_cut_separates(cost_r, slopes, f_out, f_sep, eta_r)


def _check_cuts_satisfied(cuts, f_bar, new_f_bar, eta_by_region, *,
                          iterations, inv_s) -> None:
    """Post-master cut self-check: at the NEW master point each just-appended
    cut must be SATISFIED, i.e.

        eta_r  >=  cost_r(f̄) + Σ_cell slope[cell]·(f_master[cell] − f̄[cell])

    The arithmetic — row-scale tolerance (keyed off the cut ROW's coefficient
    magnitude, not the possibly heavily-cancelled rhs), warn-and-continue
    below the gross band, hard-fail beyond it — moved verbatim into the
    coordinator (:func:`polar_high.benders._check_cuts_satisfied`), which the
    loop now runs internally.  This wrapper is the DOMAIN-RENDERING surface
    kept in FlexTool: it normalises the historical 3-tuple cut shape
    (``(region, cost_r, slopes)``, generation point = the shared ``f_bar``)
    to the coordinator's 4-tuple, delegates, and renders the structured
    ``BendersBoundInvalid`` into this driver's exact plain-English
    diagnostics — the same render sites the loop's exception handling uses.
    """
    norm = [
        cut if len(cut) == 4 else (cut[0], f_bar, cut[1], cut[2])
        for cut in cuts
    ]
    try:
        _ph_check_cuts_satisfied(
            norm, new_f_bar, eta_by_region, iteration=iterations
        )
    except BendersBoundInvalid as exc:
        _raise_cut_check_failure(exc, inv_s=inv_s)


# ---------------------------------------------------------------------------
# Structured-exception rendering: polar_high.benders → FlexTool prose.
#
# The coordinator raises structured exceptions carrying the numeric fields;
# FlexTool renders them into the exact plain-English summary / what-it-means /
# how-to-avoid texts this driver has always raised.  Each exception KIND gets
# its OWN ``_benders_failure_message`` call site with literal keyword strings
# (pinned by ``test_benders_failure_messages`` — the AST walk needs >= 8 such
# sites; together with the domain-side region/master not-optimal and the
# capacity-clamp sites above, these make up the full set).
# ---------------------------------------------------------------------------


def _raise_cut_check_failure(exc: BendersBoundInvalid, *, inv_s: float) -> NoReturn:
    """Render the two cut-self-check kinds (``cut_nonfinite`` /
    ``cut_violated``); re-raise anything else untouched."""
    if exc.kind == "cut_nonfinite":
        raise RuntimeError(_benders_failure_message(
            summary=(
                f"Benders recourse estimate η for node group {exc.sub_name!r} is "
                f"not a finite number ({exc.recourse_value!r}) after the master "
                f"solve at iteration {exc.iteration}."
            ),
            meaning=(
                "The master problem returned a non-finite value for a node "
                "group's recourse cost, which means that master solve did "
                "not produce a usable solution — almost always severe "
                "numerical ill-conditioning of the master (extreme "
                "connection investment-cost or capacity magnitudes) or a "
                "corrupted solver state."
            ),
            how_to_avoid=(
                "Re-run the solve to rule out a transient solver state. If "
                "it recurs, check the connections that couple the node "
                "groups for extreme or mismatched cost/capacity magnitudes "
                "and rescale the outliers. If it persists, please report it "
                "with the model."
            ),
        )) from exc
    if exc.kind == "cut_violated":
        raise RuntimeError(_benders_failure_message(
            summary=(
                f"Benders cut for node group {exc.sub_name!r} is violated at the "
                f"new master point: recourse estimate "
                f"η={exc.recourse_value * inv_s:.6e} is "
                f"below the cut floor {exc.cut_rhs * inv_s:.6e} (by "
                f"{exc.violation:.3e}, > {exc.gross_tol:.3e} at row scale "
                f"{exc.row_scale:.3e}) at iteration {exc.iteration}."
            ),
            meaning=(
                "A just-added Benders cut, which lower-bounds this node "
                "group's recourse cost, is not honoured by the master's own "
                "solution — by far more than solver rounding can explain "
                "(small violations are absorbed automatically). That points "
                "to a stale solver basis or a corrupted cut append, not to "
                "your model's economics."
            ),
            how_to_avoid=(
                "Re-run the solve first — a fresh basis usually clears a "
                "one-off warm-restart glitch. If it recurs, loosen the "
                "solver tolerance (e.g. --solver-mip-gap 0.01) and check the "
                "connections coupling the node groups for extreme "
                "investment-cost or capacity magnitudes that make the master "
                "ill-conditioned. If it persists, please report it with the "
                "model."
            ),
        )) from exc
    raise exc


def _raise_bound_invalid(
    exc: BendersBoundInvalid, *, inv_s: float, obj_scale: float,
    monolith_objective: float | None,
) -> NoReturn:
    """Render a coordinator ``BendersBoundInvalid`` into the exact
    plain-English diagnostics of the pre-coordinator in-module loop.

    All numeric fields on ``exc`` are in the loop's SCALED space; the
    cost-valued ones are unscaled (÷s) for display exactly as before.  The
    ``monolith`` kind reproduces the historical bare-RuntimeError text using
    the caller's REAL-unit ``monolith_objective`` (formatting the exception's
    scaled field ×inv_s could drift in the last bit when s != 1)."""
    if exc.kind == "lb_drop":
        raise RuntimeError(_benders_failure_message(
            summary=(
                f"Benders lower bound dropped "
                f"{exc.prev_lower_bound * inv_s:.6e} → "
                f"{exc.lower_bound * inv_s:.6e} "
                f"(by {exc.rel_drop:.2e}, > {exc.gross_band:.0e}) at iteration "
                f"{exc.iteration}."
            ),
            meaning=(
                "The Benders lower bound must never decrease — each "
                "iteration only adds cuts, which can only tighten it. A "
                "large drop means the master problem returned an "
                "inconsistent solution, almost always from a stale "
                "solver basis (warm restart) or severe numerical ill-"
                "conditioning of that master — not from your model's "
                "economics."
            ),
            how_to_avoid=(
                "Re-run the solve first — a fresh basis usually clears a "
                "one-off warm-restart glitch. If it recurs: loosen the "
                "solver tolerance (e.g. --solver-mip-gap 0.01); check the "
                "connections that couple the node groups for extreme "
                "investment-cost or capacity magnitudes / unit "
                "mismatches that make the master ill-conditioned. If it "
                "persists, please report it with the model."
            ),
        )) from exc
    if exc.kind == "sandwich":
        raise RuntimeError(_benders_failure_message(
            summary=(
                f"Benders lower bound {exc.lower_bound * inv_s:.6e} exceeds the "
                f"best feasible cost found {exc.best_upper_bound * inv_s:.6e} "
                f"(by {exc.rel_over:.2e}, > {exc.gross_band:.0e}) at iteration "
                f"{exc.iteration}."
            ),
            meaning=(
                "The lower bound has risen above a solution we already "
                "know is achievable, which is impossible for a valid "
                "bound. A gap this large means the master's bound is "
                "invalid — typically from severe numerical ill-"
                "conditioning of the master problem (very large or very "
                "small connection investment costs / capacities), not "
                "from your model being wrong."
            ),
            how_to_avoid=(
                "Check the connections that couple the node groups "
                "(investment cost, capacity, efficiency) for extreme "
                "magnitudes or unit errors and rescale/correct the "
                "outliers so the master is better conditioned. Loosen "
                "the solver tolerance (e.g. --solver-mip-gap 0.01) and "
                "re-run to rule out a transient solver state. If it "
                "persists, please report it with the model."
            ),
        )) from exc
    if exc.kind == "monolith":
        # OPTIONAL test-time guard (kept as the historical bare RuntimeError,
        # not a 3-section diagnostic — it only fires when a caller supplies a
        # known monolith optimum, i.e. in tests).
        raise RuntimeError(
            f"Benders LB {exc.lower_bound / obj_scale:.10e} exceeds monolith M "
            f"{monolith_objective:.10e} at iter {exc.iteration} — "
            f"INVALID lower bound (the bug this scheme fixes)"
        ) from exc
    _raise_cut_check_failure(exc, inv_s=inv_s)


#: Key of the MASTER pseudo-entry in the stall-diagnostic cost maps (plan
#: D-c/D-d): with master-hosted nodes, the master's own stand-alone
#: (autarky) cost and per-iteration native cost enter
#: :func:`_stall_worst_offenders` under this literal key — rendered as
#: "the master-hosted nodes", NEVER as a fake node-group name.
_MASTER_STALL_KEY = "master-hosted nodes"


def _raise_stalled(
    exc: BendersStalled,
    *,
    master_autarky: float | None = None,
    master_native_cost: float | None = None,
) -> NoReturn:
    """Render the coordinator's ``BendersStalled`` into the plain-English
    stall diagnostic, naming the worst-offender node group(s) exactly as the
    pre-coordinator loop did (the exception carries the bootstrap/autarky and
    stalled-iteration cost maps for :func:`_stall_worst_offenders`).

    With master-hosted nodes (``master_autarky`` not ``None``) the master
    joins the offender selection as a pseudo-entry keyed
    :data:`_MASTER_STALL_KEY` — its stand-alone (D-c autarky) cost against
    its last-iteration native cost — so "the master is the blown-up side"
    is expressible.  ``None`` (the empty-set path) injects nothing and the
    rendering is byte-identical to before."""
    reference_costs = dict(exc.sub_reference_costs)
    current_costs = dict(exc.sub_costs)
    if master_autarky is not None:
        reference_costs[_MASTER_STALL_KEY] = master_autarky
        current_costs[_MASTER_STALL_KEY] = (
            master_native_cost if master_native_cost is not None else 0.0
        )
    root, autarky_ratio, symptom, symptom_ratio = _stall_worst_offenders(
        reference_costs, current_costs
    )
    k = exc.window
    # Name the ROOT primarily; add the SYMPTOM only if it differs.  The
    # master pseudo-entry is rendered as "the master-hosted nodes" (its
    # key), never as a node-group name.
    root_disp = (
        "the master-hosted nodes" if root == _MASTER_STALL_KEY
        else repr(root)
    )
    if root == _MASTER_STALL_KEY:
        root_clause = (
            f"The master-hosted nodes are the likely cause — their "
            f"combined stand-alone cost is already {autarky_ratio:.0f}x "
            f"the next largest, i.e. they cannot meet their own demand "
            f"without flows from the node groups."
        )
    else:
        root_clause = (
            f"Node group {root!r} is the likely cause — its stand-alone "
            f"cost is already {autarky_ratio:.0f}x the next largest, i.e. it "
            f"cannot meet its own demand without imports."
        )
    if symptom == root:
        symptom_clause = ""
    elif symptom == _MASTER_STALL_KEY:
        symptom_clause = (
            f" At the stalled iteration the master-hosted nodes are the "
            f"ones forced worst into penalty/slack flow "
            f"({symptom_ratio:.0f}x their stand-alone cost)."
        )
    else:
        symptom_clause = (
            f" At the stalled iteration node group {symptom!r} is the "
            f"one forced worst into penalty/slack flow "
            f"({symptom_ratio:.0f}x its stand-alone cost)."
        )
    raise RuntimeError(_benders_failure_message(
        summary=(
            f"Benders stalled at iteration {exc.iteration}: the best "
            f"feasible cost has not improved for {k} iterations and the "
            f"relative gap is stuck at ~{exc.gap:.2f}, far from the {exc.tol} "
            "tolerance."
        ),
        meaning=(
            "The master keeps proposing node-group coupling flows that "
            "force one or more node groups into large penalty/slack "
            f"flow (recourse ~{symptom_ratio:.0f}x their stand-alone "
            "cost), so no improving feasible solution is found and the "
            f"bound cannot close. {root_clause}{symptom_clause}"
        ),
        how_to_avoid=(
            f"First, give the import/boundary nodes of {root_disp} a "
            "finite, moderate import price (penalty) a small multiple "
            "above the real marginal supply cost — an over-large penalty "
            "is what inflates the recourse and freezes the bound (any "
            "price above the true import cost gives the same optimum). "
            f"Then check {root_disp} in isolation for missing local "
            "capacity or imports, and rescale any extreme "
            "coupling-connection cost or capacity magnitudes. Only raise "
            "the iteration limit if the gap is still slowly improving "
            "(it is not here). If it persists, please report it with the "
            "model."
        ),
    )) from exc

def _assert_finite_boundary_penalties(
    data: FlexData,
    arcs: list[_ArcMaster],
    *,
    master_hosted_nodes: "frozenset[str] | set[str]" = frozenset(),
) -> None:
    """Optimality-cuts-only feasibility precondition: every boundary node
    (source/sink of a cross-region arc) must carry FINITE up/down slack
    penalties, so the recourse is always feasible.

    Extended (plan F9) to MASTER-HOSTED balance nodes: each must carry
    BOTH penalty params PRESENT and finite — with the coupling flows at
    zero (every early master iteration, and the D-c autarky reference
    solve, which literally pins them there) the master can only serve a
    hosted node's balance through priced slack, so a node whose penalty
    rows are MISSING is the same authored mistake as one whose penalty
    is infinite and gets the same plain-English error (the historical
    boundary-node branch above deliberately SKIPS nodes with no penalty
    rows — that skip must not carry over here)."""
    boundary_nodes = set()
    for a in arcs:
        _, s, k = a.key
        boundary_nodes.add(s)
        boundary_nodes.add(k)
    for pname in ("p_penalty_up", "p_penalty_down"):
        param = getattr(data, pname, None)
        if param is None:
            continue
        fr = param.frame
        if "n" not in fr.columns or "value" not in fr.columns:
            continue
        sub = fr.filter(pl.col("n").is_in(list(boundary_nodes)))
        if sub.height == 0:
            continue
        vals = sub["value"].to_numpy()
        if not np.all(np.isfinite(vals)):
            bad = sub.filter(~pl.col("value").is_finite())
            raise RuntimeError(
                f"Benders: non-finite {pname} on a boundary node — "
                f"optimality-cuts-only feasibility precondition violated:\n{bad}"
            )
    if not master_hosted_nodes:
        return
    balance_nodes: set[str] = set()
    if data.nodeBalance is not None and data.nodeBalance.height > 0:
        balance_nodes = set(
            data.nodeBalance["n"].cast(pl.Utf8).to_list()
        )
    schema_name = {"p_penalty_up": "penalty_up",
                   "p_penalty_down": "penalty_down"}
    for node in sorted(set(master_hosted_nodes) & balance_nodes):
        for pname in ("p_penalty_up", "p_penalty_down"):
            param = getattr(data, pname, None)
            sub = None
            if param is not None:
                fr = param.frame
                if "n" in fr.columns and "value" in fr.columns:
                    sub = fr.filter(pl.col("n").cast(pl.Utf8) == node)
            missing = sub is None or sub.height == 0
            if not missing and bool(
                np.all(np.isfinite(sub["value"].to_numpy()))
            ):
                continue
            problem = (
                "carries no value at all" if missing
                else "is not finite"
            )
            raise RuntimeError(_benders_failure_message(
                summary=(
                    f"Benders master-hosted node {node!r} has no usable "
                    f"{schema_name[pname]} penalty price — the value "
                    f"{problem}."
                ),
                meaning=(
                    "A balance node outside every node group is hosted "
                    "in the Benders master, and the master must be able "
                    "to serve or spill that node's balance with PRICED "
                    "slack whenever the coupling flows are still zero "
                    "(every early iteration, and the stand-alone "
                    "reference solve that pins them there). Both "
                    "penalty_up and penalty_down must therefore be "
                    "present and finite on the node; a missing or "
                    "infinite value would make those master solves "
                    "infeasible and fail later with a raw solver error "
                    "instead of this message."
                ),
                how_to_avoid=(
                    f"Author finite, moderate penalty_up and "
                    f"penalty_down prices on node {node!r} — a small "
                    "multiple of its real marginal supply cost is "
                    "enough (any price above the true cost gives the "
                    "same optimum). Alternatively, add the node to one "
                    "of the node groups so it is solved inside that "
                    "group's subproblem instead of the master."
                ),
            ))
