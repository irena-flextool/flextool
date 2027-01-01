"""Solve-iteration driver for net-load representative-period selection.

This composes the single-shot net-load selector
(:func:`flextool.representative_periods.preprocess.preprocess_representative_periods`
with ``netload_clustering=True``) into an *iterate-until-stable* loop that
feeds each iteration's solved investment capacities back into the next
selection.  The net-load signal is ``demand − Σ VRE·avail``; sizing the VRE
fleet by a solve's realised investments (instead of the iteration-0
demand-match default) sharpens which periods are net-load-critical, so the
representative set converges on the ones the *invested* system actually
stresses.

Loop shape (option C — cheap by default, keep-best opt-in)
----------------------------------------------------------
Iteration ``k`` in ``range(iterations + 1)``; ``k = 0`` is the BOOTSTRAP:

* **k = 0 (bootstrap).** Select on the demand-match default caps
  (``solved_caps=None``), run the INVEST-ONLY solve, read the invested caps.
  NO dispatch is run on the bootstrap — default-cap investments are known-bad,
  so their full-year cost is not worth measuring.
* **k = 1..n.** Select with ``solved_caps = caps_{k-1}`` (the prior
  iteration's invested fleet).  If the newly-selected representative set is
  UNCHANGED from the previous iteration → converged, break before solving.
  Otherwise run the INVEST-ONLY solve and read the caps.  When ``keep_best``
  is set, ALSO run the full-year DISPATCH for this mature iteration, read its
  total system cost, and track the lowest-cost representative set.
* **After the loop.** The chosen representative set is the keep-best winner
  (if any dispatch ran and one was cheaper) else the last-selected set.  When
  keep-best picked an earlier iteration, its set is RE-MATERIALISED by
  re-running the selector with that iteration's *input* caps — the net-load
  selection is a deterministic function of the fed-back caps (greedy convex
  hull over a fixed matrix, no randomness), so the same input caps reproduce
  the exact same representative set into the pinned alternative.  Finally ONE
  DISPATCH is run on the chosen set for output.

Invariants owned here
----------------------
* **Stable alternative name.**  The full ``alternative_name`` is pinned ONCE
  in the config and passed as the explicit override to the selector EVERY
  iteration, so the selector never derives a per-iteration name (whose
  force-suffix could change as the forced count varies) and orphans timesets.
  A stable name lets the selector's write cleanly REPLACE the single
  timeset each iteration — running N iterations leaves exactly ONE net-load
  timeset alternative, never an accumulation.
* **No shared warm-start basis.**  The LP columns change whenever the
  representative set changes, so a basis cached from a prior iteration would be
  structurally stale.  Each solve gets its OWN fresh (cold) basis-cache dir by
  default (``warm_start=False``); ``warm_start=True`` opts into ONE shared dir
  for the whole run (faster, but only safe if the grid is stable — use with
  care).  This deliberately contrasts the adequacy calibrator, whose grid is
  fixed across iterations so it shares one cache.

Solve subset mechanism
----------------------
``cmd_run_flextool`` has NO ``--solves`` flag; the authoritative, DB-driven
way to run a subset of a scenario's solves is the ``model.solves`` Array,
resolved under the scenario's alternative stack
(:meth:`flextool.engine.input._solve_config.SolveConfig.load`).  The
driver therefore writes a dedicated ``model.solves`` OVERRIDE alternative at
the TOP of the scenario's stack (mirroring
:mod:`flextool.calibrate._db_alt`): set to the invest solve(s) for an
invest-only pass, and to the dispatch solves (or the scenario's full original
solve list) for a dispatch pass.  This is a genuine subset run, not a silent
full-chain fallback.  The override alternative is removed when the run ends,
successfully or not, so the scenario runs its own chain afterwards.  A run that
is killed leaves it; the next one removes it before it reads the solves
(:func:`_remove_left_overrides`), as its description says that it is the tool's.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from spinedb_api import SpineDBAPIError

from flextool.calibrate._ending import LONG_WAIT, IterationInDatabase, end_unfinished, reason_of, stop_requested
from flextool.calibrate._readers import (
    read_total_system_cost,
    read_unit_capacity_total,
)
from flextool.calibrate._rescue_files import remove_left, save_rows, set_aside
from flextool.calibrate._solve import run_solve
from flextool.calibrate._solve_status import assess_solve
from flextool._errors import FlexToolConfigError
from flextool.engine.input._input_steps import explicit_values
from flextool.input_data import ArrayValue, MapValue, UnreadValue, load_when_free
from flextool.input_writer import (
    AddAlternative,
    AddToScenario,
    Change,
    RemoveAlternative,
    SetValue,
    Wait,
    write_input,
)
from flextool.representative_periods.preprocess import (
    preprocess_representative_periods,
)
from flextool.representative_periods.scenario_stack import SOLVES_SUFFIX, has_selection
from flextool.run_input import refuse_nodal_file
from flextool.scenario_solves import SOLVE_PARAMETERS, SolveInfo, solves_of
from flextool.sqlite_url import as_db_url
from flextool.update_flextool.db_handle import chooses_values, url_filters

# Required-output gates for the fail-closed solve assessment, per pass.
_INVEST_REQUIRED = ("unit_capacity_ed_p", "node_slack_up_d_e")
_DISPATCH_REQUIRED = ("costs_discounted_p_", "node_slack_up_d_e")

#: The columns of the file of the iterations.  *item* is ``representative_period`` (the *name* is its first time step),
#: ``capacity`` (of the unit *name*, in *value*) or ``full_year_cost`` (in *value*).
ITERATIONS_COLUMNS = ("iteration", "item", "name", "value")


#: The description of the ``model.solves`` override: the sign that the tool made it and may remove it.
SOLVES_OVERRIDE_DESCRIPTION = (
    "The solves that a net-load iteration (netload_iterate) runs now. It removes this alternative at its end; when it was stopped "
    "before, the next one does. Do not use it for values of your own.")


class NetloadIterError(RuntimeError):
    """Raised when a net-load iteration cannot proceed.

    Covers both a fail-closed solve (an untrusted iteration solve) and the
    mutual-exclusion guard against a timed per-cell ``energy_margin_adder``.
    """


@dataclass
class NetloadIterConfig:
    """Configuration for one net-load iteration run.

    Attributes:
        n_rp: Number of representative periods to select.
        period_length: Timesteps per representative period.
        iterations: Number of ADJUSTMENT iterations AFTER the bootstrap; the
            loop runs at most ``iterations + 1`` selections (``iterations = 0``
            is bootstrap-only).
        scenario: The scenario (model instance) to select + solve.
        invest_solves: Solve name(s) to run for the INVEST-ONLY pass (written
            into the ``model.solves`` override alternative); ``None`` means the
            scenario's solves with ``invest_periods``.
        dispatch_solves: Solve name(s) for the full-year DISPATCH pass;
            ``None`` means "the scenario's original ``model.solves`` chain"
            (invest + dispatch, so the full chain re-invests on the chosen
            representative set then dispatches over the full year).
        work_dir: Working directory for the per-iteration solve subprocesses.
        out_root: Output-location root; solve outputs land under
            ``out_root/output_parquet/<out_subdir or scenario>/``.
        out_subdir: The result folder under ``output_parquet/``
            (``--output-subdir``); ``None`` means the scenario name.
        alternative_name: STABLE alternative name pinned by the driver and
            passed to the selector every iteration (see the module docstring —
            the #1 correctness guard against orphaned timesets).
        vre_penetration: Energy-share target threaded into the demand-match
            default caps for the bootstrap selection.
        keep_best: When set, dispatch every MATURE iteration (k >= 1) and keep
            the lowest full-year-cost representative set.
        warm_start: When ``False`` (default) every solve gets a fresh cold
            basis cache (safe — the grid changes across iterations); ``True``
            shares one cache for the whole run (faster, only safe on a stable
            grid).
        solver_config_dir: Folders of the solver option files of each solve,
            highest first (``--solver-config-dir`` once per folder); ``None``
            sends no flag.
    """

    n_rp: int
    period_length: int
    iterations: int
    scenario: str
    invest_solves: list[str] | None
    dispatch_solves: list[str] | None
    work_dir: Path
    out_root: Path
    alternative_name: str
    out_subdir: str | None = None
    vre_penetration: float = 1.0
    keep_best: bool = False
    warm_start: bool = False
    solver_config_dir: Path | tuple[Path, ...] | None = None

    @property
    def iterations_file(self) -> Path:
        """Where the iterations go when the run does not finish."""
        return self.out_root / "netload_reports" / (self.out_subdir or self.scenario) / "iterations_not_finished.csv"


@dataclass
class NetloadIterRecord:
    """One iteration's observed state (the iteration trajectory element).

    Attributes:
        iteration: The iteration index ``k`` (0 = bootstrap).
        input_caps: The ``solved_caps`` fed INTO this iteration's selection
            (``None`` for the bootstrap).  Kept so the keep-best winner can be
            deterministically re-materialised by re-running the selector with
            the same input caps.
        rep_starts: The representative-period start keys selected this
            iteration — the rp-set identity used for convergence.
        solved_caps: The invested capacities READ from this iteration's
            invest-only solve.
        dispatch_cost: The full-year total system cost when this iteration was
            dispatched (keep-best, mature iterations only), else ``None``.
    """

    iteration: int
    input_caps: dict[str, float] | None
    rep_starts: tuple[str, ...]
    solved_caps: dict[str, float]
    dispatch_cost: float | None = None


@dataclass
class NetloadIterResult:
    """Outcome of a net-load iteration run.

    Attributes:
        iterations_run: Number of invest-only solves actually performed.
        converged: Whether the representative set stabilised (an iteration
            re-selected the previous set) within the budget.
        stop_reason: ``"converged"`` (rp set stabilised), ``"bootstrap_only"``
            (``iterations == 0``), or ``"budget_exhausted"`` (ran the full
            adjustment budget without stabilising).
        final_rep_starts: The representative set written to the pinned
            alternative and dispatched for output.
        final_caps: The invested capacities associated with the final set.
        best_cost: The lowest full-year dispatch cost seen (keep-best), else
            ``None``.
        final_cost: The full-year total system cost of the final output
            dispatch.
        alternative_name: The pinned alternative the final set lives in.
        trajectory: Per-iteration :class:`NetloadIterRecord` list.
    """

    iterations_run: int
    converged: bool
    stop_reason: str
    final_rep_starts: tuple[str, ...]
    final_caps: dict[str, float]
    best_cost: float | None
    final_cost: float
    alternative_name: str
    trajectory: list[NetloadIterRecord] = field(default_factory=list)


def _guard_no_timed_energy_margin(url: str, scenario: str) -> None:
    """Fail closed when the scenario has an ACTIVE timed per-cell adder.

    The ``energy_margin`` calibrator's ``pdt_energy_margin_adder`` places
    demand margin at specific ``(period, time)`` representative CELLS.
    Re-selecting the representative periods between iterations moves those
    cells, stranding the adder, so net-load iteration is mutually exclusive
    with an active timed adder.  A node whose ``energy_margin_method`` resolves
    to ``inflow_adder`` AND whose ``energy_margin_adder`` is a 2-D
    (``period -> time -> value``) map triggers a clear
    error.  A scalar (uniform) or 1-D (period-only) adder is grid-independent
    and allowed; an adder whose method is not ``inflow_adder`` is inert and
    ignored.  The values are the scenario's own (of its highest alternative).
    """
    adder, method = ("node", "energy_margin_adder"), ("node", "energy_margin_method")
    data = load_when_free(as_db_url(url), scenario, wait=LONG_WAIT, parameters=[adder, method], classes=["node"])
    methods = explicit_values(data, *method)
    for (node,), value in explicit_values(data, *adder).items():
        if (
            methods.get((node,)) == "inflow_adder"
            and isinstance(value, MapValue)
            and any(isinstance(inner, MapValue) for inner in value.values)
        ):
            raise NetloadIterError(
                f"Scenario '{scenario}' has an ACTIVE timed per-cell "
                f"energy_margin_adder on node '{node}' "
                f"(period -> time Map with method 'inflow_adder'). Net-load "
                f"iteration re-selects representative periods each round, "
                f"which would strand the per-cell adder — the two features "
                f"are mutually exclusive. Use a scalar (uniform) adder, or "
                f"run the net-load iteration without the timed margin."
            )


def _solves_of_scenario(url: str, scenario: str) -> list[SolveInfo]:
    """The solves that *scenario* runs, in order."""
    return solves_of(load_when_free(as_db_url(url), scenario, wait=LONG_WAIT, parameters=SOLVE_PARAMETERS, classes=["model", "solve"]))


def _full_chain_solves(url: str, scenario: str) -> list[str]:
    """Return the scenario's ordered ``model.solves`` names (the full chain)."""
    return [si.name for si in _solves_of_scenario(url, scenario)]


def _write_solves_override_alt(
    url: str, scenario: str, solves: list[str], alt_name: str
) -> None:
    """Set ``model.solves`` = *solves* in a top-of-stack override alternative, in one commit.

    Gives every ``model`` entity the list (it replaces that of an earlier solve) in an alternative of its own, on top of
    *scenario*'s stack so that its value WINS over the baseline solve list.  When the database has no ``model`` entity (the
    auto-wired single-solve case) there is nothing to override, so the natural single solve runs and the override is skipped.
    """
    models = load_when_free(as_db_url(url), wait=LONG_WAIT, alternatives="all", parameters="names", classes=["model"]).entities("model")
    if not models:
        return
    changes: list[Change] = [AddAlternative(alt_name, SOLVES_OVERRIDE_DESCRIPTION), AddToScenario(scenario, alt_name, on_top=True)]
    changes += [SetValue("model", model, "solves", alt_name, ArrayValue("i", "str", list(solves))) for model in models]
    write_input(url, changes, f"Net-load iteration: the solves {', '.join(solves)}", wait=LONG_WAIT)


def _solves_override_alt(config: "NetloadIterConfig") -> str:
    """The name of the run's ``model.solves`` override alternative."""
    return f"{config.alternative_name}{SOLVES_SUFFIX}"


def _remove_left_overrides(url: str, config: "NetloadIterConfig") -> None:
    """Remove the ``model.solves`` overrides that killed iterations left in the scenario, also those of another selection, and one
    of the name that this run writes: with one of them the scenario runs only some of its solves.

    Its description says that an override is the tool's.  FlexTool 4.9.0 gave none, so an alternative ``X_solves`` without a
    description that sets the solves, where X is a selection of the tools, may be one or the user's: a ``NetloadIterError``, as for
    an alternative of the user's that this run would write to.  Nothing is changed then."""
    data = load_when_free(as_db_url(url), wait=LONG_WAIT, alternatives="all", classes=["model", "timeset"],
                          parameters=[("model", "solves"), ("timeset", "representative_period_weights")])
    descriptions, own = data.whole.details.alternative_descriptions, _solves_override_alt(config)
    lists = {value.alternative: value.value for value in data.values("model", "solves")}
    left: list[str] = []
    for name in dict.fromkeys((*data.whole.scenarios.get(config.scenario, ()), own)):
        if name not in data.alternatives or not name.endswith(SOLVES_SUFFIX):
            continue
        description = descriptions.get(name)
        if description == SOLVES_OVERRIDE_DESCRIPTION:
            left.append(name)
        elif not description and name in lists and has_selection(data, name.removesuffix(SOLVES_SUFFIX)):
            raise NetloadIterError(
                f"The alternative '{name}' sets the solves that the model runs to: {_listed(lists[name])}.  It may be left from a "
                f"net-load iteration of an earlier FlexTool that was stopped before its end; a scenario with it runs only these solves.  "
                f"If you did not make it, remove it from the database.  If it is yours, give it another name, one that does not end "
                f"with '{SOLVES_SUFFIX}'.  Then start the iteration again.  Nothing was changed.")
        elif name == own:
            raise NetloadIterError(
                f"The database has an alternative '{name}' that is not of the net-load iteration, which needs this name while it runs.  "
                "Give yours another name, or give the iteration another one with --alternative-name.  Nothing was changed.")
    if left:
        write_input(url, [RemoveAlternative(name) for name in left], "Net-load iteration: the solves of the scenario again", wait=LONG_WAIT)
        for name in left:
            print(f"Removed the alternative '{name}': a net-load iteration that was stopped before its end had left it, and a scenario "
                  f"with it ran only these solves: {_listed(lists.get(name))}.", flush=True)


def _listed(solves: object) -> str:
    return ", ".join(map(str, solves.values)) if isinstance(solves, ArrayValue) else "(no list of solves)"


def _remove_solves_override_alt(url: str, alt_name: str, wait: float | Wait) -> None:
    """Remove the ``model.solves`` override alternative *alt_name* — its value and its scenario links go with it —
    so the scenario runs its own solve chain again.  Nothing to do when it is not there."""
    write_input(url, [RemoveAlternative(alt_name)], "Net-load iteration: the solves of the scenario again", wait=wait)


def _read_rep_starts(url: str, timeset_name: str, alternative_name: str) -> tuple[str, ...]:
    """Read the selected representative-period start keys (the rp-set identity).

    The ``timeset_duration`` Map the selector writes is keyed by representative
    period START timestep; its ordered index IS the representative set.  Read
    it back from the pinned ``(timeset, alternative)`` so the driver can detect
    when a re-selection reproduces the previous set (convergence).
    """
    data = load_when_free(as_db_url(url), wait=LONG_WAIT, alternatives="all", parameters=[("timeset", "timeset_duration")],
                          classes=["timeset"])
    for stored in data.values("timeset", "timeset_duration"):
        if (stored.entity, stored.alternative) == ((timeset_name,), alternative_name):
            if isinstance(stored.value, UnreadValue):
                stored.value.refuse()
            return tuple(map(str, stored.value.indexes))
    return ()


@dataclass
class _Progress:
    """How far an iteration has come, for its end before its time."""

    #: A record for each iteration whose investment solve can be trusted.
    trajectory: list[NetloadIterRecord] = field(default_factory=list)
    #: The selection that the pinned alternative has.
    selection: IterationInDatabase = field(default_factory=IterationInDatabase)
    #: The override of the solves, which is written before each solve; the numbers are of the solves.
    override: IterationInDatabase = field(default_factory=IterationInDatabase)


def _select(
    url: str, config: NetloadIterConfig, solved_caps: dict[str, float] | None, k: int, progress: _Progress
) -> tuple[str, ...]:
    """Run the net-load selection of iteration *k* into the pinned alternative, on top of the scenario's stack; return its set.

    Always passes the PINNED ``alternative_name`` and restricts the
    ``period_timeset`` repoint to the invest solves (so only the invest pass
    runs on the representative timeset; the dispatch keeps its full-year
    timeset).  Returns the selected representative-period start keys.  The first
    selection (without *solved_caps*) warns of other scenarios with the alternative.
    """
    with progress.selection.written(k):
        timeset_name = preprocess_representative_periods(
            url,
            scenario_name=config.scenario,
            n_rp=config.n_rp,
            period_length=config.period_length,
            netload_clustering=True,
            vre_penetration=config.vre_penetration,
            solved_caps=solved_caps,
            alternative_name=config.alternative_name,
            solves=list(config.invest_solves),
            add_to_scenario=True,
            warn=solved_caps is None,
            wait=LONG_WAIT,
        )
    return _read_rep_starts(url, timeset_name, config.alternative_name)


def _solve_once(
    url: str,
    config: NetloadIterConfig,
    progress: _Progress,
    *,
    solves: list[str],
    required: tuple[str, ...],
    cache_tag: str,
) -> Path:
    """Write the solves override, run one fail-closed solve, return assess_dir.

    *cache_tag* names the per-solve basis-cache dir; a fresh (cold) dir per
    solve is used unless ``warm_start`` opts into one shared dir.
    """
    if (reason := stop_requested()) is not None:
        raise NetloadIterError(f"stopped before the solve of {solves} ({reason})")
    with progress.override.written(len(progress.trajectory)):
        _write_solves_override_alt(url, config.scenario, solves, _solves_override_alt(config))
    cache_dir = config.work_dir / (
        "warm_shared" if config.warm_start else f"cache_{cache_tag}"
    )
    run = run_solve(
        url,
        config.scenario,
        work_dir=config.work_dir,
        out_root=config.out_root,
        out_subdir=config.out_subdir,
        cache_dir=cache_dir,
        launcher="netload",
        solver_config_dir=config.solver_config_dir,
    )
    outcome = assess_solve(
        run.assess_dir,
        exit_code=run.returncode,
        required_outputs=list(required),
    )
    if not outcome.succeeded:
        if (reason := stop_requested()) is not None:
            raise NetloadIterError(f"stopped during the solve of {solves} ({reason})")
        raise NetloadIterError(
            f"solve of {solves} for scenario '{config.scenario}' not "
            f"trusted: {outcome.reason}"
        )
    return run.assess_dir


def run_netload_iteration(
    url: str, config: NetloadIterConfig
) -> NetloadIterResult:
    """Run the net-load representative-period iteration for *config.scenario*.

    See the module docstring for the loop shape.  Raises
    :class:`NetloadIterError` on an active timed energy-margin adder (the
    mutual-exclusion guard) or any untrusted iteration solve (fail-closed).
    The ``model.solves`` override alternative is removed at the end, also on a
    failure: the scenario's stack keeps only the representative-period
    alternative.

    A database that another program is using is waited for :data:`LONG_WAIT`, by
    each read and write.  When the run does not finish after its first solve (a
    failed solve, a database that is lost, Ctrl+C, a stop), the iterations so far
    are saved (:func:`_save_iterations`) and the ``NetloadIterError`` says where;
    the database keeps the selection that was written last.  Before the first
    selection is written, the ``FlexToolConfigError`` of the read or write is
    raised as it is.
    """
    if chooses_values(url_filters(as_db_url(url))):
        raise NetloadIterError(
            "The address of the database has a scenario or alternative filter, which hides the alternative that the "
            "net-load iteration writes. Give the address without the filter; the scenario is an argument of its own.")
    _remove_left_overrides(url, config)     # (before the solves are read)
    if not config.invest_solves:
        config = replace(config, invest_solves=_invest_solves(url, config.scenario))
    # Fail closed BEFORE any solve if a timed per-cell adder is active.
    _guard_no_timed_energy_margin(url, config.scenario)
    progress = _Progress()
    try:
        result = _iterations(url, config, progress)
    except BaseException as exc:
        if not (progress.selection.any or progress.override.any):   # nothing was written: there is nothing to put right
            raise
        told = _end_unfinished(url, config, progress, exc)
        if isinstance(exc, (NetloadIterError, FlexToolConfigError, KeyboardInterrupt)):
            raise NetloadIterError(told) from exc
        print(told, file=sys.stderr, flush=True)    # (a fault of the program keeps its traceback)
        raise
    # The solves override only steers this run's solves: the scenario keeps
    # its own chain after it, whether the run succeeded or failed.
    try:
        _remove_solves_override_alt(url, _solves_override_alt(config), LONG_WAIT)
    except (FlexToolConfigError, KeyboardInterrupt) as exc:
        raise NetloadIterError(
            f"The net-load iteration finished, and its representative periods are in the alternative '{config.alternative_name}'.\n"
            f"{_solves_not_taken_back(config, reason_of(exc))}") from exc
    remove_left(config.iterations_file)
    return result


def _solves_not_taken_back(config: NetloadIterConfig, reason: str) -> str:
    return (f"The alternative '{_solves_override_alt(config)}', which chooses the solves of the iteration, could not be removed: {reason}  "
            f"If the scenario '{config.scenario}' has it, remove it before you run the scenario.")


def _end_unfinished(url: str, config: NetloadIterConfig, progress: _Progress, why: BaseException) -> str:
    """Save the iterations of the run that ends with *why*, remove its override of the solves (the scenario would go on running
    the solves of the iteration only), and tell it."""
    def save() -> str | None:
        if not progress.trajectory:
            return None
        return (f"What the {len(progress.trajectory)} iteration(s) so far gave (representative periods, capacities) is "
                f"{_save_iterations(config, progress.trajectory)}.")

    def restore(wait: float | Wait) -> None:
        if progress.override.any:
            _remove_solves_override_alt(url, _solves_override_alt(config), wait)

    selection = (f"The representative periods of {progress.selection} were the last ones written to the alternative "
                 f"'{config.alternative_name}'." if progress.selection.any else "")
    return end_unfinished(why, save=save, restore=restore, restored=lambda: selection,
                          not_restored=lambda reason: f"{_solves_not_taken_back(config, reason)}\n{selection}".rstrip())


def _save_iterations(config: NetloadIterConfig, trajectory: list[NetloadIterRecord]) -> str:
    """Save what the solves of the iterations gave (:data:`ITERATIONS_COLUMNS`) in the file of *config* and say where it is: the
    representative periods, the capacities, and the full-year cost where it was solved."""
    rows: list[tuple] = []
    for record in trajectory:
        rows += [(record.iteration, "representative_period", start, "") for start in record.rep_starts]
        rows += [(record.iteration, "capacity", unit, value) for unit, value in sorted(record.solved_caps.items())]
        if record.dispatch_cost is not None:
            rows.append((record.iteration, "full_year_cost", "", record.dispatch_cost))
    return save_rows(config.iterations_file, ITERATIONS_COLUMNS, rows)


def _iterations(url: str, config: NetloadIterConfig, progress: _Progress) -> NetloadIterResult:
    """The selections and solves of :func:`run_netload_iteration`; the *progress* gets a record for each solved iteration."""
    trajectory = progress.trajectory
    dispatch_solves = (
        config.dispatch_solves
        if config.dispatch_solves is not None
        else _full_chain_solves(url, config.scenario)
    )

    prev_starts: tuple[str, ...] | None = None
    caps: dict[str, float] = {}
    best_cost: float | None = None
    best_input_caps: dict[str, float] | None = None
    best_k = 0
    best_starts: tuple[str, ...] | None = None
    best_caps: dict[str, float] | None = None
    converged = False
    stop_reason = "bootstrap_only" if config.iterations == 0 else "budget_exhausted"
    iterations_run = 0
    last_starts: tuple[str, ...] = ()

    for k in range(config.iterations + 1):
        input_caps = None if k == 0 else dict(caps)
        print(
            f"====== netload[{config.scenario}] iteration "
            f"{k}/{config.iterations} — "
            f"{'bootstrap (demand-match caps)' if k == 0 else 'fed-back caps'} "
            f"======",
            flush=True,
        )

        rep_starts = _select(url, config, input_caps, k, progress)
        if k == 0:
            set_aside(config.iterations_file)
        last_starts = rep_starts

        # Convergence: a re-selection reproducing the previous set means the
        # fixed point is reached — stop before spending another solve.
        if prev_starts is not None and rep_starts == prev_starts:
            converged = True
            stop_reason = "converged"
            print(
                f"------ iteration {k}: representative set unchanged "
                f"({len(rep_starts)} periods) — converged ------",
                flush=True,
            )
            break

        # Invest-only pass: read the fleet this representative set invests in.
        assess_dir = _solve_once(
            url,
            config,
            progress,
            solves=list(config.invest_solves),
            required=_INVEST_REQUIRED,
            cache_tag=f"invest_{k}",
        )
        caps = read_unit_capacity_total(assess_dir)
        iterations_run += 1

        record = NetloadIterRecord(iteration=k, input_caps=input_caps, rep_starts=rep_starts, solved_caps=dict(caps))
        trajectory.append(record)
        # Keep-best dispatches only MATURE iterations (k >= 1); the bootstrap's
        # default-cap investments are known-bad and never dispatched.
        if config.keep_best and k >= 1:
            d_assess = _solve_once(
                url,
                config,
                progress,
                solves=list(dispatch_solves),
                required=_DISPATCH_REQUIRED,
                cache_tag=f"dispatch_{k}",
            )
            dispatch_cost = record.dispatch_cost = read_total_system_cost(d_assess)
            if best_cost is None or dispatch_cost < best_cost:
                best_cost = dispatch_cost
                best_input_caps, best_k = input_caps, k
                best_starts = rep_starts
                best_caps = dict(caps)
            print(
                f"------ iteration {k}: full-year cost {dispatch_cost:.4f} M€ "
                f"(best {best_cost:.4f} M€) ------",
                flush=True,
            )

        prev_starts = rep_starts

    # Choose the final representative set: the keep-best winner if one was
    # dispatched cheaper, else the last-selected set.
    if config.keep_best and best_starts is not None:
        final_starts = best_starts
        final_caps = dict(best_caps) if best_caps is not None else {}
        # Re-materialise the winning set deterministically by re-selecting with
        # the same input caps that produced it (idempotent when it is already
        # the current pinned set).
        reproduced = _select(url, config, best_input_caps, best_k, progress)
        if reproduced != final_starts:
            raise NetloadIterError(
                "keep-best re-selection did not reproduce the winning "
                f"representative set (expected {final_starts}, got "
                f"{reproduced}); net-load selection is expected to be a "
                "deterministic function of the fed-back caps."
            )
    else:
        final_starts = last_starts
        final_caps = dict(caps)

    # One final DISPATCH on the chosen set for output.
    print(
        f"====== netload[{config.scenario}] final dispatch on "
        f"{len(final_starts)} representative periods ======",
        flush=True,
    )
    final_assess = _solve_once(
        url,
        config,
        progress,
        solves=list(dispatch_solves),
        required=_DISPATCH_REQUIRED,
        cache_tag="final",
    )
    final_cost = read_total_system_cost(final_assess)

    print(
        f"====== netload[{config.scenario}] finished: {stop_reason} "
        f"(converged={converged}), {iterations_run} invest solve(s), "
        f"final cost {final_cost:.4f} M€ ======",
        flush=True,
    )

    return NetloadIterResult(
        iterations_run=iterations_run,
        converged=converged,
        stop_reason=stop_reason,
        final_rep_starts=final_starts,
        final_caps=final_caps,
        best_cost=best_cost,
        final_cost=final_cost,
        alternative_name=config.alternative_name,
        trajectory=trajectory,
    )


def _invest_solves(url: str, scenario: str) -> list[str]:
    """The solves of the *scenario* that have ``invest_periods``; an error when there is none."""
    infos = _solves_of_scenario(url, scenario)
    investing = [info.name for info in infos if info.has_invest_periods]
    if not investing:
        raise NetloadIterError(
            f"No invest solve found for scenario '{scenario}': none of its "
            f"solves {[info.name for info in infos]} carry a non-empty "
            f"invest_periods, and --invest-solves was not given."
        )
    return investing


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the net-load iteration CLI."""
    parser = argparse.ArgumentParser(
        prog="flextool.representative_periods.netload_iterate",
        description=(
            "Iterate net-load representative-period selection, feeding each "
            "iteration's solved investment capacities back into the next "
            "selection until the representative set stabilises."
        ),
    )
    parser.add_argument("db", help="SpineDB URL (or path) of the model.")
    parser.add_argument("scenario", help="Scenario (model instance) to run.")
    parser.add_argument("--n-rp", type=int, required=True, dest="n_rp",
                        help="Number of representative periods to select.")
    parser.add_argument("--period-length", type=int, required=True,
                        dest="period_length",
                        help="Timesteps per representative period.")
    parser.add_argument("--iterations", type=int, required=True,
                        help="Adjustment iterations after the bootstrap "
                             "(0 = bootstrap-only).")
    parser.add_argument("--invest-solves", type=str, default=None,
                        dest="invest_solves",
                        help="Comma-separated invest solve name(s) for the "
                             "invest-only pass. Omitted → auto-detect solves "
                             "with a non-empty invest_periods.")
    parser.add_argument("--dispatch-solves", type=str, default=None,
                        dest="dispatch_solves",
                        help="Comma-separated dispatch solve name(s) for the "
                             "full-year pass. Omitted → the scenario's full "
                             "original model.solves chain.")
    parser.add_argument("--vre-penetration", type=float, default=1.0,
                        dest="vre_penetration",
                        help="Energy-share target for the bootstrap "
                             "demand-match caps (default 1.0).")
    parser.add_argument("--keep-best", action="store_true", dest="keep_best",
                        help="Dispatch each mature iteration and keep the "
                             "lowest full-year-cost representative set.")
    parser.add_argument("--warm-start", action="store_true", dest="warm_start",
                        help="Share one basis cache across all solves (faster "
                             "but only safe on a stable grid; OFF by default "
                             "because the grid changes each iteration).")
    parser.add_argument("--work-dir", type=Path, default=Path("netload_work"),
                        dest="work_dir",
                        help="Working directory for the per-iteration solves.")
    parser.add_argument("--output-location", type=Path,
                        default=Path("netload_out"), dest="out_root",
                        help="Output-location root for the solve outputs.")
    parser.add_argument("--output-subdir", type=str, default=None, dest="out_subdir",
                        help="The result folder of the solves under output_parquet/ "
                             "(default: the scenario name).")
    parser.add_argument("--alternative-name", type=str, default=None,
                        dest="alternative_name",
                        help="Override the pinned output alternative name "
                             "(default: netload_<n_rp>rp_<PL>h). Scenarios "
                             "that share an alternative share its periods: "
                             "give each its own name.")
    parser.add_argument("--solver-config-dir", type=Path, default=None, action="append",
                        dest="solver_config_dir", metavar="PATH",
                        help="A folder of the solver option files (highs.opt, gurobi.opt, ...) for each solve (passed on as --solver-config-dir); repeat the flag for several folders, highest first (each solver's file comes from the first folder that has it). Default: each solve finds the folders itself (FLEXTOOL_SOLVER_CONFIG_DIR, next to the input database, its project and workspace).")
    return parser


def _split(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [s.strip() for s in value.split(",") if s.strip()]


def main(argv: list[str] | None = None) -> int:
    """Run the net-load iteration from the command line.

    Returns 0 on success; on a :class:`NetloadIterError` (fail-closed solve, the
    timed-adder guard, a filtered address, a stop or Ctrl+C) and on a database that cannot be
    read or written prints the reason to stderr and returns 1.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    refuse_nodal_file(args.db)
    url = as_db_url(args.db)

    alternative_name = args.alternative_name or (
        f"netload_{args.n_rp}rp_{args.period_length}h"
    )
    config = NetloadIterConfig(
        n_rp=args.n_rp,
        period_length=args.period_length,
        iterations=args.iterations,
        scenario=args.scenario,
        invest_solves=_split(args.invest_solves),
        dispatch_solves=_split(args.dispatch_solves),
        work_dir=Path(args.work_dir),
        out_root=Path(args.out_root),
        out_subdir=args.out_subdir,
        alternative_name=alternative_name,
        vre_penetration=args.vre_penetration,
        keep_best=args.keep_best,
        warm_start=args.warm_start,
        solver_config_dir=tuple(args.solver_config_dir) if args.solver_config_dir else None,
    )

    try:
        result = run_netload_iteration(url, config)
    except (NetloadIterError, FlexToolConfigError, SpineDBAPIError) as exc:
        print(f"net-load iteration failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("net-load iteration failed: stopped with Ctrl+C before it wrote a selection", file=sys.stderr)
        return 1

    print(
        f"\nNet-load iteration finished: {result.stop_reason} "
        f"(converged={result.converged}), "
        f"{result.iterations_run} invest solve(s).\n"
        f"  Representative set ({len(result.final_rep_starts)}): "
        f"{list(result.final_rep_starts)}\n"
        f"  Alternative: '{result.alternative_name}'\n"
        f"  Final full-year cost: {result.final_cost:.4f} M€"
        + (
            f"  (best iterated: {result.best_cost:.4f} M€)"
            if result.best_cost is not None
            else ""
        )
    )
    return 0


__all__ = [
    "NetloadIterConfig",
    "NetloadIterError",
    "NetloadIterRecord",
    "NetloadIterResult",
    "build_parser",
    "main",
    "run_netload_iteration",
]


if __name__ == "__main__":
    from flextool.cli._console import run_tool

    run_tool(main)
