"""Per-solve parameter accessors: whether a solve is an investment solve, and :class:`_SolveAccessors` (a mixin of
:class:`~flextool.engine.input._solve_config.SolveConfig`) that resolves the authored ``solve`` parameters of one
solve (decomposition, scaling, investment branching, realization method, detail reduction, Benders settings) and
checks ``invest_solve_branching_method``.  The public names are re-exported by ``_solve_config``."""
from __future__ import annotations

import re

from flextool.engine.input._solve_state import FlexToolConfigError

#: The values of ``solve.reduce_unit_detail_method`` / ``solve.reduce_system_detail_method`` /
#: ``solve.reduce_network_detail_method`` the engine accepts: the value lists ``reduce_unit_detail_methods`` /
#: ``reduce_system_detail_methods`` / ``reduce_network_detail_methods`` (pinned against the schema by
#: tests/engine/test_reduce_detail.py).
REDUCE_UNIT_DETAIL_METHODS: tuple[str, ...] = (
    "none", "integers", "integers_ramps", "integers_min_limits", "integers_ramps_min_limits", "online",
    "online_ramps")
REDUCE_SYSTEM_DETAIL_METHODS: tuple[str, ...] = (
    "none", "reserves", "inertia", "non_synchronous", "inertia_non_synchronous",
    "reserves_inertia_non_synchronous")
REDUCE_NETWORK_DETAIL_METHODS: tuple[str, ...] = (
    "none", "whole_units", "n_1", "whole_units_n_1", "dc_power_flow", "whole_units_dc_power_flow")
#: The members of ``solve.n_1_solve_method`` (value list ``n_1_solve_methods``), the default first.
N_1_SOLVE_METHODS: tuple[str, ...] = ("automatic", "all_constraints", "violated_constraints")

#: The members of ``solve.invest_solve_branching_method`` (value list ``invest_solve_branching_methods``, data version
#: 84), the default first: which decisions of an investment solve are shared across its forecasts.
INVEST_SOLVE_BRANCHING_METHODS: tuple[str, ...] = (
    "operations_only", "investments_after_reveal_period", "investments_at_reveal_period")


def solve_decides_investments(solve_cfg, solve: str) -> bool:
    """Whether *solve* authors investment decisions: ``invest_periods`` or ``realized_invest_periods`` non-empty
    (the test of the rolling-invest warning in ``_recursive_solve``)."""
    if (getattr(solve_cfg, "invest_periods", None) or {}).get(solve):
        return True
    return bool((getattr(solve_cfg, "realized_invest_periods", None) or {}).get(solve))


def is_investment_solve(solve_cfg, solve: str) -> bool:
    """Whether *solve* is an investment solve: it decides investments (:func:`solve_decides_investments`) and is not
    rolling (the rolls of a rolling solve build no investment).  A solve of a 2-D period map is one when its own
    rows are.  Every other solve is a dispatch solve."""
    return (solve_decides_investments(solve_cfg, solve)
            and (getattr(solve_cfg, "solve_modes", None) or {}).get(solve) != "rolling_window")


class _SolveAccessors:
    """:class:`~flextool.engine.input._solve_config.SolveConfig` methods that resolve one solve's parameters."""

    # ------------------------------------------------------------------
    # v60/v62 per-solve decomposition accessors
    # ------------------------------------------------------------------

    def decomposition_for(self, solve_name: str) -> str:
        """Resolve the decomposition scheme for *solve_name*.

        Returns ``"benders"`` only when the solve explicitly authors
        ``solve.decomposition = benders``; everything else (unset, the
        schema default ``"none"``, blank, or any unrecognised value)
        resolves to ``"none"`` (monolithic).  Recognised values are
        normalised to lower-case so authoring case does not matter.
        """
        raw = self.decomposition.get(solve_name)
        if raw is None:
            return "none"
        value = str(raw).strip().lower()
        return "benders" if value == "benders" else "none"

    def scaling_for(self, solve_name: str) -> str | None:
        """Resolve the autoscaler scaling mode authored on *solve_name*.

        Returns the normalised lower-case mode string (one of
        ``off`` / ``solver_only`` / ``basic`` / ``full``) when the solve
        explicitly authors ``solve.scaling``; returns ``None`` when the
        parameter is absent, blank, or unrecognised so the caller falls
        back to the run-time ``--scaling`` / ``FLEXTOOL_SCALING``
        override or the engine default (``full``).  Authoring case does
        not matter.
        """
        raw = self.scaling.get(solve_name)
        if raw is None:
            return None
        value = str(raw).strip().lower()
        return value if value in (
            "off", "solver_only", "basic", "full"
        ) else None

    def invest_branching_method_for(self, solve_name: str) -> str:
        """Resolve ``solve.invest_solve_branching_method`` for *solve_name*: a member of
        :data:`INVEST_SOLVE_BRANCHING_METHODS`.  Absent, blank or unknown -> ``"operations_only"``, the shipped
        default (like every ``solve`` parameter of this class, the definition default is not read), and so is every
        value of a solve that runs ``deterministic`` (:attr:`deterministic_branches`: it has no forecasts left).
        Authoring case is ignored.  ``_invest_branching_raw_guard`` refuses an unknown value before the solve runs, and
        :meth:`check_invest_branching` a value on a dispatch solve or on a solve without ``stochastic_branches``."""
        raw = None if solve_name in self.deterministic_branches else self.invest_solve_branching_method.get(solve_name)
        value = "" if raw is None else str(raw).strip().lower()
        return value if value in INVEST_SOLVE_BRANCHING_METHODS else INVEST_SOLVE_BRANCHING_METHODS[0]

    def recourse_invest(self, solve_name: str) -> bool:
        """Whether the investments of *solve_name* branch after its reveal (``investments_after_reveal_period`` or
        ``investments_at_reveal_period``): the model's recourse switch, emitted as
        ``solve_data/stochastic_invest_method.csv`` (``recourse`` / ``none``) and read back by
        ``_derived._scope._recourse_invest_active``."""
        return self.invest_branching_method_for(solve_name) != INVEST_SOLVE_BRANCHING_METHODS[0]

    def reveal_period(self, solve_name: str) -> str | None:
        """The period where the fan of *solve_name* opens: the first period, in the solve's period order
        (``timesets_used_by_solves``), of a forecast row (``realized`` other than ``yes``) of its
        ``stochastic_branches``.  ``None`` without a forecast row.  A row period the solve does not have comes after
        the solve's own periods, in row order."""
        rows = self.stochastic_branches.get(solve_name) or []
        periods = list(dict.fromkeys(str(row[0]) for row in rows
                                     if not (len(row) > 3 and str(row[3]).strip().lower() == "yes")))
        if not periods:
            return None
        order = [str(p) for p, _ts in self.timesets_used_by_solves.get(solve_name, [])]
        return min(periods, key=lambda p: (order.index(p), 0) if p in order else (len(order), periods.index(p)))

    def invest_tie_periods_for(self, solve_name: str) -> list[tuple[str, str]]:
        """The periods whose investment decisions *solve_name* shares across its forecasts as one decision of every
        branch copy, as ``(p, p)`` tuples: the reveal period under ``investments_after_reveal_period``, none
        otherwise.  Under ``operations_only`` the investments are on the real period names (one decision by
        construction); under ``investments_at_reveal_period`` every forecast invests on its own from the reveal
        period on.  The periods before the reveal have one copy each.  Emitted as
        ``solve_data/pd_non_anticipativity_invest_periods.csv`` (``_per_solve.emit_per_solve_sets``)."""
        if self.invest_branching_method_for(solve_name) != "investments_after_reveal_period":
            return []
        reveal = self.reveal_period(solve_name)
        return [] if reveal is None else [(reveal, reveal)]

    def per_forecast_invest_periods(self, solve_name: str) -> list[str]:
        """The periods of *solve_name* (in its period order, ``timesets_used_by_solves``) whose investments are per
        forecast branch, so cannot be realized: those after the reveal period under
        ``investments_after_reveal_period``, the reveal period and later ones under ``investments_at_reveal_period``,
        none under ``operations_only`` or without a reveal period the solve has."""
        method = self.invest_branching_method_for(solve_name)
        if method == INVEST_SOLVE_BRANCHING_METHODS[0]:
            return []
        reveal = self.reveal_period(solve_name)
        order = [str(p) for p, _ts in self.timesets_used_by_solves.get(solve_name, [])]
        if reveal is None or reveal not in order:
            return []
        return order[order.index(reveal) + (1 if method == "investments_after_reveal_period" else 0):]

    def operational_window_for(self, solve_name: str) -> list[tuple[str, str]] | None:
        """The operational non-anticipativity window of *solve_name* (``_per_solve.emit_per_solve_sets``):
        ``[]`` for an investment solve (:func:`is_investment_solve`) with ``stochastic_branches``, whose forecasts
        operate each on their own from the reveal (nothing tied); ``None`` for every other solve, which ties the
        storage, units online and reserve of its forecasts over its committed window (the realized-dispatch,
        committed-in-fan and plan steps)."""
        if self.stochastic_branches.get(solve_name) and is_investment_solve(self, solve_name):
            return []
        return None

    def plan_periods_handed(self, upper: str, lower: str) -> frozenset[str]:
        """The periods for which the solve *upper* hands its plans (storage levels; CO2 too, under CO2-H) to the
        solve *lower*: the periods of *upper*'s ``plans_to_lower_solve_periods`` when *lower* is one of the solves
        *upper* contains (``contains_solves``), else none.  Both are complete-solve names (a roll is named by its
        solve, a split solve of a 2-D period map by its own name)."""
        if lower not in (self.contains_solves.get(upper) or ()):
            return frozenset()
        return frozenset(str(period) for _key, period in self.plans_to_lower_solve_periods.get(upper, ()))

    def hands_plans(self, upper: str, period: str, lower: str) -> bool:
        """Whether the solve *upper* hands its plans for *period* to the solve *lower*
        (:meth:`plan_periods_handed`)."""
        return str(period) in self.plan_periods_handed(upper, lower)

    def check_invest_branching(self) -> None:
        """Raise :class:`FlexToolConfigError` naming the solve (the solve the user wrote for a solve of a 2-D period
        map) when ``invest_solve_branching_method`` is set on a solve that is not an investment solve
        (:func:`is_investment_solve`: a rolling solve, or one without ``invest_periods`` /
        ``realized_invest_periods``), when it is set on a solve without ``stochastic_branches``, or when a solve whose
        investments branch realizes a period whose investments are per branch: under
        ``investments_after_reveal_period`` a period after the reveal period, under
        ``investments_at_reveal_period`` the reveal period or a later one.  Over the solves the model runs
        (:meth:`solves_in_run`), after the 2-D map split."""
        problems: list[str] = []
        for s in self.solves_in_run():
            raw = self.invest_solve_branching_method.get(s)
            if raw is None or not str(raw).strip():
                continue
            name = self.map2d_duplicate_of.get(s, (s,))[0]
            method = self.invest_branching_method_for(s)
            if not is_investment_solve(self, s):
                kind = ("it is a rolling solve" if self.solve_modes.get(s) == "rolling_window"
                        else "it has no invest_periods or realized_invest_periods")
                problems.append(
                    f"Solve '{name}' sets invest_solve_branching_method {method}, which applies to investment solves "
                    f"only, but {kind}. Remove invest_solve_branching_method from '{name}': a dispatch solve with "
                    "stochastic_branches is set up with dispatch_realization_method.")
                continue
            if not self.stochastic_branches.get(s):
                problems.append(
                    f"Solve '{name}' sets invest_solve_branching_method {method} but has no stochastic_branches, "
                    "so there is nothing to branch. Add stochastic_branches to the solve, or remove "
                    "invest_solve_branching_method.")
                continue
            branched = set(self.per_forecast_invest_periods(s))
            if not branched:
                continue
            reveal = self.reveal_period(s)
            for par, field_name in (("realized_invest_periods", "realized_invest_periods"),
                                    ("realized_periods", "realized_periods")):
                bad = list(dict.fromkeys(str(t[1]) for t in getattr(self, field_name).get(s, [])
                                         if str(t[1]) in branched))
                if bad:
                    which = ("after the reveal period" if method == "investments_after_reveal_period"
                             else "from the reveal period on")
                    problems.append(
                        f"Solve '{name}' sets invest_solve_branching_method {method}, so its investments "
                        f"{which} ('{reveal}') are per forecast branch, but its {par} include "
                        f"{', '.join(repr(p) for p in bad)}. A per-branch decision cannot be realized: leave "
                        f"{'that period' if len(bad) == 1 else 'those periods'} out of {par}, and realize "
                        f"{'it' if len(bad) == 1 else 'them'} in a later solve.")
        if problems:
            raise FlexToolConfigError(" ".join(problems))

    def dispatch_realization_method_for(self, solve_name: str) -> str:
        """Resolve ``solve.dispatch_realization_method`` for *solve_name*.

        Returns the normalised lower-case member: ``"deterministic"`` or
        ``"within_solve"``.  Absent / blank ->
        ``"deterministic"``, the shipped default: like every ``solve``
        parameter of this class, the definition default is not read, so the
        fall-back is hard-coded.  An unrecognised value also reads
        ``"deterministic"`` here; ``_dispatch_realization_raw_guard`` refuses
        it before the solve runs.  An investment solve (:func:`is_investment_solve`) does not read the
        method: it reads ``"within_solve"`` (it solves its forecasts).  Authoring case is ignored.  Without
        ``stochastic_branches``, ``deterministic`` and ``within_solve`` give
        the same model.
        """
        if is_investment_solve(self, solve_name):
            return "within_solve"
        raw = self.dispatch_realization_method.get(solve_name)
        value = "" if raw is None else str(raw).strip().lower()
        return value if value == "within_solve" else "deterministic"

    def _choice_for(self, solve_name: str, values: dict, param: str, valid: tuple[str, ...]) -> str:
        """The authored ``solve.<param>`` of *solve_name*: its roll suffix stripped, a realization solve mapped to
        its parent (:attr:`realized_dispatch_parent`), absent or blank -> the first of *valid*.  Case and surrounding blanks
        are ignored.  An unknown value raises :class:`FlexToolConfigError` naming the solve and the valid values (a
        typo must not silently run the full model)."""
        base = re.sub(r"_roll_\d+$", "", solve_name)
        owner = self.realized_dispatch_parent.get(base, base)
        owner = re.sub(r"_roll_\d+$", "", owner)
        raw = values.get(owner)
        if raw is None or str(raw).strip() == "":
            return valid[0]
        value = str(raw).strip().lower()
        if value not in valid:
            raise FlexToolConfigError(
                f"solve '{owner}': {param} = '{raw}' is not one of {', '.join(valid)}.")
        return value

    def choices_overridden(self, realization_solve: str) -> list[str]:
        """The choices an author set on the realization solve *realization_solve* that its parent's override (one line per
        parameter whose authored value differs from the parent's): a realization solve uses the parent's detail levels, so that
        its online variables and reserve rows match those of the solve it realizes, and is solved as the parent is.  Empty when
        it sets none, or the same."""
        parent = self.realized_dispatch_parent.get(realization_solve)
        if parent is None:
            return []
        out = []
        same_rows = " (so that its online variables and reserve rows match those of the solve it realizes)"
        for param, values, resolve, why in (
                ("reduce_unit_detail_method", self.reduce_unit_detail_method, self.reduce_unit_detail_for, same_rows),
                ("reduce_system_detail_method", self.reduce_system_detail_method, self.reduce_system_detail_for, same_rows),
                ("reduce_network_detail_method", self.reduce_network_detail_method, self.reduce_network_detail_for, same_rows),
                ("n_1_solve_method", self.n_1_solve_method, self.n_1_solve_method_for, "")):
            raw = values.get(realization_solve)
            if raw is None or str(raw).strip() == "":
                continue
            own, used = str(raw).strip().lower(), resolve(realization_solve)
            if own != used:
                out.append(f"realization solve '{realization_solve}' sets {param} = '{raw}', but it uses "
                           f"'{used}', the value of its parent solve '{parent}'{why}.")
        return out

    def reduce_unit_detail_for(self, solve_name: str) -> str:
        """Resolve ``solve.reduce_unit_detail_method`` for *solve_name* (a roll ``<solve>_roll_N`` and a
        realization solve take the base solve's / the parent's value).  ``"none"`` when not authored."""
        return self._choice_for(solve_name, self.reduce_unit_detail_method, "reduce_unit_detail_method",
                                REDUCE_UNIT_DETAIL_METHODS)

    def reduce_system_detail_for(self, solve_name: str) -> str:
        """Resolve ``solve.reduce_system_detail_method`` for *solve_name*, as :meth:`reduce_unit_detail_for`."""
        return self._choice_for(solve_name, self.reduce_system_detail_method,
                                "reduce_system_detail_method", REDUCE_SYSTEM_DETAIL_METHODS)

    def reduce_network_detail_for(self, solve_name: str) -> str:
        """Resolve ``solve.reduce_network_detail_method`` for *solve_name*, as :meth:`reduce_unit_detail_for`."""
        return self._choice_for(solve_name, self.reduce_network_detail_method,
                                "reduce_network_detail_method", REDUCE_NETWORK_DETAIL_METHODS)

    def n_1_solve_method_for(self, solve_name: str) -> str:
        """Resolve ``solve.n_1_solve_method`` for *solve_name*, as :meth:`reduce_unit_detail_for`; ``"automatic"`` when not
        authored."""
        return self._choice_for(solve_name, self.n_1_solve_method, "n_1_solve_method", N_1_SOLVE_METHODS)

    def rp_storage_window_for(self, solve_name: str) -> "float | None":
        """``solve.representative_period_storage_window`` of *solve_name* (hours), None when not authored (the
        representative-period storage bounds take each block whole).  A value that is not a positive number stops
        the run."""
        raw = self.rp_storage_window.get(solve_name)
        if raw is None or str(raw).strip() == "":
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        if not value > 0.0:
            raise FlexToolConfigError(
                f"solve '{solve_name}': representative_period_storage_window = '{raw}' is not a positive number of "
                "hours (leave it empty to bound each representative block whole).")
        return value

    def benders_config_for(self, solve_name: str) -> tuple[int, float, float]:
        """Resolve ``(max_iter, tol, in_out_weight)`` for *solve_name*.

        Falls back to the schema defaults (50 / 1e-3 / 0.0) for any knob
        the solve does not author.  ``params_to_dict`` stores scalar
        floats as ``str(float)``, so values are coerced through ``float``
        here; ``max_iter`` is additionally rounded to ``int``.  The
        ``in_out_weight`` (default 0.0 = OFF = exact Benders) is the DB
        value; the machine-local ``FLEXTOOL_BENDERS_IN_OUT_WEIGHT`` env
        overrides it downstream in
        :func:`flextool.engine.solve._benders._resolve_benders_in_out_weight`.
        """
        max_iter_raw = self.benders_max_iter.get(solve_name)
        tol_raw = self.benders_tolerance.get(solve_name)
        weight_raw = self.benders_in_out_weight.get(solve_name)
        max_iter = int(float(max_iter_raw)) if max_iter_raw is not None else 50
        tol = float(tol_raw) if tol_raw is not None else 1e-3
        in_out_weight = float(weight_raw) if weight_raw is not None else 0.0
        return max_iter, tol, in_out_weight
