"""The solve-side warning codes of the time windows, part of
:data:`flextool.run_warnings._engine_specs.ENGINE_SPECS`: the storage balance windows (W-0660), the window flow limits
and window_total user constraints (W-0663, W-0664) and the max holding time of a storage (W-0667, W-0668).  Same
rules as the other engine codes."""
from __future__ import annotations

from flextool.run_warnings._engine_topics import _SOLVES, _STORAGE
from flextool.run_warnings.registry import WarningSpec

WINDOW_SPECS: tuple[WarningSpec, ...] = (
    WarningSpec(
        code="W-0660",
        message="storage window continued without its start state in '{solve}'",
        title="Storage balance window starts at the solve's first step",
        topic=_STORAGE,
        body=(
            "These storages (or storage groups) have a `storage_balance_window`, and this solve starts inside a window "
            "that an earlier solve began, but no earlier solve at this nesting level or below handed over the state at "
            "the start of that window (for example the first solve of a nested level, or a solve that continues a "
            "solve with another window length). The window is ended at the state this solve starts from instead: "
            "the part of the window before the solve is not balanced.\n\n"
            "**How to fix:** let the solves of a chain or a nested level start at window boundaries (for example at "
            "midnight for a daily window), or give the solves the same `storage_balance_window`."
        ),
    ),
    WarningSpec(
        code="W-0663",
        message="window of {what} continued without its realised part in '{solve}'",
        title="Window limit starts at the solve's first step",
        topic=_SOLVES,
        body=(
            "These flow groups (`max_window_flow` / `min_window_flow`) or user constraints "
            "(`constraint_period_method` *window_total*) have a window that an earlier solve began, but no earlier "
            "solve at this nesting level or below handed over what it realised of that window (for example the first "
            "solve of a nested level, or a solve that continues a solve with another window length). The window is "
            "limited from this solve's first step instead: the part of the window before the solve is not counted.\n\n"
            "**How to fix:** let the solves of a chain or a nested level start at window boundaries (for example at "
            "midnight for a daily window), or give the solves the same window length."
        ),
    ),
    WarningSpec(
        code="W-0664",
        message="window of {what} realised in part without its end in '{solve}'",
        title="Window limit: a solve realises part of a window it does not see to the end",
        topic=_SOLVES,
        body=(
            "This solve realises time steps of a window of these flow groups or user constraints, but the window ends "
            "after the solve's last time step, so the solve has no row for it: the realised part is limited only by "
            "the solve that ends the window, which counts it (and can be infeasible when this part already breaks "
            "the limit).\n\n"
            "**How to fix:** let a rolling solve's `rolling_solve_horizon` reach the end of every window that a roll "
            "realises (a horizon of at least `rolling_solve_jump` plus the window length does), and let the solves "
            "of a chain end at window boundaries."
        ),
    ),
    WarningSpec(
        code="W-0667",
        message="max holding time with charging and discharging in the same step in '{solve}'",
        title="Max holding time: charge and discharge may flow in the same step",
        topic=_STORAGE,
        body=(
            "These storages have `storage_max_advance_time` or `storage_max_delay_time` (their own or a group's), "
            "and their charge and discharge can both flow in the same time step: a `node_is_the_storage` storage "
            "with more than one flow in and out, or a built-in storage with `charge_discharge_method` "
            "`simultaneous_allowed`. Charging and discharging at once renews the holding window, so shifted energy "
            "can stay longer than the holding time (in tests 2–23 % more value from the shift for short holding "
            "times). A group with a holding time whose storages exchange energy (a unit or connection from one of them "
            "to another) is named too: the transfer leaves one storage and enters the other, which renews the "
            "group's windows the same way.\n\n"
            "**How to fix:** use a built-in storage with `charge_discharge_method` `combined_limit` (the default, "
            "removes nearly all of it) or `exclusive_mip` (removes all of it, an integer variable per step), or "
            "connect a `node_is_the_storage` storage with one connection whose `transfer_method` is `exclusive_mip`; "
            "connect the storages of a holding-time group to other nodes, not to each other."
        ),
    ),
    WarningSpec(
        code="W-0668",
        message="max holding time continued without history in '{solve}'",
        title="Max holding time: the deviation carried in is treated as just shifted",
        topic=_STORAGE,
        body=(
            "These storages have a max holding time, and this solve continues their state from an earlier solve that "
            "handed over no holding history for them (for example an earlier solve without the holding time). Their "
            "carried deviation from the baseline is treated as shifted just before this solve: it must be paid back "
            "within the holding time from the start of the solve.\n\n"
            "**How to fix:** give the solves the same `storage_max_advance_time` / `storage_max_delay_time`."
        ),
    ),
)
