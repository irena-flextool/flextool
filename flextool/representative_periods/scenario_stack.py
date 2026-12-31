"""Append an alternative onto a scenario's alternative stack.

A FlexTool scenario is defined by an *ordered* list of alternatives via the
``scenario_alternative`` relationship: each link carries a ``rank`` (integer,
higher = applied later, so a higher-rank alternative overrides the values of
lower-rank ones).  The representative-periods pre-processor writes its results
into a fresh RP alternative, but that alternative only influences a solve once
it is part of the scenario's alternative stack.

:func:`add_alternative_to_scenario` appends the RP alternative at the TOP of a
scenario's stack (the highest rank, so it wins over the baseline
``period_timeset``), computing the next rank from the scenario's existing max.
It is idempotent — an alternative already in the stack is left untouched.  The
net-load iteration does the same within the write of its selection
(``preprocess_representative_periods(add_to_scenario=True)``).
"""

from __future__ import annotations

from flextool._errors import FlexToolConfigError
from flextool.input_data import load_when_free
from flextool.input_writer import WAIT_S, AddToScenario, Change, SetScenario, write_input


def dedup_alternative_name(base: str, taken: set[str]) -> str:
    """Return *base*, or the first free ``base_2`` / ``base_3`` / … suffix.

    Pure helper (no DB access) so the GUI can compute the de-duplicated name
    against a cached name set both for the live CLI preview and for the launch,
    keeping the two in lock-step.

    Args:
        base: The desired alternative name.
        taken: Names already in use (case-sensitive).

    Returns:
        *base* if free, else ``f"{base}_{n}"`` for the smallest ``n >= 2`` that
        is not in *taken*.
    """
    if base not in taken:
        return base
    n = 2
    while f"{base}_{n}" in taken:
        n += 1
    return f"{base}_{n}"


def add_alternative_to_scenario(
    db_url: str,
    scenario_name: str,
    alternative_name: str,
) -> None:
    """Append *alternative_name* to *scenario_name*'s stack at the top rank.

    The alternative is added with ``rank = max(existing ranks) + 1`` so it is
    applied last and overrides the alternatives already in the scenario.

    Idempotent: if *alternative_name* is already in the scenario's stack, the
    function does nothing (no duplicate link, no rank churn, no error).

    Args:
        db_url: Spine database URL (e.g. ``'sqlite:///path.sqlite'``).
        scenario_name: Name of the scenario whose stack to extend. Must exist.
        alternative_name: Name of the alternative to append. Must exist.

    Raises:
        InputWriteError: If the scenario or the alternative does not exist, or the database cannot be written; it is then
            as it was.
    """
    write_input(db_url, [AddToScenario(scenario_name, alternative_name)],
                f"Append alternative '{alternative_name}' to scenario '{scenario_name}'")


def create_scenario_with_alternative(
    db_url: str,
    base_scenario_name: str,
    new_scenario_name: str,
    alternative_name: str,
) -> None:
    """Clone *base_scenario_name* into *new_scenario_name* + append *alternative_name*.

    Creates *new_scenario_name* as a copy of *base_scenario_name*'s ordered
    alternative stack (same alternatives in the same order) and then appends
    *alternative_name* on top, unless the stack has it, so the RP alternative overrides the
    baseline ``period_timeset``. The base scenario is left completely
    untouched, so the original and the representative-period runs can be
    compared side by side.

    Idempotent: if *new_scenario_name* already exists it is not recreated — the
    function only ensures *alternative_name* is present at the top of its stack
    (mirroring :func:`add_alternative_to_scenario`), so a repeated launch is a
    no-op rather than an error.

    Args:
        db_url: Spine database URL (e.g. ``'sqlite:///path.sqlite'``).
        base_scenario_name: Scenario to clone. Must exist.
        new_scenario_name: Name of the scenario to create / extend.
        alternative_name: Alternative to append on top. Must exist.

    Raises:
        FlexToolConfigError: If the base scenario or the alternative does not exist, or the database cannot be read or
            written; it is then as it was.
    """
    data = load_when_free(db_url, wait=WAIT_S, alternatives="all", parameters="names", classes=[])
    stacks = data.whole.scenarios
    if base_scenario_name not in stacks:
        raise FlexToolConfigError(f"Scenario '{base_scenario_name}' does not exist in the database.")
    if new_scenario_name in stacks:     # a repeated launch
        change: Change = AddToScenario(new_scenario_name, alternative_name)
    else:
        change = SetScenario(new_scenario_name, tuple(dict.fromkeys((*stacks[base_scenario_name], alternative_name))))
    write_input(db_url, [change],
                f"Create scenario '{new_scenario_name}' from '{base_scenario_name}' with alternative '{alternative_name}'")


__all__ = [
    "add_alternative_to_scenario",
    "create_scenario_with_alternative",
    "dedup_alternative_name",
]
