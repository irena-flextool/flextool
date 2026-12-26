"""Release guard for the behaviour-change registry (``flextool/engine/_behaviour_changes.py``).

A notice names the FlexTool version that changed the behaviour and its publication date.  Both are filled in by
the release that ships the change, from its CHANGELOG heading ``## Release X (D.M.YYYY)``.  ``publish.yml`` runs
this file before it builds a release:

* once the first CHANGELOG heading is a release (no ``## Unreleased`` on top), no entry may be left unfilled;
* every filled entry matches a release heading with that version and date.
"""
from __future__ import annotations

import re
from pathlib import Path

from flextool.engine._behaviour_changes import BEHAVIOUR_CHANGES, MARKER_PREFIX, BehaviourChange
from flextool.update_flextool import db_migration
from flextool.update_flextool.db_migration import v77, v83, v86, v90

CHANGELOG = Path(__file__).resolve().parents[2] / "CHANGELOG.md"
RELEASE = re.compile(r"^## Release (\S+) \((\d{1,2}\.\d{1,2}\.\d{4})\)")


def _headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("## ")]


def registry_problems(changelog_text: str, changes) -> list[str]:
    """What stops a release: unfilled entries under a released CHANGELOG, filled ones without their heading."""
    headings = _headings(changelog_text)
    problems = []
    if headings and headings[0].startswith("## Release") and "(unreleased)" not in headings[0]:
        problems += [f"{c.id}: since / published not filled (newest heading {headings[0]!r})"
                     for c in changes if c.since is None or c.published is None]
    releases = {m.groups() for m in (RELEASE.match(h) for h in headings) if m}
    problems += [f"{c.id}: no CHANGELOG heading '## Release {c.since} ({c.published})'"
                 for c in changes if (c.since, c.published) != (None, None) and (c.since, c.published) not in releases]
    return problems


def test_registry_matches_the_changelog() -> None:
    problems = registry_problems(CHANGELOG.read_text(encoding="utf-8"), BEHAVIOUR_CHANGES.values())
    assert not problems, "Fill since / published in flextool/engine/_behaviour_changes.py: " + "; ".join(problems)


def test_guard_catches_a_release_without_filled_entries() -> None:
    change = BehaviourChange(id="x", summary="s", silence="q")
    filled = BehaviourChange(id="x", summary="s", silence="q", since="4.2.0", published="1.12.2026")
    unreleased = "## Unreleased\n\n## Release 4.1.1 (21.10.2026) - t\n"
    released = "## Release 4.2.0 (1.12.2026) - t\n\n## Release 4.1.1 (21.10.2026) - t\n"
    assert registry_problems(unreleased, [change]) == []
    # The release being built is headed "## Release <version> (unreleased)" until the release fills its date.
    building = "## Release 4.2.0 (unreleased) - t\n\n## Release 4.1.1 (21.10.2026) - t\n"
    assert registry_problems(building, [change]) == []
    assert registry_problems(released, [change])
    assert registry_problems(released, [filled]) == []
    wrong_date = BehaviourChange(id="x", summary="s", silence="q", since="4.2.0", published="2.12.2026")
    assert registry_problems(released, [wrong_date])


def test_migration_markers_are_registered() -> None:
    """Every marker a database upgraded to the current version can carry has a registry entry (else its notice
    could never print).  v83's ``separate_dispatch_realization_looks_ahead`` is not one: step 88 turns its solves into
    market designs and removes the marker with its retired notice (``test_rerun_convergence`` checks it is gone)."""
    assert db_migration.BEHAVIOUR_CHANGE_MARKER_PREFIX == MARKER_PREFIX
    written = set(v77._V77_UNCONDITIONAL_MARKERS) | {"storage_default_fix_nothing",
                                                              "storage_fix_method_rewritten",
                                                              "ladder_tier_labels_as_written",
                                                              "unnamed_maps_read_per_depth",
                                                              "solve_step_series_combined",
                                                              "energy_margin_adder_per_original_step",
                                                              "discount_rate_zero_is_zero",
                                                              "invest_without_cost_offered",
                                                              "stochastic_storage_paths_tied",
                                                              "chained_solve_discount_from_run_start",
                                                              "annuity_over_payback_time",
                                                              "end_of_life_closest_seam",
                                                              "fixed_cost_per_operating_period",
                                                              "annuity_timing",
                                                              "net_salvage_once",
                                                              "built_capacity_retirable",
                                                              "automatic_replacement_cost",
                                                              "rolling_cyclic_storage_anchored",
                                                              "nested_storage_start_borrowed",
                                                              "nested_storage_fix_cumulative",
                                                              "rp_storage_chain_pinned",
                                                              "storage_end_matches_start",
                                                              "storage_reference_start",
                                                              "minimum_time_method_written",
                                                              "rp_storage_block_envelope",
                                                              v86.V86_LIFETIME_MARKER,
                                                              v86.V86_SCHEDULE_MARKER,
                                                              v86.V86_PLAN_START_MARKER,
                                                              v90.V90_LADDER_MARKER,
                                                              v83.V83_WITHIN_SOLVE_MARKER}
    assert written <= set(BEHAVIOUR_CHANGES)
    assert v83.V83_SEPARATE_DISPATCH_MARKER not in BEHAVIOUR_CHANGES


def test_gui_upgrade_message_classification() -> None:
    """The GUI's "database upgraded" message: the results-unchanged set names registered changes only, and every
    console text is a list line without a sentence end (the message's sentence limit counts on that)."""
    from flextool.run_warnings._behaviour_specs import BEHAVIOUR_TEXTS, RESULTS_UNCHANGED

    assert RESULTS_UNCHANGED <= set(BEHAVIOUR_TEXTS)
    assert RESULTS_UNCHANGED == {"storage_fix_method_rewritten", "minimum_time_method_written",
                                 "lifetime_method_written"}
    sentence_end = re.compile(r"[.!?](\s|$)")
    assert [t[1] for t in BEHAVIOUR_TEXTS.values() if sentence_end.search(t[1])] == []
