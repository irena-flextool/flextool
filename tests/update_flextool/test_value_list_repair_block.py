"""The repair tool's one question for all method parameter defaults (design ``repair_partB_prompt_design.md`` rev 3
§1b, §1c): which entities rely on a default, which defaults the tool asks about, and the block's text.

Every database is a made-up copy of the schema database (``_value_list_cases``).  Oracles from the construction:

- ``make_hit``: the unit, connection and node ``invest_method`` defaults reference R (``cumulative_limits`` now),
  commit 2 (the schema's, before every version commit); the schema has no entities;
- a commit added after the last version commit with a comment of the user's ("Updated") is a hand edit; one with
  ``value_list_history.REFRESH_COMMIT`` (the current-version refresh of 4.8.0) is FlexTool's own.

The expected texts are the design's text parts (§1c table) filled in by hand.
"""
from __future__ import annotations

from pathlib import Path

from flextool.update_flextool import value_list_history as vlh
from flextool.update_flextool import value_list_repair as vr
from flextool.update_flextool import value_list_suspects as vs
from tests.update_flextool._value_list_cases import VERSION_PREFIX, add_commit, make_hit, sql, write_items

W_A = ("Some invest_method defaults read cumulative_limits instead of not_allowed: a Spine library bug overwrote "
       "not_allowed in the invest_methods list (W-0490).")
SETS_A = "{}: {} on the default, which reads cumulative_limits (FlexTool's default: not_allowed)"
YOURS = "If you chose cumulative_limits as a default yourself, give it to the entities as their own value."
EACH = "e goes through them here, one by one."
AS_THEY_ARE = "x skips: the defaults stay as they are, and FlexTool does not run the database until they are its own."
HAND_DATE = "2026-12-01"
_DEFAULT_COMMIT = ("UPDATE parameter_definition SET commit_id = ? WHERE name = 'invest_method' AND entity_class_id = "
                   "(SELECT id FROM entity_class WHERE name = ?)")


def _analyse(path: Path, tmp_path: Path, name: str = "snap"):
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    a = vr.analyse(vr.snapshot(path, folder))
    return a, vs.suspects(a)


def _block(found):
    block = vs.defaults_block(found)
    return block, vs.results_change(block), vs.block_lines(block)


def _by_hand(path: Path, classes=("unit", "connection", "storage"), comment: str = "Updated") -> None:
    """Commit the *classes*' ``invest_method`` defaults (still on R) in a commit after the last version commit."""
    commit = add_commit(path, comment, HAND_DATE)
    for cls in classes:
        sql(path, _DEFAULT_COMMIT, (commit, cls))


def test_reliance_per_scenario_and_the_check_list(tmp_path, schema_db_url) -> None:
    """B1: U1 has its own value in ``base`` (in both scenarios); U5 only in ``inv``, which ``s1 = [base]`` lacks, so
    U5 relies on the unit default in s1.  Enter sets the unit default with an entity relying on it: results change,
    and the check list names U5 (no cumulative cap) and not U1."""
    case = make_hit(tmp_path, schema_db_url, before=[("unit", "U1", "base", "not_allowed")])
    write_items(case.path, [("unit", "U5", "invest_method", "inv", "invest_total")],
                {"s1": ["base"], "s2": ["base", "inv"]})
    _, found = _analyse(case.path, tmp_path)
    unit = next(s for s in found if s.kind == vs.DEFAULT and s.cls == "unit")
    assert (unit.context.relying, unit.context.relying_names) == (1, (("U5", False),))
    block, change, lines = _block(found)
    assert sorted(s.cls for s in block) == ["connection", "storage", "unit"] and change is True
    assert lines == [
        W_A,
        "  " + SETS_A.format("connection.invest_method", "0 entities rely"),
        "  " + SETS_A.format("storage.invest_method", "0 entities rely"),
        "  " + SETS_A.format("unit.invest_method", "1 entity relies"),
        "Enter restores FlexTool's method parameter defaults. Afterwards, check these entities and give them their "
        "own value by hand where needed:",
        "  unit.invest_method, no cumulative cap: U5 could invest and retire up to 1e6 MW until now",
        "  after the restore they neither invest nor retire; give them their own invest_method if they should",
        YOURS, EACH, AS_THEY_ARE]


def test_a_scenario_without_alternatives_is_ignored(tmp_path, schema_db_url) -> None:
    """U1 has its own value in ``base``; ``s1 = [base]`` and ``s0`` holds no alternative (it runs nothing): no
    entity relies on the unit default, so Enter changes no result."""
    case = make_hit(tmp_path, schema_db_url, before=[("unit", "U1", "base", "not_allowed")])
    write_items(case.path, scenarios={"s1": ["base"], "s0": []})
    _, found = _analyse(case.path, tmp_path)
    unit = next(s for s in found if s.kind == vs.DEFAULT and s.cls == "unit")
    assert (unit.context.relying, unit.context.relying_names) == (0, ())
    assert vs.results_change(vs.defaults_block(found)) is False


def test_a_default_changed_by_hand_is_left_alone(tmp_path, schema_db_url) -> None:
    """S1 pins.  An R default committed after the last version commit by the user: not asked about, and named.  The
    same, then one more upgrade (a version commit): asked.  The same edit in FlexTool's refresh commit: not by hand.
    A value written after the overwrite and after the last version commit is still asked with no suggestion."""
    case = make_hit(tmp_path, schema_db_url, name="hand.sqlite", after=[("unit", "U2", "base", "cumulative_limits")])
    _by_hand(case.path, ("unit",))
    a, found = _analyse(case.path, tmp_path, "s1")
    assert {(s.kind, s.cls, s.entity): (s.label, s.suggestion) for s in found} == {
        ("default", "connection", ""): (vs.SHIPPED, "set:not_allowed"),
        ("default", "storage", ""): (vs.SHIPPED, "set:not_allowed"),
        ("value", "unit", "U2"): (vs.AFTER, None)}
    assert vs.hand_changed_defaults(a) == (
        "unit.invest_method: its default reads cumulative_limits and was changed by hand on 2026-12-01; this tool "
        "leaves it as it is (flextool-reset-defaults sets it back)",)

    add_commit(case.path, VERSION_PREFIX + "83", "2026-12-05")
    a, found = _analyse(case.path, tmp_path, "s2")
    assert {s.cls: s.suggestion for s in found if s.kind == vs.DEFAULT}["unit"] == "set:not_allowed"
    assert vs.hand_changed_defaults(a) == ()

    refreshed = make_hit(tmp_path, schema_db_url, name="refresh.sqlite")
    _by_hand(refreshed.path, ("unit",), vlh.REFRESH_COMMIT)
    a, found = _analyse(refreshed.path, tmp_path, "s3")
    assert {(s.label, s.suggestion) for s in found} == {(vs.SHIPPED, "set:not_allowed")} and len(found) == 3
    assert vs.hand_changed_defaults(a) == ()


def test_hit_at_an_older_data_version_and_no_entity_relying(tmp_path, schema_db_url) -> None:
    """B2: a hit at data version 82; no entity relies on any default, so Enter changes no result."""
    case = make_hit(tmp_path, schema_db_url)
    sql(case.path, "UPDATE parameter_definition SET default_value = ?, default_type = 'float' WHERE name = 'version' "
                   "AND entity_class_id = (SELECT id FROM entity_class WHERE name = 'model')", (b"82.0",))
    a, found = _analyse(case.path, tmp_path)
    assert a.version == 82
    _, change, lines = _block(found)
    assert change is False
    assert lines == [W_A] + ["  " + SETS_A.format(f"{c}.invest_method", "0 entities rely")
                             for c in ("connection", "storage", "unit")] + [
        "Enter restores FlexTool's method parameter defaults. This does not change results: no entity relies on the "
        "defaults that Enter changes.", YOURS, EACH, AS_THEY_ARE]
