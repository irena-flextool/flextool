"""Database migration to version 78 (a unit on every parameter description).

Seed: v75b (``_rerun.build_v75b``: the v2 template migrated to 75, a real v75
schema, plus the data of ``data/v75_seed_stoch_two_period.json``) migrated to
77, then given the cases the v78 step must handle: one definition deleted (it
must stay absent), one description edited by the user with its own bracket
(kept), one edited without a bracket (gets the prefix) and one starting with an
old bracket followed by the user's own text (only the bracket is rewritten).
``unit__outputNode.capacity_min_coeff`` gets the text of a v70-v75 template,
which predates the v70 one (that template skipped the rewrite): its older
bracket is rewritten too, as is the older bracket of ``existing`` (review
C2-5).  Every other description must end up with the unit the shipped schema
has.
"""
from __future__ import annotations

import json

import pytest
from spinedb_api.exception import NothingToCommit

from flextool._resources import package_data_path
from flextool.update_flextool.db_migration import v78 as m
from flextool.update_flextool.db_migration import migrate_database
from flextool.update_flextool.db_migration.runner import VERSION_TEXT

from tests.db_utils import name_now
from tests.update_flextool._rerun import v75b_url
from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.extensions import resolve_description

#: The nightly tier: an old step, which a released FlexTool has run.  On a pull request test_scenario_ranked_steps
#: follows its stored values to the current version and test_migrate_from_oldest_template compares the schema.
pytestmark = pytest.mark.nightly_heavy


ABSENT = ("unit", "min_load")  # deleted before the step: it must not be re-created
OWN_BRACKET = ("node", "penalty_up", "[EUR/MWh] My own penalty note.")
NO_BRACKET = ("unit", "startup_method", "My own note.")
OLD_BRACKET = ("unit", "availability", "[e.g. 0.9 means 90%] My own availability note.")
#: The text of a v70-v75 template (the v75 seed JSON has it); a database migrated from v2 has the v70 text instead.
OLDER_TEMPLATE_BRACKET = ("unit__outputNode", "capacity_min_coeff", (
    "[factor, default 1.0] Fraction of the unit's capacity imposed as a lower cap on this edge when online (combined "
    "multiplicatively with the unit-level min_load). Set to 0 to remove the lower cap on this edge (e.g. heat output "
    "of an extraction CHP that may drop to zero in pure-condensing mode)."))
OLDER_EXISTING = ("unit", "existing", "[MW] My own existing note.")  # the bracket of the first v77 templates
PENALTY_RESERVE = ("reserve__upDown__group", "penalty_reserve")


def _descriptions(db) -> dict[tuple[str, str], str]:
    return {(d["entity_class_name"], d["name"]): d["description"] for d in db.get_items("parameter_definition")}


def _set(db, cls: str, name: str, text: str) -> None:
    pdef = db.item(db.mapped_table("parameter_definition"), entity_class_name=cls, name=name)
    db.update_parameter_definition(id=pdef["id"], description=text)


@pytest.fixture(scope="module")
def migrated(tmp_path_factory: pytest.TempPathFactory) -> dict:
    url = v75b_url(tmp_path_factory, tmp_path_factory.mktemp("v78") / "seed.sqlite")
    migrate_database(url, up_to=77)
    with open_database_mapping(url) as db:
        for cls, name, text in (OWN_BRACKET, NO_BRACKET, OLD_BRACKET, OLDER_EXISTING, OLDER_TEMPLATE_BRACKET):
            _set(db, cls, name, text)
        db.remove_item("parameter_definition",
                       db.get_item("parameter_definition", entity_class_name=ABSENT[0], name=ABSENT[1])["id"])
        db.commit_session("pre-78 content")
        before = _descriptions(db)
    migrate_database(url)
    with open_database_mapping(url) as db:
        after = _descriptions(db)
        version = db.get_item("parameter_definition", entity_class_name="model", name="version")
        m._migrate_v78_unit_prefixes(db)
        try:
            db.commit_session("re-run")
            rerun_idempotent = False
        except NothingToCommit:
            rerun_idempotent = True
    return {"before": before, "after": after, "version_description": version["description"],
            "rerun_idempotent": rerun_idempotent}


def _shipped() -> dict[tuple[str, str], str]:
    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        return {(row[0], row[1]): resolve_description(row[4]) for row in json.load(f)["parameter_definitions"]}


def _bracket(text: str) -> str:
    return text[: text.index("]") + 1]


def test_units_match_the_shipped_schema(migrated) -> None:
    """The seed's texts after the bracket can be older than the shipped ones; its units cannot."""
    shipped = _shipped()
    edited = {OWN_BRACKET[:2], NO_BRACKET[:2], OLD_BRACKET[:2], OLDER_EXISTING[:2]}
    for key, text in migrated["after"].items():
        if key in edited:
            continue
        assert _bracket(text) == _bracket(shipped[key]), key
        if key in m._V78_DESCRIPTIONS:
            assert text == shipped[key], key


def test_every_description_has_a_bracket(migrated) -> None:
    assert all(text.startswith("[") for text in migrated["after"].values())
    # The version stamp at the end of every migration writes the runner's text, which keeps the v78 bracket.
    assert migrated["version_description"] == VERSION_TEXT
    assert VERSION_TEXT.startswith("[version number] ")


def test_user_edits(migrated) -> None:
    after = migrated["after"]
    assert after[OWN_BRACKET[:2]] == OWN_BRACKET[2]
    assert after[NO_BRACKET[:2]] == "[choice] My own note."
    assert after[OLD_BRACKET[:2]] == "[-] e.g. 0.9 means 90%. My own availability note."
    assert after[OLDER_EXISTING[:2]] == "[MW or count] My own existing note."


def test_older_template_brackets_are_rewritten(migrated) -> None:
    """A v70-v75 template's capacity_min_coeff kept its pre-v70 bracket and old default (C2-5)."""
    before = migrated["before"][OLDER_TEMPLATE_BRACKET[:2]]
    assert before == OLDER_TEMPLATE_BRACKET[2]
    assert migrated["after"][name_now(OLDER_TEMPLATE_BRACKET[:2])] == "[-] default 0. " + before[len("[factor, default 1.0] "):]


def test_the_reserve_penalty_says_per_hour_once(migrated) -> None:
    """The v70 text said "per hour" after a unit that now says it (C2-11); the v87 layout keeps it said once."""
    text = migrated["after"][PENALTY_RESERVE]
    assert text == (
        "[CUR/MW per hour] Penalty for each MW of reserve shortfall.\n"
        "- The reserve requirement is **soft** at this price.\n"
        "- **No value** means 5000.\n"
        "- Constant.")
    assert text.count("per hour") == 1


def test_absent_definition_is_not_created(migrated) -> None:
    assert ABSENT not in migrated["before"]
    assert ABSENT not in migrated["after"]


def test_rerun_is_idempotent(migrated) -> None:
    assert migrated["rerun_idempotent"]


def test_tables_are_disjoint() -> None:
    """A whole-text replacement, a bracket rewrite and a prefix never apply to the same definition."""
    texts, rewrites, prefixes = set(m._V78_DESCRIPTIONS), set(m._V78_BRACKET_REWRITES), set(m._V78_UNIT_PREFIXES)
    older = set(m._V78_OLDER_BRACKETS)
    assert not texts & rewrites and not texts & prefixes and not rewrites & prefixes
    assert not older & texts and not older & prefixes
    # An older bracket is no other bracket of its key, and no new bracket starts with an old one (idempotent).
    for key, pairs in m._V78_OLDER_BRACKETS.items():
        known = [m._V78_BRACKET_REWRITES[key]] if key in m._V78_BRACKET_REWRITES else []
        olds = [old for old, _ in [*known, *pairs]]
        assert len(olds) == len(set(olds)), key
        for _, new in [*known, *pairs]:
            assert not any(new == old or new.startswith(old + " ") for old in olds), key
    assert all(text.startswith("[") for text in m._V78_DESCRIPTIONS.values())
