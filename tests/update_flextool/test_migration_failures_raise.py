"""A migration step that cannot commit, remove or read what it must stops the migration with the cause.

- Every commit of a step (and v42's removal of its old value lists) that fails raises out of the migration, which
  :func:`migrate_database` then restores from its backup.  The steps once caught the error, printed "has been done
  before" and went on with a dirty session.
- v56: a ``solve.solver_arguments`` value that cannot be read stops the migration, naming the solve; it was skipped
  and left an Array under a map-only definition.
- A step that attaches a parameter group, or flips an entity class, skips when the group or class is absent; a step
  that checks what it needs, or what it wrote, raises its own message.  The checks used ``db.item(...) is None``,
  which never holds (``db.item`` raises), so the skips crashed and the messages were the API's.

Each case starts from the clean v2 chain (``conftest.v2_chain``) at the version before the step.
"""
from __future__ import annotations

import shutil
import sys

import pytest
from spinedb_api import DatabaseMapping, SpineDBAPIError

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.db_migration import FlexToolMigrationError, common, migrate_database
from tests.update_flextool._rerun import migrate, patch_migration, quiet, url_of

#: ``(step version, function that commits, a fragment of its commit message or None)``: every commit the steps
#: guarded.  The four helpers of ``common`` commit for the step that calls them.
COMMIT_ARMS = [
    (1, "add_new_parameters", None),
    (11, "change_optional_output_type", None),
    (16, "add_parameters_manual", None),
    (18, "add_relationships_manual", None),
    (19, "remove_parameters_manual", None),
    (30, "add_value_list_manual", None),
    (36, "_migrate_v36", None),
    (37, "_migrate_v37", None),
    (38, "_migrate_v38", None),
    (39, "_migrate_v39", None),
    (40, "_migrate_v40", None),
    (41, "_migrate_v41", None),
    (42, "_migrate_v42", None),
    (43, "_migrate_v43", None),
    (44, "_migrate_v44_parameter_groups", None),
    (45, "_migrate_v45_parameter_group_colors", None),
    (46, "_migrate_v46_use_row_scaling", None),
    (47, "_migrate_v47", None),
    (48, "_migrate_v48", None),
    (49, "_migrate_v49", None),
    (50, "_migrate_v50_new_stepduration_to_solve", None),
    (51, "_migrate_v51_group_block_resolution", None),
    (52, "_migrate_v52_solver_selection", None),
    (56, "_migrate_v56_remove_highs_method", None),
    (56, "_migrate_v56_remove_highs_parallel", None),
    (56, "_migrate_v56_remove_highs_presolve", None),
    (56, "_migrate_v56_remove_solver_io_api", None),
    (56, "_migrate_v56_remove_solver_log_level", None),
    (60, "_migrate_v60_solve_decomposition", None),
    (62, "_migrate_v62_benders_rename", "renamed decomposition value"),
    (62, "_migrate_v62_benders_rename", "dropped solve.lagrangian"),
]


def _copy(chain: dict, version: int, tmp_path) -> object:
    path = tmp_path / f"k{version}.sqlite"
    shutil.copyfile(chain[version], path)
    return path


@pytest.mark.parametrize(("version", "function", "fragment"), COMMIT_ARMS,
                         ids=[f"v{v}-{f}-{i}" for i, (v, f, _) in enumerate(COMMIT_ARMS)])
def test_a_failing_commit_stops_the_migration(v2_chain, tmp_path, monkeypatch, version, function, fragment):
    path = _copy(v2_chain, version - 1, tmp_path)
    real_commit = common._commit_step
    refused = []

    def refusing_commit(db, message):
        if sys._getframe(1).f_code.co_name == function and (fragment is None or fragment in message):
            refused.append(message)
            raise SpineDBAPIError(f"refused: {message}")
        real_commit(db, message)

    patch_migration(monkeypatch, "_commit_step", refusing_commit)
    with pytest.raises(SpineDBAPIError, match="refused"):
        migrate(path, up_to=version)
    assert len(refused) == 1


def test_a_refused_list_removal_stops_v42(v2_chain, tmp_path, monkeypatch):
    # The v2 template has the output_node_flows and output_results lists that v42 removes.
    path = _copy(v2_chain, 41, tmp_path)
    real_remove = DatabaseMapping.remove_items
    refused = []

    def refusing_remove(self, item_type, *ids, **kwargs):
        if item_type == "parameter_value_list" and sys._getframe(1).f_code.co_name == "_migrate_v42":
            refused.append(ids)
            raise SpineDBAPIError("removal refused")
        return real_remove(self, item_type, *ids, **kwargs)

    monkeypatch.setattr(DatabaseMapping, "remove_items", refusing_remove)
    with pytest.raises(SpineDBAPIError, match="removal refused"):
        migrate(path, up_to=42)
    assert len(refused) == 1


def test_a_failed_step_leaves_the_file_as_it_was(v2_chain, tmp_path, monkeypatch):
    path = _copy(v2_chain, 41, tmp_path)
    before = path.read_bytes()
    real_commit = common._commit_step

    def refusing_commit(db, message):
        if message.startswith("v42"):
            raise SpineDBAPIError("refused")
        real_commit(db, message)

    patch_migration(monkeypatch, "_commit_step", refusing_commit)
    with pytest.raises(SpineDBAPIError):
        quiet(migrate_database, str(path), up_to=45)
    assert path.read_bytes() == before


def test_an_unreadable_solver_arguments_value_stops_v56(v2_chain, tmp_path):
    path = _copy(v2_chain, 55, tmp_path)
    with open_database_mapping(url_of(path)) as db:
        db.add_entity(entity_class_name="solve", name="y2030")
        db.add_parameter_value(entity_class_name="solve", entity_byname=("y2030",),
                               parameter_definition_name="solver_arguments", alternative_name="Base",
                               value=b"{not json", type="array")
        db.commit_session("an unreadable solver_arguments value")
    with pytest.raises(FlexToolMigrationError, match=r"solve\.solver_arguments of y2030 in alternative 'Base'"):
        migrate(path, up_to=56)


def _remove_group(path, *names: str) -> None:
    with open_database_mapping(url_of(path)) as db:
        db.remove_items("parameter_group", *[db.get_item("parameter_group", name=name)["id"] for name in names])
        db.commit_session("removed parameter groups")


def _group_of(path, cls: str, name: str):
    with open_database_mapping(url_of(path)) as db:
        return db.get_item("parameter_definition", entity_class_name=cls, name=name)["parameter_group_name"]


# (step, the group removed before it, a definition the step would put in that group)
GROUP_ARMS = [
    (45, "solve_advanced", None),
    (50, "timeline", ("solve", "new_stepduration")),
    (51, "solve_advanced", ("group", "decomposition_method")),
    (52, "solve_advanced", ("solve", "solver_mip_gap")),
    (60, "solve_advanced", ("solve", "decomposition")),
    (62, "solve_advanced", ("solve", "benders_max_iter")),
    (63, "solve_advanced", None),
    (64, "solve_advanced", None),
]


@pytest.mark.parametrize(("version", "group", "definition"), GROUP_ARMS, ids=[f"v{v}" for v, _, _ in GROUP_ARMS])
def test_a_step_skips_a_missing_parameter_group(v2_chain, tmp_path, version, group, definition):
    path = _copy(v2_chain, version - 1, tmp_path)
    _remove_group(path, group)
    migrate(path, up_to=version)
    if definition is not None:
        assert _group_of(path, *definition) is None
    with open_database_mapping(url_of(path)) as db:
        assert not db.get_item("parameter_group", name=group)


def test_v51_skips_both_group_attachments(v2_chain, tmp_path):
    path = _copy(v2_chain, 50, tmp_path)
    _remove_group(path, "solve_advanced")
    migrate(path, up_to=51)
    assert _group_of(path, "group", "new_stepduration") is None
    assert _group_of(path, "group", "decomposition_method") is None


@pytest.mark.parametrize("version", [53, 55])
def test_storage_binding_steps_name_the_missing_list(v2_chain, tmp_path, version):
    path = _copy(v2_chain, version - 1, tmp_path)
    with open_database_mapping(url_of(path)) as db:
        db.remove_items("parameter_value_list",
                        db.get_item("parameter_value_list", name="storage_binding_methods")["id"])
        db.commit_session("removed storage_binding_methods")
    with pytest.raises(SpineDBAPIError, match=f"v{version} migration: parameter_value_list 'storage_binding_methods' not found"):
        migrate(path, up_to=version)


def _v56_db(v2_chain, tmp_path) -> DatabaseMapping:
    """The v55 chain database, open."""
    return open_database_mapping(url_of(_copy(v2_chain, 55, tmp_path)))


def test_v56_is_enabled_skips_an_absent_class_and_names_what_it_misses(v2_chain, tmp_path):
    from flextool.update_flextool.db_migration.v56_methods import _migrate_v56_reactivate_is_enabled_parameter

    with _v56_db(v2_chain, tmp_path) as db:
        db.remove_items("entity_class", db.get_item("entity_class", name="constraint")["id"])
        # The class lookup skips the absent class; the step's own check then names the definition it could not add.
        with pytest.raises(SpineDBAPIError, match=r"constraint\.is_enabled missing after migration"):
            _migrate_v56_reactivate_is_enabled_parameter(db)


#: ``(part, the definition its check reads, the check's message, the part that runs before it)``
V56_CHECKS = [
    ("_migrate_v56_add_profile_and_ramp_method_none", ("unit__inputNode", "ramp_method"), "v56 D.1", None),
    ("_migrate_v56_set_unit_node_profile_default_upper_limit", ("unit__node__profile", "profile_method"), "v56 D.2",
     "_migrate_v56_add_profile_and_ramp_method_none"),
    ("_migrate_v56_retype_yes_only_to_yes_no", None, "v56 D.3", None),
    ("_migrate_v56_rename_co2_methods_no_method_to_none", ("group", "co2_method"), "v56 D.7", None),
]


@pytest.mark.parametrize(("function", "definition", "message", "before"), V56_CHECKS,
                         ids=[message for _, _, message, _ in V56_CHECKS])
def test_v56_verifications_raise_their_own_message(v2_chain, tmp_path, monkeypatch, function, definition, message,
                                                    before):
    """Each check after a v56 part reads the definition the part wrote: when it is not there, the part's message."""
    from flextool.update_flextool.db_migration import v56_methods

    real_get_item = DatabaseMapping.get_item

    def without_written(self, item_type, **kwargs):
        if item_type == "parameter_definition" and sys._getframe(1).f_code.co_name == function and (
                definition is None or (kwargs.get("entity_class_name"), kwargs.get("name")) == definition):
            return {}
        return real_get_item(self, item_type, **kwargs)

    with _v56_db(v2_chain, tmp_path) as db:
        if before is not None:
            getattr(v56_methods, before)(db)
        monkeypatch.setattr(DatabaseMapping, "get_item", without_written)
        with pytest.raises(SpineDBAPIError, match=message):
            getattr(v56_methods, function)(db)
