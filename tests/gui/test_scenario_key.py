"""Tests for the compound scenario-identity helpers and their consumers.

Covers the behaviour required to keep same-named scenarios from different
input sources from colliding on disk while keeping the common case
prefix-free:

* round-trip of suffix / compound-key encodings (including legacy names)
* legacy bare folders: ``bare_output_owners`` names their source
* a folder read with its run record: ``<scenario>_<N>`` is source N, the bare
  scenario name is source 0 whatever digits it ends in (no ghost sources)
* input sources keyed by path, and the migration of file-name keys
* :class:`ExecutedScenarioManager` resolves bare folders back to their
  owner source via the ownership map
* :class:`ExecutionManager` keeps jobs for same-named scenarios from
  different sources distinct (pruning, work folder, input DB URL,
  output subdir)
"""

from __future__ import annotations

from pathlib import Path


from flextool.gui.data_models import ProjectSettings, ScenarioInfo
from flextool.gui.execution_manager import (
    ExecutionManager,
    JobStatus,
)
from flextool import run_record
from flextool.scenario_key import (
    folder_source,
    format_key,
    format_subdir,
    parse_key,
    parse_subdir,
    path_keyed_numbers,
    recorded_scenario,
    release_bare_owner,
    resolve_source_number,
    resolve_subdir_for_read,
    source_key,
)
from flextool.gui.scenario_lists import ExecutedScenarioManager


# ---------------------------------------------------------------------------
# scenario_key helpers — encoding round-trips
# ---------------------------------------------------------------------------

class TestScenarioKeyHelpers:
    def test_subdir_suffix_round_trip(self):
        assert format_subdir(1, "base") == "base_1"
        assert parse_subdir("base_1") == (1, "base")

    def test_subdir_preserves_underscores_in_name(self):
        # rpartition on "_" — only the trailing numeric chunk is the src#
        subdir = format_subdir(2, "foo_bar_baz")
        assert subdir == "foo_bar_baz_2"
        assert parse_subdir(subdir) == (2, "foo_bar_baz")

    def test_subdir_bare_name_is_legacy(self):
        # No trailing digit → caller must consult the ownership map.
        assert parse_subdir("legacy_name") == (0, "legacy_name")
        assert parse_subdir("foo") == (0, "foo")

    def test_key_round_trip(self):
        assert format_key(3, "scenario") == "3|scenario"
        assert parse_key("3|scenario") == (3, "scenario")

    def test_key_preserves_pipes_in_name(self):
        key = "4|weird|name|with|pipes"
        assert parse_key(key) == (4, "weird|name|with|pipes")


# ---------------------------------------------------------------------------
# Ownership-aware resolution
# ---------------------------------------------------------------------------

class TestOwnershipResolution:
    def test_bare_folder_without_owner_is_legacy(self):
        # No suffix, no ownership record → legacy source 0.
        assert resolve_source_number("base", {}) == (0, "base")

    def test_bare_folder_with_owner(self):
        owners = {"base": 1}
        assert resolve_source_number("base", owners) == (1, "base")

    def test_suffixed_folder_parses_without_owners_map(self):
        assert resolve_source_number("base_2", {}) == (2, "base")

    def test_name_ending_in_digits_is_rescued_by_ownership_map(self):
        # A scenario legitimately named "foo_1" would otherwise be parsed
        # as (src=1, name="foo"). An explicit ownership record fixes it.
        owners = {"foo_1": 3}
        assert resolve_source_number("foo_1", owners) == (3, "foo_1")

    def test_resolve_subdir_for_read_bare_when_owner_matches(self):
        owners = {"base": 1}
        assert resolve_subdir_for_read(owners, 1, "base") == "base"

    def test_resolve_subdir_for_read_suffixed_when_owner_differs(self):
        owners = {"base": 1}
        assert resolve_subdir_for_read(owners, 2, "base") == "base_2"

    def test_resolve_subdir_for_read_suffixed_when_no_owner_yet(self):
        # Read-only path can't claim; fall back to suffix so nothing
        # overwrites an unclaimed bare folder by accident.
        assert resolve_subdir_for_read({}, 2, "base") == "base_2"

    def test_release_bare_owner_only_releases_when_source_matches(self):
        owners = {"base": 1}
        assert release_bare_owner(owners, 2, "base") is False
        assert owners == {"base": 1}
        assert release_bare_owner(owners, 1, "base") is True
        assert owners == {}


# ---------------------------------------------------------------------------
# A folder read with its run record (no ghost sources)
# ---------------------------------------------------------------------------

def _record(folder: Path, scenario: str) -> None:
    """A minimal ``_run_status.json`` naming *scenario* as the run's scenario."""
    import json

    folder.mkdir(parents=True, exist_ok=True)
    (folder / run_record.RUN_STATUS_FILE).write_text(
        json.dumps({"state": "succeeded", "input": {"scenario": scenario}}), encoding="utf-8")


class TestRecordedScenario:
    def test_recorded_folder_of_the_window_is_its_source(self):
        # base_2 written for scenario base → source 2.
        assert parse_subdir("base_2", "base") == (2, "base")
        # A scenario whose name ends in digits, run from source 3: base_2030_3.
        assert parse_subdir("base_2030_3", "base_2030") == (3, "base_2030")

    def test_recorded_bare_folder_is_no_source_whatever_digits_it_ends_in(self):
        # A command-line run (or a calibration before --output-subdir) of scenario base_2030 → bare folder.
        assert parse_subdir("base_2030", "base_2030") == (0, "base_2030")
        # A folder named with --output-subdir is not a source folder either.
        assert parse_subdir("custom", "base") == (0, "custom")
        assert parse_subdir("base_x", "base") == (0, "base_x")

    def test_without_a_record_the_suffix_is_read(self):
        assert parse_subdir("base_2030") == (2030, "base")

    def test_recorded_scenario_of_a_status(self):
        assert recorded_scenario({"input": {"scenario": "base"}}) == "base"
        assert recorded_scenario({"state": "unreadable"}) is None
        assert recorded_scenario(None) is None
        assert recorded_scenario({"input": {"scenario": None}}) is None

    def test_owners_map_wins_over_the_record(self):
        assert resolve_source_number("base", {"base": 1}, "base") == (1, "base")

    def test_folder_source_reads_the_run_record(self, tmp_path):
        _record(tmp_path / "base_2030", "base_2030")
        _record(tmp_path / "base_2", "base")
        (tmp_path / "old_3").mkdir()                    # no record: suffix
        assert folder_source(tmp_path / "base_2030", {}) == (0, "base_2030")
        assert folder_source(tmp_path / "base_2", {}) == (2, "base")
        assert folder_source(tmp_path / "old_3", {}) == (3, "old")

    def test_a_bare_recorded_folder_makes_no_ghost_source(self, tmp_path):
        """R05 B5: ``output_parquet/base_2030/`` of a command-line run next to ``model.sqlite`` (source 1).
        Before: a retired row "(source 2030)" and number 2030 reserved.  Now: only source 1, nothing reserved."""
        from flextool.gui.input_sources import InputSourceManager

        (tmp_path / "input_sources").mkdir()
        (tmp_path / "input_sources" / "model.sqlite").write_bytes(b"")
        _record(tmp_path / "output_parquet" / "base_2030", "base_2030")
        mgr = InputSourceManager(tmp_path, ProjectSettings())
        assert mgr._disk_source_counts() == {}
        rows = mgr.refresh()
        assert [(r.name, r.number, r.retired) for r in rows] == [("model.sqlite", 1, False)]
        executed = ExecutedScenarioManager(tmp_path, ProjectSettings()).scan_executed()
        assert [(e.source_number, e.name) for e in executed] == [(0, "base_2030")]


class TestSourceKey:
    def test_source_key_is_the_project_relative_path(self):
        assert source_key("model.sqlite", None) == "input_sources/model.sqlite"
        assert source_key("model.sqlite", "../elsewhere/model.sqlite") == "../elsewhere/model.sqlite"

    def test_file_name_keys_of_earlier_settings_become_paths(self):
        numbers = {"model.sqlite": 1, "ext.sqlite": 2, "input_sources/new.xlsx": 3, "root.sqlite": 4}
        refs = {"ext.sqlite": "../x/ext.sqlite", "root.sqlite": "root.sqlite"}
        assert path_keyed_numbers(numbers, refs) == {
            "input_sources/model.sqlite": 1,     # internal file
            "../x/ext.sqlite": 2,                # the external reference of that name
            "input_sources/new.xlsx": 3,         # already a path
            "root.sqlite": 4,                    # external file in the project folder: its path is its name
        }


# ---------------------------------------------------------------------------
# ExecutedScenarioManager — ownership-aware scan + delete
# ---------------------------------------------------------------------------

def _touch_parquet(dir_path: Path, filename: str = "unit_flow.parquet") -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / filename).write_bytes(b"")


class TestExecutedScenarioManager:
    def test_scan_bare_folder_uses_ownership_map(self, tmp_path):
        parquet = tmp_path / "output_parquet"
        _touch_parquet(parquet / "base")      # bare, owned by src 1
        _touch_parquet(parquet / "base_2")    # suffixed, src 2
        _touch_parquet(parquet / "peak")      # bare, owned by src 1

        settings = ProjectSettings()
        settings.bare_output_owners = {"base": 1, "peak": 1}

        mgr = ExecutedScenarioManager(tmp_path, settings)
        executed = mgr.scan_executed()
        pairs = {(e.source_number, e.name) for e in executed}
        assert pairs == {(1, "base"), (2, "base"), (1, "peak")}

    def test_scan_bare_without_owner_is_legacy_zero(self, tmp_path):
        _touch_parquet(tmp_path / "output_parquet" / "old_run")
        mgr = ExecutedScenarioManager(tmp_path, ProjectSettings())
        executed = mgr.scan_executed()
        assert len(executed) == 1
        assert (executed[0].source_number, executed[0].name) == (0, "old_run")

    def test_check_outputs_uses_bare_folder_for_owner(self, tmp_path):
        (tmp_path / "output_plots" / "base").mkdir(parents=True)
        (tmp_path / "output_plots" / "base" / "a.png").write_bytes(b"")
        settings = ProjectSettings()
        settings.bare_output_owners = {"base": 1}
        mgr = ExecutedScenarioManager(tmp_path, settings)
        outputs = mgr.check_outputs([(1, "base")])
        assert outputs["1|base"]["has_plots"] is True

    def test_check_outputs_uses_suffix_for_non_owner(self, tmp_path):
        (tmp_path / "output_plots" / "base_2").mkdir(parents=True)
        (tmp_path / "output_plots" / "base_2" / "a.png").write_bytes(b"")
        settings = ProjectSettings()
        settings.bare_output_owners = {"base": 1}  # src 2 is not the owner
        mgr = ExecutedScenarioManager(tmp_path, settings)
        outputs = mgr.check_outputs([(2, "base")])
        assert outputs["2|base"]["has_plots"] is True

    def test_delete_releases_ownership_when_bare_deleted(self, tmp_path):
        _touch_parquet(tmp_path / "output_parquet" / "base")
        settings = ProjectSettings()
        settings.bare_output_owners = {"base": 1}
        mgr = ExecutedScenarioManager(tmp_path, settings)
        mgr.delete_results([(1, "base")])
        assert "base" not in settings.bare_output_owners

    def test_delete_keeps_ownership_when_suffix_deleted(self, tmp_path):
        _touch_parquet(tmp_path / "output_parquet" / "base")
        _touch_parquet(tmp_path / "output_parquet" / "base_2")
        settings = ProjectSettings()
        settings.bare_output_owners = {"base": 1}
        mgr = ExecutedScenarioManager(tmp_path, settings)
        mgr.delete_results([(2, "base")])
        # Src 2 only held the suffixed folder — src 1 keeps the bare.
        assert settings.bare_output_owners == {"base": 1}
        assert (tmp_path / "output_parquet" / "base").is_dir()
        assert not (tmp_path / "output_parquet" / "base_2").exists()

    def test_delete_removes_only_the_folders_own_workbook(self, tmp_path):
        """Folder base_1's workbook is output_base_1.xlsx; base_10's and the scenario-named one are not its."""
        for folder in ("base_1", "base_10", "base_2"):
            _touch_parquet(tmp_path / "output_parquet" / folder)
        excel = tmp_path / "output_excel"
        excel.mkdir()
        for name in ("output_base.xlsx", "output_base_1.xlsx", "output_base_10.xlsx"):
            (excel / name).write_bytes(b"")
        mgr = ExecutedScenarioManager(tmp_path, ProjectSettings())
        assert mgr.check_outputs([(2, "base")])["2|base"]["has_excel"] is False
        mgr.delete_results([(1, "base")])
        # output_base.xlsx (named the old way) may hold base_2's results, so it stays while base_2 is there.
        assert sorted(f.name for f in excel.iterdir()) == ["output_base.xlsx", "output_base_10.xlsx"]

    def test_delete_of_the_last_folder_removes_the_old_named_workbook(self, tmp_path):
        """A workbook named the old way (output_<scenario>.xlsx) goes with the last result folder of its scenario."""
        for folder in ("base_1", "base_2", "basement_1"):
            _touch_parquet(tmp_path / "output_parquet" / folder)
        excel = tmp_path / "output_excel"
        excel.mkdir()
        (excel / "output_base.xlsx").write_bytes(b"")
        (excel / "output_basement.xlsx").write_bytes(b"")
        mgr = ExecutedScenarioManager(tmp_path, ProjectSettings())
        mgr.delete_results([(1, "base")])
        assert (excel / "output_base.xlsx").is_file()
        assert mgr.check_outputs([(2, "base")])["2|base"]["has_excel"] is True
        mgr.delete_results([(2, "base")])
        assert sorted(f.name for f in excel.iterdir()) == ["output_basement.xlsx"]


# ---------------------------------------------------------------------------
# ExecutionManager — compound identity through the pipeline
# ---------------------------------------------------------------------------

def _make_mgr(project_path: Path) -> ExecutionManager:
    return ExecutionManager(project_path, ProjectSettings())


def _make_scenario(name: str, source_number: int, source_name: str) -> ScenarioInfo:
    return ScenarioInfo(name=name, source_number=source_number, source_name=source_name,
                        source_path=Path("/project/input_sources") / source_name)


class TestExecutionManagerCompoundIdentity:
    def test_first_source_gets_suffixed_output_subdir(self, tmp_path):
        # Every output folder is suffixed so the folder name records the
        # source identity on its own.
        mgr = _make_mgr(tmp_path)
        job = mgr.add_jobs([_make_scenario("base", 1, "a.sqlite")])[0]
        assert job.output_subdir == "base_1"
        # No bare-ownership claim is made by writes anymore.
        assert mgr.settings.bare_output_owners == {}

    def test_second_source_with_same_name_also_suffixed(self, tmp_path):
        mgr = _make_mgr(tmp_path)
        first = mgr.add_jobs([_make_scenario("base", 1, "a.sqlite")])[0]
        second = mgr.add_jobs([_make_scenario("base", 2, "b.sqlite")])[0]
        assert first.output_subdir == "base_1"
        assert second.output_subdir == "base_2"
        assert mgr.settings.bare_output_owners == {}

    def test_add_jobs_distinct_input_urls_for_same_name(self, tmp_path):
        mgr = _make_mgr(tmp_path)
        jobs = mgr.add_jobs(
            [
                _make_scenario("base", 1, "a.sqlite"),
                _make_scenario("base", 2, "b.sqlite"),
            ]
        )
        assert jobs[0].input_db_url != jobs[1].input_db_url

    def test_each_job_reads_its_own_sources_file_of_the_same_name(self, tmp_path):
        """R05 B1: ``input_sources/model.sqlite`` (source 1) and an external ``model.sqlite`` (source 2).  Each
        job reads the file of its source; before, both read the external one (it was looked up by name)."""
        from flextool.sqlite_url import sqlite_url_string

        settings = ProjectSettings()
        settings.external_refs = {"model.sqlite": "../elsewhere/model.sqlite"}
        mgr = ExecutionManager(tmp_path, settings)
        internal = tmp_path / "input_sources" / "model.sqlite"
        external = (tmp_path / ".." / "elsewhere" / "model.sqlite").resolve()
        jobs = mgr.add_jobs([
            ScenarioInfo("base", 1, "model.sqlite", internal),
            ScenarioInfo("base", 2, "model.sqlite", external),
        ])
        assert [(j.output_subdir, j.input_db_url) for j in jobs] == [
            ("base_1", sqlite_url_string(internal)), ("base_2", sqlite_url_string(external))]

    def test_prune_does_not_cross_source(self, tmp_path):
        mgr = _make_mgr(tmp_path)
        old_src1 = mgr.add_jobs([_make_scenario("base", 1, "a.sqlite")])[0]
        old_src2 = mgr.add_jobs([_make_scenario("base", 2, "b.sqlite")])[0]
        old_src1.status = JobStatus.FAILED
        old_src2.status = JobStatus.FAILED

        new_src1 = mgr.add_jobs([_make_scenario("base", 1, "a.sqlite")])[0]
        new_src1.status = JobStatus.SUCCESS
        with mgr._lock:
            mgr._prune_old_jobs(new_src1)

        remaining = [(j.source_number, j.scenario_name, j.status) for j in mgr._jobs]
        assert (1, "base", JobStatus.FAILED) not in remaining
        assert (2, "base", JobStatus.FAILED) in remaining
        assert (1, "base", JobStatus.SUCCESS) in remaining

    def test_build_run_command_uses_job_output_subdir(self, tmp_path):
        mgr = _make_mgr(tmp_path)
        job = mgr.add_jobs([_make_scenario("base", 3, "src.sqlite")])[0]
        assert job.output_subdir == "base_3"
        cmd = mgr._build_run_command(job, tmp_path / "work" / "base_3")
        assert "--output-subdir" in cmd
        assert cmd[cmd.index("--output-subdir") + 1] == "base_3"


# ---------------------------------------------------------------------------
# One key form for every scenario list of the settings
# ---------------------------------------------------------------------------

def _recorded_folder(parent: Path, folder: str, scenario: str) -> Path:
    """``output_parquet/<folder>/`` whose run record names *scenario*."""
    path = parent / "output_parquet" / folder
    path.mkdir(parents=True)
    run_record.write_status_atomic(path, {"run_id": folder, "state": "succeeded", "input": {"scenario": scenario}})
    return path


class TestOneKeyForm:
    def test_a_bare_folder_round_trips_through_its_key(self, tmp_path):
        """Source 0 is a folder written from outside the window: its key names the folder itself (before, the key
        ``0|base_2030`` resolved to ``base_2030_0``, a folder nobody writes)."""
        from flextool.scenario_key import folder_key, key_folder

        assert resolve_subdir_for_read({}, 0, "base_2030") == "base_2030"
        bare = _recorded_folder(tmp_path, "base_2030", "base_2030")
        suffixed = _recorded_folder(tmp_path, "base_2", "base")
        assert folder_key(bare, {}) == "0|base_2030"
        assert folder_key(suffixed, {}) == "2|base"
        assert key_folder("0|base_2030", {}) == "base_2030"
        assert key_folder("2|base", {}) == "base_2"
        # A folder name stored by an earlier FlexTool names its folder.
        assert key_folder("base_2", {}) == "base_2"

    def test_the_prune_keeps_the_keys_of_existing_folders_in_one_form(self):
        """Folders on disk: base_1 (1|base), base_2 (2|base), cli (0|cli).  ``executed_scenario_order`` holding
        an old folder name, a key, a gone folder and a bare folder's key becomes [1|base, 2|base, 0|cli];
        ``scenario_order`` keeps the available pair only (before, it was pruned against bare names and emptied)."""
        from flextool.gui.scenario_lists import prune_dangling_scenario_state

        settings = ProjectSettings()
        settings.executed_scenario_order = ["base_1", "2|base", "gone_1", "0|cli"]
        settings.comp_plots_scenarios = ["1|base", "1|gone"]
        settings.comp_viewer_scenarios = ["base_2", "2|base"]
        settings.checked_executed_scenarios = ["0|cli"]
        settings.scenario_order = ["1|base", "1|gone", "2|base"]
        settings.checked_available_scenarios = ["1|base", "3|base"]
        folder_keys = {"base_1": "1|base", "base_2": "2|base", "cli": "0|cli"}
        assert prune_dangling_scenario_state(settings, {(1, "base"), (2, "base")}, folder_keys) is True
        assert settings.executed_scenario_order == ["1|base", "2|base", "0|cli"]
        assert settings.comp_plots_scenarios == ["1|base"]
        assert settings.comp_viewer_scenarios == ["2|base"]
        assert settings.checked_executed_scenarios == ["0|cli"]
        assert settings.scenario_order == ["1|base", "2|base"]
        assert settings.checked_available_scenarios == ["1|base"]
        # A second prune changes nothing.
        assert prune_dangling_scenario_state(settings, {(1, "base"), (2, "base")}, folder_keys) is False


class TestComparisonWorkbook:
    def test_open_and_the_status_take_the_recorded_workbook_only(self, tmp_path):
        """The project holds compare_10_scens.xlsx and compare_19_scens.xlsx; the last comparison was of 19
        folders.  Open gives compare_19 (before: the alphabetically first, compare_10); without a record neither
        Open nor the ✓ takes any compare_*.xlsx."""
        from flextool.gui.output_actions import OutputActionManager

        for name in ("compare_10_scens.xlsx", "compare_19_scens.xlsx"):
            (tmp_path / name).write_bytes(b"")
        settings = ProjectSettings()
        actions = OutputActionManager(tmp_path, settings)
        executed = ExecutedScenarioManager(tmp_path, settings)
        assert actions.find_comparison_excel() is None
        assert executed.check_comparison_outputs([])["has_comp_excel"] is False
        settings.comp_excel_workbook = "compare_19_scens.xlsx"
        assert actions.find_comparison_excel() == tmp_path / "compare_19_scens.xlsx"
        assert executed.check_comparison_outputs([])["has_comp_excel"] is True
        # A record that leaves the project folder is not opened.
        settings.comp_excel_workbook = "../compare_19_scens.xlsx"
        assert actions.find_comparison_excel() is None
