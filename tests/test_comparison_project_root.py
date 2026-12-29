"""Project-root rooting for the scenario-comparison step.

The comparison run derives the project root from the participating scenarios'
``output_location`` values and uses it to (a) resolve the per-project
``plot_settings.yaml`` (``color_path``) and (b) re-root the *default*
``--plot-dir`` at ``<project_root>/output_plot_comparisons`` so Toolbox/GUI
comparison plots honour ``projects/<Name>/plot_settings.yaml``.  An explicit
``--plot-dir`` always wins; divergent/empty locations fall back to the old
CWD-relative behaviour and the bundled default template.
"""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tests._support.result_frames import table

from flextool.scenario_comparison.orchestrator import derive_project_root


# ---------------------------------------------------------------------------
# Pure predicate: derive_project_root
# ---------------------------------------------------------------------------

@unittest.skipIf(
    sys.platform == "win32",
    "uses POSIX absolute-path literals (/proj/...) that anchor to a drive on Windows",
)
class TestDeriveProjectRoot(unittest.TestCase):
    def test_all_equal(self) -> None:
        """All scenarios share one folder → that folder is the root."""
        folders = {"a": "/proj/p1", "b": "/proj/p1"}
        self.assertEqual(derive_project_root(folders), Path("/proj/p1"))

    def test_single_scenario(self) -> None:
        self.assertEqual(derive_project_root({"a": "/proj/p1"}), Path("/proj/p1"))

    def test_distinct_subdirs_rejected(self) -> None:
        """Distinct per-scenario subdirs are NOT a shared root → None.

        FlexTool's scenario_folders map every scenario of one project to the
        same value, so distinct folders mean distinct projects."""
        folders = {"a": "/proj/p1/sA", "b": "/proj/p1/sB"}
        self.assertIsNone(derive_project_root(folders))

    def test_divergent_trees_rejected(self) -> None:
        """Different projects → no shared folder → None."""
        folders = {"a": "/proj/p1/out", "b": "/proj/p2/out"}
        self.assertIsNone(derive_project_root(folders))

    def test_sibling_projects_rejected(self) -> None:
        """Sibling project folders must not collapse to their parent."""
        folders = {"a": "/home/u/projA", "b": "/home/u/projB"}
        self.assertIsNone(derive_project_root(folders))

    def test_empty_mapping(self) -> None:
        self.assertIsNone(derive_project_root({}))
        self.assertIsNone(derive_project_root(None))

    def test_empty_values(self) -> None:
        self.assertIsNone(derive_project_root({"a": "", "b": ""}))

    def test_normalizes_trailing_and_dots(self) -> None:
        folders = {"a": "/proj/p1/", "b": "/proj/p1/./"}
        self.assertEqual(derive_project_root(folders), Path("/proj/p1"))

    def test_parquet_base_dir_of_a_project_is_rooted_at_the_project(self) -> None:
        """--parquet-base-dir <project>/output_parquet (the window's and the documented terminal command): the
        project is the base dir's parent, where its plot_settings.yaml is."""
        folders = {"a": "/proj/p1/output_parquet", "b": "/proj/p1/output_parquet"}
        self.assertEqual(derive_project_root(folders, ""), Path("/proj/p1"))
        # Another base dir is its own root; in database mode the folder is the project whatever its name.
        self.assertEqual(derive_project_root({"a": "/proj/runs"}, ""), Path("/proj/runs"))
        self.assertEqual(derive_project_root({"a": "/proj/output_parquet"}, "output_parquet"),
                         Path("/proj/output_parquet"))


# ---------------------------------------------------------------------------
# run(): color_path + default plot-dir rooting
# ---------------------------------------------------------------------------

class TestRunProjectRooting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        # A project folder with its own plot_settings.yaml.
        self.project = self.tmp / "MyProject"
        self.project.mkdir()
        self.project_settings = self.project / "plot_settings.yaml"
        self.project_settings.write_text("scenarios:\n  scen_a: '#ff0000'\n")
        # Minimal plots config consumed by run().
        self.config_path = self.tmp / "config.yaml"
        self.config_path.write_text("plots:\n  test:\n    plot_name: test\n")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fake_results(self):
        from flextool.scenario_comparison.data_models import TimeSeriesResults

        res = TimeSeriesResults()
        res.unit_flow__dt = table(pd.DataFrame({"a": [1, 2]}))
        return res

    def _run(self, scenario_folders, *, plot_dir, plot_dir_is_default):
        captured: dict = {}

        def _capture_plans(*args, **kwargs):
            captured["color_path"] = kwargs.get("color_path")
            return []

        def _capture_plot(*args, **kwargs):
            captured["write_plot_data"] = kwargs.get("write_plot_data")

        with (
            patch(
                "flextool.scenario_comparison.orchestrator.get_scenario_results",
                return_value=(scenario_folders, self._fake_results()),
            ),
            patch(
                "flextool.scenario_comparison.orchestrator.combine_dispatch_mappings",
            ),
            patch(
                "flextool.scenario_comparison.orchestrator.compute_all_plot_plans",
                side_effect=_capture_plans,
            ),
            patch(
                "flextool.scenario_comparison.orchestrator.write_plot_files",
                side_effect=_capture_plot,
            ),
        ):
            from flextool.scenario_comparison.orchestrator import run

            run(
                db_url=None,
                parquet_subdir="",
                plot_dir=plot_dir,
                output_config_path=str(self.config_path),
                active_configs=["default"],
                plot_rows=[0, 167],
                write_to_xlsx=False,
                write_dispatch_xlsx=False,
                dispatch_plots=False,
                scenario_folders=scenario_folders,
                plot_dir_is_default=plot_dir_is_default,
            )
        return captured

    def test_shared_project_root_uses_project_settings_and_default_dir(self) -> None:
        """All scenarios share <project> → color_path is the project's own
        plot_settings.yaml and the default plot dir is rooted in the project."""
        folders = {"scen_a": str(self.project), "scen_b": str(self.project)}
        captured = self._run(
            folders,
            plot_dir="output_plot_comparisons",
            plot_dir_is_default=True,
        )
        # color_path chosen over the bundled default.
        self.assertEqual(Path(captured["color_path"]), self.project_settings)
        # Default plot dir re-rooted into the project.
        expected_dir = self.project / "output_plot_comparisons"
        self.assertTrue(
            expected_dir.is_dir(),
            f"expected {expected_dir} to be created; "
            f"contents: {list(self.project.iterdir())}",
        )

    def test_parquet_base_dir_reads_the_project_settings(self) -> None:
        """--parquet-base-dir <project>/output_parquet: the project's plot_settings.yaml (before: the bundled default,
        then a stray output_parquet/plot_settings.yaml the dispatch seed created), and the default plot dir in the
        project."""
        parquet = self.project / "output_parquet"
        parquet.mkdir()
        folders = {"scen_a": str(parquet), "scen_b": str(parquet)}
        captured = self._run(folders, plot_dir="output_plot_comparisons", plot_dir_is_default=True)
        self.assertEqual(Path(captured["color_path"]), self.project_settings)
        self.assertTrue((self.project / "output_plot_comparisons").is_dir())
        self.assertFalse((parquet / "plot_settings.yaml").exists())

    def test_plot_settings_key_writes_plot_data(self) -> None:
        """``write_plot_data: true`` in the project's plot_settings.yaml turns the plotted-data CSVs on for
        the comparison plots too, without the command-line flag."""
        folders = {"scen_a": str(self.project), "scen_b": str(self.project)}
        self.assertFalse(self._run(folders, plot_dir="output_plot_comparisons",
                                   plot_dir_is_default=True)["write_plot_data"])
        self.project_settings.write_text("write_plot_data: true\n")
        # The settings file is cached by modification time: make the rewrite visibly newer.
        st = self.project_settings.stat()
        os.utime(self.project_settings, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
        self.assertTrue(self._run(folders, plot_dir="output_plot_comparisons",
                                  plot_dir_is_default=True)["write_plot_data"])

    def test_explicit_plot_dir_wins(self) -> None:
        """An explicit --plot-dir is used verbatim even with a shared root,
        but color_path still resolves against the project root."""
        explicit = self.tmp / "explicit_out"
        folders = {"scen_a": str(self.project), "scen_b": str(self.project)}
        captured = self._run(
            folders,
            plot_dir=str(explicit),
            plot_dir_is_default=False,
        )
        # Explicit dir created; project default dir NOT created.
        self.assertTrue(explicit.is_dir())
        self.assertFalse((self.project / "output_plot_comparisons").exists())
        # color_path still resolves to the project file (4-tier rooting).
        self.assertEqual(Path(captured["color_path"]), self.project_settings)

    def test_divergent_locations_fall_back_to_bundled_default(self) -> None:
        """Scenarios in genuinely different projects → no sensible common
        root → CWD-relative plot dir + bundled default template, no crash."""
        from flextool.plot_outputs.color_template import _default_path

        folders = {"scen_a": "/proj/pA/out", "scen_b": "/proj/pB/out"}
        old_cwd = Path.cwd()

        os.chdir(self.tmp)
        try:
            captured = self._run(
                folders,
                plot_dir="output_plot_comparisons",
                plot_dir_is_default=True,
            )
        finally:
            os.chdir(old_cwd)
        # Bundled default chosen (no per-project file found).
        self.assertEqual(Path(captured["color_path"]), Path(_default_path()))
        # CWD-relative dir created; nothing rooted into a phantom project.
        self.assertTrue((self.tmp / "output_plot_comparisons").is_dir())


if __name__ == "__main__":
    unittest.main()
