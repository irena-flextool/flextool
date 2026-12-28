"""Regression test for the result-viewer recolor-on-save flow.

Reproduces and guards the bug where editing an entity color in the
"Colors, order..." editor and saving did NOT recolor the currently
displayed single-mode plot, because the viewer was showing an on-disk
plot-plan without the ``color_category`` / ``color_entity_class`` hints
(the plot configuration got its ``color_entity_class`` after the run).  An
in-place ``rebuild_plan_color_map`` on such a plan ignores
the edited ``plot_settings.yaml`` ``entities`` section and silently
reverts to palette colors, so the displayed colors never change.

The fix forces a from-scratch plan recompute (bypassing the stale disk
plan) when the cached/disk plan has no usable color hints — see
``ResultViewer._on_change_colors`` / ``_force_plan_recompute``.

This test drives the REAL ``ResultViewer._display_from_parquet`` and
``_on_change_colors`` method bodies against on-disk parquet + plan
fixtures, using a lightweight stand-in for the heavy parts of the viewer
(the same approach as ``test_result_viewer_dispatch_tree``).  It captures
the actual displayed figure's fill colors before and after the edit.

Must run under ``xvfb-run -a`` (creates a real Tk root).
"""

import tkinter as tk

import matplotlib
matplotlib.use("Agg")

import json
import numpy as np
import pandas as pd
import pytest
import yaml

from flextool.gui.result_viewer import ResultViewer

SCEN = "S1"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture()
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No display available: {exc}")
    root.withdraw()
    yield root
    root.destroy()


class _FakeVar:
    def __init__(self, v):
        self._v = v

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


class _FakeCanvas:
    def __init__(self):
        self.figure = None
        self.message = None

    def display_figure(self, fig):
        self.figure = fig

    def show_message(self, text):
        self.message = text

    def available_size_in(self):
        return None             # not laid out: the configured sizes


class _SyncExecutor:
    """Run submitted work inline so the (single-threaded) test stays on the
    Tk main thread — avoids the cross-thread ``after`` fragility while still
    exercising the real ``_build_figure_from_plan_async`` body."""

    def submit(self, fn, *a, **k):
        fn(*a, **k)


class _RecolorViewer(ResultViewer):
    """Subclass that skips the heavy ``__init__`` but reuses the real
    ``_display_from_parquet`` / ``_on_change_colors`` / async-build bodies."""

    def __init__(self, root, project_path, plot_cfg, settings_path):
        self._root = root
        self._project_path = project_path
        self._plot_cfg = plot_cfg
        self._settings_path = settings_path
        self._plot_canvas = _FakeCanvas()
        self._executor = _SyncExecutor()
        self._render_gen = 0
        self._live_plan = None
        self._live_plan_key = ("", "", "")
        self._force_plan_recompute = False
        # Dispatch order/ylim caches _apply_color_settings invalidates.
        self._dispatch_ylims = {}
        self._dispatch_columns = {}
        self._break_times_cache = {}
        self._period_weights_cache = {}
        self._start_var = _FakeVar(0)
        self._duration_var = _FakeVar(24)
        self._file_index = 0
        self._file_count = 1

    # Single-mode replot dispatch (mirrors the real _trigger_replot path).
    _replot_target = None

    def _trigger_replot(self):
        scen, entry, variant = self._replot_target
        self._display_from_parquet(scen, entry, variant)

    # With the synchronous executor everything runs on the main thread, so the
    # post to the main thread runs the callback inline exactly as the main
    # window's queue eventually would.
    def _post_to_main(self, fn, *args):
        fn(*args)

    # Real PlotConfig from our in-memory config dict.
    def _load_plot_config(self, result_key, sub_config):
        from flextool.plot_outputs.config import PlotConfig

        raw = dict(self._plot_cfg[result_key])
        name = raw.pop("plot_name", None)
        return PlotConfig(plot_name=name, **raw)

    # No-op heavy helpers not under test.
    def _apply_axis_manifest(self, plan, result_key, sub_config):
        return None

    def _update_time_range(self, n):
        return None

    def _update_file_nav(self):
        return None

    def _schedule_placeholder(self, generation, text):
        return None

    def _cancel_placeholder(self):
        return None

    def _get_axis_manifest(self):
        return None

    def _get_axis_active_scenarios(self):
        return None


class _Variant:
    result_key = "storage_state_dt_e"
    sub_config = "default"
    full_name = "Storage state"


def _write_template(path, entities_storage):
    path.write_text(
        yaml.safe_dump({"entities": {"storage": entities_storage}}, sort_keys=False)
    )


def _collect_fill_colors(fig):
    """Rounded RGBA face colors of stacked-area collections + bar patches."""
    colors = set()
    for ax in fig.get_axes():
        for coll in ax.collections:
            try:
                fc = coll.get_facecolor()
            except Exception:  # noqa: BLE001
                continue
            for c in np.atleast_2d(fc):
                colors.add(tuple(round(float(x), 4) for x in c))
        for patch in ax.patches:
            try:
                colors.add(tuple(round(float(x), 4) for x in patch.get_facecolor()))
            except Exception:  # noqa: BLE001
                pass
    return colors


def _make_project(tmp_path, *, without_hints, empty_initial):
    """Build a project dir with a storage-state parquet + a pre-computed disk
    plan.  ``without_hints`` empties the color hints of the saved plan (the plot
    configuration got its ``color_entity_class`` after the run).  ``empty_initial`` leaves the
    project ``plot_settings.yaml`` with no entity colors at compute time."""
    from flextool.plot_outputs import color_template as ct
    from tests._support.plot_figures import save_plans

    proj = tmp_path / "proj"
    pdir = proj / "output_parquet" / SCEN
    pdir.mkdir(parents=True)

    nodes = ("node_a", "node_b", "node_c")
    rng = np.random.default_rng(1)
    index = pd.Index(range(24), name="time")
    df = pd.DataFrame(
        rng.random((24, len(nodes))) * 50.0,
        index=index,
        columns=pd.MultiIndex.from_arrays([list(nodes)], names=["storage"]),
    )

    # Parquet as the viewer reads it: 'scenario' as the top column level.
    disk_df = df.copy()
    disk_df.columns = pd.MultiIndex.from_tuples(
        [(SCEN, n) for n in nodes], names=["scenario", "storage"]
    )
    disk_df.to_parquet(pdir / "storage_state_dt_e.parquet")

    settings_path = proj / "plot_settings.yaml"
    if empty_initial:
        _write_template(settings_path, {})
    else:
        _write_template(
            settings_path,
            {"node_a": "#ff0000", "node_b": "#00ff00", "node_c": "#0000ff"},
        )

    plot_cfg = {
        "storage_state_dt_e": {
            "plot_name": "Storage state",
            "map_dimensions_for_plots": ["t_e", "t_s"],
            "legend": "shared",
            "color_entity_class": "storage",
        }
    }

    ct._clear_cache()
    plan_dir = save_plans({"storage_state_dt_e": df}, plot_cfg, pdir, color_path=settings_path)
    assert (plan_dir / "storage_state_dt_e__default_plan.json").is_file()

    if without_hints:
        jp = plan_dir / "storage_state_dt_e__default_plan.json"
        meta = json.loads(jp.read_text())
        assert meta["color_entity_class"] == "storage"
        meta.update(color_category=None, color_entity_class=None)
        jp.write_text(json.dumps(meta))

    return proj, settings_path, plot_cfg


def _simulate_edit_and_save(viewer, settings_path, new_node_colors, monkeypatch):
    """Edit the project template, then drive the REAL recolor path.

    The picker is non-modal and runs the recolor on each Apply via its
    ``on_apply`` callback.  We stub the picker to immediately edit the file
    and invoke ``on_apply`` (= one Apply click), exercising the real
    ``_on_change_colors`` -> ``_apply_color_settings`` body."""
    import flextool.gui.dialogs.plot_settings_picker as psp_mod
    import flextool.gui.project_utils as pu_mod

    class _FakePicker:
        def __init__(self, parent, path, on_apply=None):
            _write_template(path, new_node_colors)
            if on_apply is not None:
                on_apply()

    monkeypatch.setattr(psp_mod, "PlotSettingsPicker", _FakePicker)
    monkeypatch.setattr(pu_mod, "seed_plot_settings", lambda p: settings_path)
    viewer._on_change_colors()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

# Edited colors → rounded RGB the figure should display.
_EDITED = {
    "node_a": "#202020",  # 0.1255
    "node_b": "#303030",  # 0.1882
    "node_c": "#404040",  # 0.2510
}
_EDITED_RGB = {
    (0.1255, 0.1255, 0.1255, 1.0),
    (0.1882, 0.1882, 0.1882, 1.0),
    (0.251, 0.251, 0.251, 1.0),
}


@pytest.mark.parametrize(
    "without_hints,empty_initial",
    [
        (False, False),  # fresh hinted disk plan (in-place rebuild path)
        (True, False),   # disk plan without hints, colors set at compute time
        (True, True),    # disk plan without hints, no initial colors — user symptom
    ],
)
def test_recolor_updates_displayed_plot(
    tk_root, tmp_path, monkeypatch, without_hints, empty_initial
):
    proj, settings_path, plot_cfg = _make_project(
        tmp_path, without_hints=without_hints, empty_initial=empty_initial
    )

    viewer = _RecolorViewer(tk_root, proj, plot_cfg, settings_path)
    variant = _Variant()
    viewer._replot_target = (SCEN, None, variant)

    # Initial render.
    viewer._display_from_parquet(SCEN, None, variant)
    assert viewer._plot_canvas.figure is not None, viewer._plot_canvas.message

    # Edit colors to a distinctive set and "save".
    _simulate_edit_and_save(viewer, settings_path, _EDITED, monkeypatch)
    assert viewer._plot_canvas.figure is not None, viewer._plot_canvas.message

    after = _collect_fill_colors(viewer._plot_canvas.figure)

    # The displayed figure must now contain exactly the EDITED entity colors.
    assert _EDITED_RGB.issubset(after), (
        f"displayed colors did not update to the edit "
        f"(without_hints={without_hints}, empty_initial={empty_initial}): {sorted(after)}"
    )
    # And the live plan now carries the edited colors (so subsequent
    # in-place rebuilds work too).
    assert viewer._live_plan is not None
    cm = viewer._live_plan.shared_color_map
    assert cm is not None
    rounded = {tuple(round(float(x), 4) for x in v) for v in cm.values()}
    assert rounded == {
        (0.1255, 0.1255, 0.1255),
        (0.1882, 0.1882, 0.1882),
        (0.251, 0.251, 0.251),
    }


@pytest.mark.parametrize("without_hints", [False, True])
def test_disk_plan_reapplies_current_template_on_load(
    tk_root, tmp_path, monkeypatch, without_hints
):
    """A disk plan baked with OLD colors must adopt the CURRENT
    ``plot_settings.yaml`` when it is loaded (e.g. on a scenario switch) —
    not only when the user re-saves.

    Regression for: colors/order edited & saved while viewing one scenario
    vanished when switching to another scenario (and on returning), because
    each scenario loaded its own stale baked disk plan.
    """
    from flextool.plot_outputs import color_template as ct

    # Disk plan baked with red/green/blue.
    proj, settings_path, plot_cfg = _make_project(
        tmp_path, without_hints=without_hints, empty_initial=False,
    )
    # Simulate an edit saved in ANOTHER scenario session: the file now holds
    # the EDITED colors, but THIS scenario's disk plan is still the old bake.
    _write_template(settings_path, _EDITED)
    ct._clear_cache()

    viewer = _RecolorViewer(tk_root, proj, plot_cfg, settings_path)
    variant = _Variant()
    viewer._replot_target = (SCEN, None, variant)

    # Fresh load (NO force_recompute, NO save) → loads the stale disk plan.
    viewer._display_from_parquet(SCEN, None, variant)
    assert viewer._plot_canvas.figure is not None, viewer._plot_canvas.message

    after = _collect_fill_colors(viewer._plot_canvas.figure)
    assert _EDITED_RGB.issubset(after), (
        f"disk plan was not recolored from the current template on load "
        f"(without_hints={without_hints}): {sorted(after)}"
    )


def test_plan_saved_by_an_earlier_version_is_computed_again_without_a_message(tk_root, tmp_path, caplog):
    """A result folder of FlexTool 4.8.1 (plan schema 5: other fields, the table in ``processed_df``) opens as a new one:
    the viewer computes the plot from the result table, says nothing in the log, and leaves the old plan as it is."""
    import logging

    proj, settings_path, plot_cfg = _make_project(tmp_path, without_hints=False, empty_initial=False)
    plan_json = proj / "output_parquet" / SCEN / "plot_plans" / "storage_state_dt_e__default_plan.json"
    old = json.dumps({"schema_version": 5, "chart_type": "stack", "plot_name": "Storage state", "total_file_count": 1,
                      "file_batches": [[[["scenario"], "S1"]]], "shared_color_map": {"node_a": [0.0, 0.0, 0.0]},
                      "time_index_values": ["0"], "color_entity_class": "storage"})
    plan_json.write_text(old, encoding="utf-8")
    viewer = _RecolorViewer(tk_root, proj, plot_cfg, settings_path)
    with caplog.at_level(logging.WARNING):
        viewer._display_from_parquet(SCEN, None, _Variant())
    assert viewer._plot_canvas.figure is not None, viewer._plot_canvas.message
    # The colours of the settings (red, green, blue), not the old plan's black.
    assert _collect_fill_colors(viewer._plot_canvas.figure) >= {(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 0.0, 1.0, 1.0)}
    assert [r.getMessage() for r in caplog.records] == []
    assert plan_json.read_text(encoding="utf-8") == old


def test_disk_plan_is_computed_again_when_the_settings_reorder_its_entities(tmp_path):
    """The order of the entities decides the subplots of a saved plan, so a plan made before the settings listed them in
    another order is computed again; one whose order they do not change is used as it is."""
    import types

    from flextool.gui.result_viewer import ResultViewer
    from flextool.plot_outputs import color_template as ct
    from flextool.plot_outputs.config import PlotConfig
    from tests._support.plot_figures import live_plan

    index = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    df = pd.DataFrame({"n1": [1.0, 2.0], "n2": [3.0, 4.0]}, index=index).rename_axis(columns="node")
    cfg = PlotConfig(map_dimensions_for_plots=["dt_e", "tt_u"])
    plan = live_plan(df, cfg, "x")
    viewer = types.SimpleNamespace(_project_path=tmp_path, _compute_scenario_live_plan=lambda *_: "computed again")

    def loaded(listed: list[str]):
        (tmp_path / "plot_settings.yaml").write_text(
            "entities:\n  node:\n" + "".join(f"    {n}: '#111111'\n" for n in listed), encoding="utf-8")
        ct._clear_cache()
        return ResultViewer._reapply_template_to_plan(viewer, plan, "S", cfg, "x", None, "k")

    assert loaded(["n1", "n2"]) is plan
    assert loaded(["n2", "n1"]) == "computed again"


def test_dispatch_order_cache_invalidated_on_settings_change(tmp_path):
    """The frozen dispatch order/ylim caches drop when plot_settings.yaml
    changes, so an edited order is honored on a plain navigate (not only
    after the picker Apply / a rescan)."""
    import os
    import types

    from flextool.gui.result_viewer import ResultViewer

    settings = tmp_path / "plot_settings.yaml"
    settings.write_text("entities: {}\n", encoding="utf-8")

    stub = types.SimpleNamespace(
        _project_path=tmp_path,
        _dispatch_columns={"NG": ["a", "b"]},
        _dispatch_ylims={"NG": (0.0, 1.0)},
        _dispatch_order_settings_mtime=None,
    )
    invalidate = types.MethodType(
        ResultViewer._maybe_invalidate_dispatch_order_on_settings_change, stub,
    )

    # First call stamps the mtime and clears the (unstamped) caches.
    invalidate()
    assert stub._dispatch_columns == {} and stub._dispatch_ylims == {}
    assert stub._dispatch_order_settings_mtime is not None

    # No file change → caches preserved.
    stub._dispatch_columns = {"NG": ["a"]}
    stub._dispatch_ylims = {"NG": (0.0, 1.0)}
    invalidate()
    assert stub._dispatch_columns == {"NG": ["a"]}

    # Bump the file mtime (a save / live edit) → caches dropped again.
    st = settings.stat()
    os.utime(settings, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    invalidate()
    assert stub._dispatch_columns == {} and stub._dispatch_ylims == {}


def test_display_dispatch_iid_records_last_iid():
    """_display_dispatch_iid remembers the last iid it actually rendered, so a
    later selection-less refresh can fall back to it."""
    import types

    from flextool.gui.result_viewer import ResultViewer

    rendered = []
    stub = types.SimpleNamespace(
        _last_dispatch_iid=None,
        _dispatch_node_iids={"dispatchnode_n1": "n1"},
        _display_dispatch=lambda scen, label: rendered.append(("group", label)),
        _display_node_dispatch=lambda scen, node: rendered.append(("node", node)),
        _plot_canvas=types.SimpleNamespace(show_message=lambda m: None),
        _offer_dispatch_views=lambda scen, kind, entity: "Dispatch",
        _supersede_render=lambda: None,
        _file_index=0,
        _file_count=1,
        _update_file_nav=lambda: None,
    )
    route = types.MethodType(ResultViewer._display_dispatch_iid, stub)

    route("S1", "dispatch_north")           # nodeGroup
    assert stub._last_dispatch_iid == "dispatch_north"
    route("S1", "dispatchnode_n1")            # node
    assert stub._last_dispatch_iid == "dispatchnode_n1"
    # The non-plotting "Ungrouped nodes" container must NOT overwrite it.
    route("S1", "dispatch_Ungrouped nodes")
    assert stub._last_dispatch_iid == "dispatchnode_n1"
    assert rendered == [("group", "north"), ("node", "n1")]


def test_trigger_replot_dispatch_falls_back_to_last_iid_when_no_selection():
    """A live colors/order edit refreshes via _trigger_replot; with an empty
    dispatch-tree selection it must still re-render the last dispatch iid
    (not silently no-op)."""
    import types

    from flextool.gui.result_viewer import ResultViewer

    calls = []

    class _Tree:
        def __init__(self, sel):
            self._sel = sel

        def selection(self):
            return self._sel

        def exists(self, iid):
            return True

    def _make(sel, last):
        return types.SimpleNamespace(
            _mode=types.SimpleNamespace(get=lambda: "dispatch"),
            _get_selected_scenarios=lambda: ["S1"],
            _plot_tree=_Tree(sel),
            _last_dispatch_iid=last,
            _plot_canvas=types.SimpleNamespace(show_message=lambda m: None),
            _display_dispatch_iid=lambda scen, iid: calls.append((scen, iid)),
            _supersede_render=lambda: None,
        )

    # Empty selection → falls back to the last rendered dispatch iid.
    replot = types.MethodType(ResultViewer._trigger_replot, _make((), "dispatch_north"))
    replot()
    assert calls == [("S1", "dispatch_north")]

    # Live selection present → uses it (preferred over the fallback).
    calls.clear()
    replot = types.MethodType(
        ResultViewer._trigger_replot, _make(("dispatch_south",), "dispatch_north"))
    replot()
    assert calls == [("S1", "dispatch_south")]

    # No selection and no last iid → clean no-op (no crash).
    calls.clear()
    replot = types.MethodType(ResultViewer._trigger_replot, _make((), None))
    replot()
    assert calls == []


@pytest.mark.parametrize(("plan_result", "message"),
                         [(RuntimeError("boom"), "Plot error: boom"),
                          (None, "No plottable data for Storage state")])
def test_a_plot_without_a_plan_shows_why(tk_root, tmp_path, monkeypatch, plan_result, message):
    """The plan is the viewer's only way to draw a plot: when it cannot be built the error is shown (no figure
    drawn another way), and a plan without data says so."""
    import shutil

    import flextool.plot_outputs.plan as plan_mod

    proj, settings_path, plot_cfg = _make_project(tmp_path, without_hints=False, empty_initial=False)
    shutil.rmtree(proj / "output_parquet" / SCEN / "plot_plans")      # no saved plan: computed live

    def _live_plan(*args, **kwargs):
        if isinstance(plan_result, Exception):
            raise plan_result
        return plan_result

    monkeypatch.setattr(plan_mod, "compute_live_plan", _live_plan)
    viewer = _RecolorViewer(tk_root, proj, plot_cfg, settings_path)
    viewer._file_count, viewer._file_index = 5, 2          # the previous plot's pages
    viewer._display_from_parquet(SCEN, None, _Variant())
    assert viewer._plot_canvas.figure is None
    assert viewer._plot_canvas.message == message
    assert (viewer._file_count, viewer._file_index) == (1, 0)
