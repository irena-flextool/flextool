"""Integration test for the hierarchical dispatch tree (Stage 4.4).

Drives the real ``ResultViewer._populate_dispatch_tree`` method body against
on-disk parquet fixtures and a real ``ttk.Treeview``, using a lightweight
stand-in for the rest of the (heavy) viewer.  Verifies:

* each dispatchable nodeGroup becomes a parent (``dispatch_<ng>``);
* its member nodes become children (``dispatchnode_<node>``);
* a catch-all "Ungrouped nodes" parent holds nodes under no displayed group;
* node iids are distinct from group iids.

Must run under ``xvfb-run -a`` (creates a real Tk root).
"""

import tkinter as tk
from tkinter import ttk

import pandas as pd
import pytest

from flextool.gui.result_viewer import ResultViewer
from flextool.gui.result_viewer._helpers import (
    _DISPATCH_GROUP_PREFIX,
    _DISPATCH_NODE_PREFIX,
)
from flextool.scenario_comparison.data_models import TimeSeriesResults
from tests._support.result_frames import table


def _write_parquet(path, df):
    df.to_parquet(path)


def _make_node_d_ep(nodes):
    cols = pd.MultiIndex.from_tuples(
        [("scen", n, "From units") for n in nodes],
        names=["scenario", "node", "measure"],
    )
    return table(pd.DataFrame([[0.0] * len(nodes)], columns=cols))


class _FakeViewer:
    """Minimal stand-in exposing what ``_populate_dispatch_tree`` touches."""

    def __init__(self, root, project_path, scenario, results):
        self._plot_tree = ttk.Treeview(root)
        self._tree_entry_map = {}
        self._project_path = project_path
        self._scenario = scenario
        self._dispatch_results = results
        self._dispatch_scenario = ""
        self._dispatch_node_iids = {}
        self._last_dispatch_iid = None

    def _last_dispatch_target(self):
        return ResultViewer._last_dispatch_target(self)

    def _get_selected_scenarios(self):
        return [self._scenario]

    def _load_dispatch_data(self, scenario):
        # Results are pre-loaded in the fixture; node discovery reads
        # ``self._dispatch_results.node_d_ep`` directly.
        self._dispatch_scenario = scenario
        return True


@pytest.fixture()
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"No display available: {exc}")
    root.withdraw()
    yield root
    root.destroy()


def _children_of(tree, iid):
    return [tree.item(c, "text") for c in tree.get_children(iid)]


def test_hierarchical_tree_with_ungrouped(tk_root, tmp_path):
    scenario = "scenA"
    pdir = tmp_path / "output_parquet" / scenario
    pdir.mkdir(parents=True)

    # G1 + G2 flagged for dispatch; G3 has no members and must be dropped.
    _write_parquet(
        pdir / "nodeGroupDispatch.parquet",
        pd.DataFrame({"group": ["G1", "G2", "G3"]}),
    )
    _write_parquet(
        pdir / "group_node.parquet",
        pd.DataFrame(
            {"group": ["G1", "G1", "G2"], "node": ["n1", "n2", "n3"]}
        ),
    )

    # n4 belongs to no displayed group → "Ungrouped nodes".
    results = TimeSeriesResults()
    results.node_d_ep = _make_node_d_ep(["n1", "n2", "n3", "n4"])

    fake = _FakeViewer(tk_root, tmp_path, scenario, results)
    ResultViewer._populate_dispatch_tree(fake)

    tree = fake._plot_tree
    parents = list(tree.get_children(""))
    parent_labels = [tree.item(p, "text") for p in parents]

    assert parent_labels == ["G1", "G2", "Ungrouped nodes"]

    # Parent iids use the group prefix.
    assert parents == [
        f"{_DISPATCH_GROUP_PREFIX}G1",
        f"{_DISPATCH_GROUP_PREFIX}G2",
        f"{_DISPATCH_GROUP_PREFIX}Ungrouped nodes",
    ]

    # Children = member nodes (tree text), with node-prefixed iids.
    assert _children_of(tree, parents[0]) == ["n1", "n2"]
    assert _children_of(tree, parents[1]) == ["n3"]
    assert _children_of(tree, parents[2]) == ["n4"]

    g1_children = list(tree.get_children(parents[0]))
    assert all(c.startswith(_DISPATCH_NODE_PREFIX) for c in g1_children)
    # The iid→node map recovers the node name for the renderer.
    assert [fake._dispatch_node_iids[c] for c in g1_children] == ["n1", "n2"]

    # Node iids are distinct from group iids (disjoint prefixes).
    assert all(not c.startswith(_DISPATCH_NODE_PREFIX) for c in parents)
    assert all(
        not c.startswith(_DISPATCH_GROUP_PREFIX) for c in g1_children
    )

    # First parent auto-selected.
    assert tree.selection() == (f"{_DISPATCH_GROUP_PREFIX}G1",)


def test_node_in_multiple_groups(tk_root, tmp_path):
    scenario = "scenB"
    pdir = tmp_path / "output_parquet" / scenario
    pdir.mkdir(parents=True)

    _write_parquet(
        pdir / "nodeGroupDispatch.parquet",
        pd.DataFrame({"group": ["G1", "G2"]}),
    )
    _write_parquet(
        pdir / "group_node.parquet",
        pd.DataFrame({"group": ["G1", "G2"], "node": ["n1", "n1"]}),
    )

    results = TimeSeriesResults()
    results.node_d_ep = _make_node_d_ep(["n1"])

    fake = _FakeViewer(tk_root, tmp_path, scenario, results)
    ResultViewer._populate_dispatch_tree(fake)

    tree = fake._plot_tree
    parents = list(tree.get_children(""))
    # No "Ungrouped nodes" — n1 is grouped under both G1 and G2.
    assert [tree.item(p, "text") for p in parents] == ["G1", "G2"]
    assert _children_of(tree, parents[0]) == ["n1"]
    assert _children_of(tree, parents[1]) == ["n1"]

    # The same node under two groups gets two distinct (unique) child iids
    # that both map back to "n1".
    c0 = list(tree.get_children(parents[0]))
    c1 = list(tree.get_children(parents[1]))
    assert c0 != c1
    assert fake._dispatch_node_iids[c0[0]] == "n1"
    assert fake._dispatch_node_iids[c1[0]] == "n1"


def _scenario_tree(tmp_path, scenario, groups):
    """Write *scenario*'s dispatch groups ``{group: [nodes]}`` and return its results."""
    pdir = tmp_path / "output_parquet" / scenario
    pdir.mkdir(parents=True)
    _write_parquet(pdir / "nodeGroupDispatch.parquet", pd.DataFrame({"group": list(groups)}))
    pairs = [(g, n) for g, nodes in groups.items() for n in nodes]
    _write_parquet(pdir / "group_node.parquet",
                   pd.DataFrame({"group": [g for g, _ in pairs], "node": [n for _, n in pairs]}))
    results = TimeSeriesResults()
    results.node_d_ep = _make_node_d_ep(sorted({n for _, n in pairs}))
    return results


@pytest.mark.parametrize(("last", "expected"), [
    (("G1", "n2"), f"{_DISPATCH_NODE_PREFIX}1_0_n2"),     # node n2 under G1: at another position in B
    (("G1", None), f"{_DISPATCH_GROUP_PREFIX}G1"),        # nodeGroup G1, not the first group of B
    (("G1", "n1"), f"{_DISPATCH_GROUP_PREFIX}G0"),        # n1 is not in B: the first group
])
def test_a_scenario_switch_keeps_the_dispatch_item(tk_root, tmp_path, last, expected):
    """Scenario A has G1 = [n1, n2]; B has G0 = [n0] and G1 = [n2].  The item drawn last in A is selected again in
    B when B has it (the node's iid there is ``dispatchnode_1_0_n2``: group index 1, child index 0); otherwise B's
    first group.  Before, B always opened at its first group."""
    results_a = _scenario_tree(tmp_path, "A", {"G1": ["n1", "n2"]})
    results_b = _scenario_tree(tmp_path, "B", {"G0": ["n0"], "G1": ["n2"]})
    fake = _FakeViewer(tk_root, tmp_path, "A", results_a)
    ResultViewer._populate_dispatch_tree(fake)
    group, node = last
    fake._last_dispatch_iid = (
        f"{_DISPATCH_GROUP_PREFIX}{group}" if node is None
        else next(i for i, n in fake._dispatch_node_iids.items() if n == node)
    )
    fake._scenario = "B"
    fake._dispatch_results = results_b
    ResultViewer._populate_dispatch_tree(fake)
    assert fake._plot_tree.selection() == (expected,)
