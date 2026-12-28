"""The keys of the per-run memos (``SpineDbReader.run_memo``): a value built from per-load state is reused only
for the same state.

A wrong key is a silent wrong result, so each memo is checked on the state it must key on: the anchor objects of
``_run_memo_on`` (the axis-enum vocabulary, the process classification frames), the active branch-anchor pairs of
``generation_prices``, and the Provider frames the inflow scaling read (kept per Provider, not on the run memo).
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from flextool.engine.input._param_shapes import _run_memo_on
from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
from flextool.engine.preprocess.emit._inflow_scaling import _frames
from flextool.engine.preprocess.params import _npv
from flextool.engine.preprocess.params._branch import (
    activate_branch_anchor_pairs,
    deactivate_branch_anchor_pairs,
)
from flextool.engine.preprocess.params._derived._process_method import (
    activate_process_methods,
    deactivate_process_methods,
    memo_on_process_methods,
)


class _Reader:
    """The memo of ``SpineDbReader.run_memo`` without a database."""

    def __init__(self) -> None:
        self._memo: dict = {}

    def run_memo(self, key, factory):
        if key not in self._memo:
            self._memo[key] = factory()
        return self._memo[key]


def _counting(value):
    calls = []

    def factory():
        calls.append(1)
        return value
    return factory, calls


def test_run_memo_on_keys_on_anchor_identity():
    """Equal but distinct anchors are different load states: the second computes its own value."""
    reader = _Reader()
    a = {"p": pl.Enum(["u1"])}
    b = {"p": pl.Enum(["u1"])}
    factory, calls = _counting("v")
    assert _run_memo_on(reader, ("k",), (a,), factory) == "v"
    assert _run_memo_on(reader, ("k",), (a,), factory) == "v"
    assert len(calls) == 1
    _run_memo_on(reader, ("k",), (b,), factory)
    _run_memo_on(reader, ("k",), (None,), factory)
    assert len(calls) == 3


def test_process_method_memo_follows_the_classification_frame():
    """A load whose ``input/process_method`` is another frame object recomputes; one sharing the frame (a level
    Provider seeded from the cascade's) reuses."""
    reader = _Reader()
    pm = pl.DataFrame({"process": ["u1"], "method": ["method_1way_1var_off"]})
    first, second, other = FlexDataProvider(), FlexDataProvider(), FlexDataProvider()
    first.put("input/process_method", pm)
    second.put("input/process_method", pm)
    other.put("input/process_method", pm.clone())
    factory, calls = _counting("v")
    for provider in (first, second, other):
        token = activate_process_methods(provider)
        try:
            memo_on_process_methods(reader, ("k",), factory)
        finally:
            deactivate_process_methods(token)
    assert len(calls) == 2


def test_generation_prices_memo_keys_on_rows_and_branch_anchors(monkeypatch):
    """The same rows reuse the prices; other rows, or other active branch-anchor pairs (a branch period then
    inherits its anchor's values), compute them."""
    calls = []

    def compute(source, rows, per_plant):
        calls.append((rows.height, per_plant))
        return rows
    monkeypatch.setattr(_npv, "_generation_prices", compute)
    reader = _Reader()
    rows = pl.DataFrame({"e": ["u1"], "cohort": ["u1:2"], "d": ["p2"], "d_salv": ["p3"]})
    _npv.generation_prices(reader, rows, per_plant=True)
    _npv.generation_prices(reader, rows.clone(), per_plant=True)
    assert len(calls) == 1
    _npv.generation_prices(reader, rows, per_plant=False)
    _npv.generation_prices(reader, rows.with_columns(d_salv=pl.lit("p4")), per_plant=True)
    assert len(calls) == 3
    token = activate_branch_anchor_pairs(pl.DataFrame({"anchor": ["p2"], "br": ["p2_wet"]}))
    try:
        _npv.generation_prices(reader, rows, per_plant=True)
    finally:
        deactivate_branch_anchor_pairs(token)
    assert len(calls) == 4


def test_inflow_scaling_memo_recomputes_when_a_read_frame_changes(monkeypatch):
    """The last call's result is reused while every Provider frame it read is equal (another roll of the solve),
    and recomputed when one differs or a key it found missing appears."""
    calls = []

    def compute(input_dir, solve_data_dir, provider):
        calls.append(1)
        series = provider.get("solve_data/pt_node_inflow")
        has_cap = provider.has("solve_data/node_full_timeline_flow")
        return {"solve_data/ptNode_inflow": series.with_columns(pl.col("value") * (2.0 if has_cap else 1.0))}
    monkeypatch.setattr(_frames, "_compute_inflow_scaling_outputs", compute)
    provider = FlexDataProvider()
    provider.put("solve_data/pt_node_inflow", pl.DataFrame({"node": ["n1"], "time": ["t1"], "value": [5.0]}))
    run = lambda: _frames._inflow_scaling_outputs(Path("input"), Path("solve_data"), provider)  # noqa: E731
    first = run()
    # A later roll writes an equal frame (a new object): the result is reused.
    provider.put("solve_data/pt_node_inflow", pl.DataFrame({"node": ["n1"], "time": ["t1"], "value": [5.0]}))
    assert run() is first
    assert len(calls) == 1
    provider.put("solve_data/pt_node_inflow", pl.DataFrame({"node": ["n1"], "time": ["t1"], "value": [6.0]}))
    assert run()["solve_data/ptNode_inflow"]["value"].to_list() == [6.0]
    provider.put("solve_data/node_full_timeline_flow", pl.DataFrame({"node": ["n1"], "value": [1.0]}))
    assert run()["solve_data/ptNode_inflow"]["value"].to_list() == [12.0]
    assert len(calls) == 3
