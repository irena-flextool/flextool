"""Benders stall-guard domain wrapper: worst-offender selection + the assembled
stall diagnostic's FlexTool vocabulary.

The generic tail-off detector (``polar_high.StallMonitor``) is unit-tested in
polar-high; here we pin the FlexTool-side pieces the plan calls for:

* ``_stall_worst_offenders`` — pure selection of the ROOT (dominant stand-alone
  cost) and SYMPTOM (worst penalty-flow) node groups from two ``{region: cost}``
  maps, à la ``test_benders_cut_tolerance``'s pure-function style, including the
  tie and zero-autarky edge cases.
* the text of the error (``_raise_stalled``) names the node groups with their
  ratios, and stays in FlexTool class vocabulary (the ``_FORBIDDEN`` regex — no
  trade/pipe/line/region literals), also where it is put together from
  variables, which ``test_benders_failure_messages`` cannot see.
* the env resolver ``FLEXTOOL_BENDERS_MAX_STALL`` mirrors the workers knob.
"""

from __future__ import annotations

import re

import pytest
from polar_high.benders import BendersStalled

from flextool.engine.solve._benders import (
    _raise_stalled,
    _resolve_benders_max_stall,
    _stall_worst_offenders,
    _STALL_WINDOW_DEFAULT,
)

# Same model-instance vocabulary ban as test_benders_failure_messages.
_FORBIDDEN = re.compile(r"\b(trade|pipe|pipeline|line|region|regions)\b", re.I)


# ---------------------------------------------------------------------------
# _stall_worst_offenders — pure selection
# ---------------------------------------------------------------------------
def test_root_is_dominant_autarky_and_symptom_is_worst_ratio():
    """KOR-like case: one node group dominates stand-alone cost (root) and is
    also the worst penalty-flow ratio (symptom) — they coincide."""
    autarky = {"decomp_A": 5.0e5, "decomp_B": 8.0e6, "decomp_KOR": 8.62e9}
    # At the stalled iter KOR is forced worst into penalty flow (2000x its own
    # stand-alone cost vs ~1000x for the others).
    region_costs = {
        "decomp_A": 5.0e8,   # 1000x
        "decomp_B": 8.0e9,   # 1000x
        "decomp_KOR": 1.72e13,  # ~2000x
    }
    root, autarky_ratio, symptom, symptom_ratio = _stall_worst_offenders(
        autarky, region_costs
    )
    assert root == "decomp_KOR"
    # 8.62e9 / 8.0e6 ≈ 1077.
    assert 1000 < autarky_ratio < 1100
    assert symptom == "decomp_KOR"
    assert symptom_ratio > 1900  # ~2000x its stand-alone cost


def test_root_and_symptom_can_differ():
    """Root (dominant stand-alone) and symptom (worst current ratio) need not
    coincide — the message names both when they diverge."""
    autarky = {"decomp_X": 1.0e10, "decomp_Y": 1.0e6}
    # X carries a modest recourse; Y is forced deep into penalty flow.
    region_costs = {"decomp_X": 2.0e10, "decomp_Y": 5.0e9}
    root, _, symptom, symptom_ratio = _stall_worst_offenders(autarky, region_costs)
    assert root == "decomp_X"  # dominant stand-alone
    assert symptom == "decomp_Y"  # 5e9 / 1e6 = 5000x >> X's 2x
    assert symptom_ratio > 4000


def test_tie_breaks_on_name_deterministically():
    """Equal autarky magnitudes break on name (sorted) so the pick is stable."""
    autarky = {"decomp_B": 1.0e9, "decomp_A": 1.0e9}
    region_costs = {"decomp_B": 1.0e9, "decomp_A": 1.0e9}
    root, autarky_ratio, symptom, _ = _stall_worst_offenders(autarky, region_costs)
    assert root == "decomp_A"  # name-sorted tie-break
    # Ratio uses the next-largest (equal) autarky ⇒ 1e9 / 1e9 = 1.0.
    assert abs(autarky_ratio - 1.0) < 1e-9
    assert symptom == "decomp_A"


def test_zero_autarky_region_does_not_divide_by_zero():
    """A near-zero-autarky node group forced into penalty flow must not blow up
    the ratio (the max(1, ·) denominator guard)."""
    autarky = {"decomp_Z": 0.0, "decomp_W": 5.0e6}
    region_costs = {"decomp_Z": 3.0e9, "decomp_W": 1.0e7}
    root, autarky_ratio, symptom, symptom_ratio = _stall_worst_offenders(
        autarky, region_costs
    )
    # W dominates stand-alone (Z is zero); ratio uses second-largest (0) ⇒
    # 5e6 / max(1,0) = 5e6.
    assert root == "decomp_W"
    assert autarky_ratio == 5.0e6
    # Z's symptom ratio is finite (3e9 / max(1,0) = 3e9), not inf/NaN.
    assert symptom == "decomp_Z"
    assert symptom_ratio == 3.0e9


def test_single_region_degrades_gracefully():
    autarky = {"decomp_only": 4.0e6}
    root, autarky_ratio, symptom, symptom_ratio = _stall_worst_offenders(
        autarky, {"decomp_only": 4.0e9}
    )
    assert root == "decomp_only"
    assert autarky_ratio == 4.0e6  # / max(1, second=0)
    assert symptom == "decomp_only"


def test_empty_inputs_degrade_gracefully():
    assert _stall_worst_offenders({}, {}) == ("", 1.0, "", 1.0)


# ---------------------------------------------------------------------------
# The error text
# ---------------------------------------------------------------------------
def _stalled(sub_costs: dict, sub_reference_costs: dict) -> str:
    """The text of the error that ends a stalled run with these costs of the node groups: in the last iteration, and
    alone (without the others)."""
    with pytest.raises(RuntimeError) as error:
        _raise_stalled(BendersStalled("stalled (synthetic)", iteration=9, gap=1.02, tol=1e-4, window=8,
                                      reference_scale=1.0, sub_costs=sub_costs,
                                      sub_reference_costs=sub_reference_costs))
    message = str(error.value)
    offenders = sorted({m.group(0).lower() for m in _FORBIDDEN.finditer(message)})
    assert not offenders, f"model-instance vocab leaked: {offenders}\n{message}"
    return message


def test_stall_message_names_cause_and_symptom():
    """``decomp_X`` costs the most alone, 1e10 / 1e6 = 10000 times the next; ``decomp_Y`` is the one in penalty flow,
    5e9 / 1e6 = 5000 times its cost alone (X: 2e8 / 1e10)."""
    message = _stalled({"decomp_X": 2.0e8, "decomp_Y": 5.0e9}, {"decomp_X": 1.0e10, "decomp_Y": 1.0e6})
    assert ("Node group 'decomp_X' is the likely cause — its stand-alone cost is already 10000x the next largest"
            in message)
    assert "node group 'decomp_Y' is the one forced worst into penalty/slack flow (5000x its stand-alone cost)" in message
    assert "not improved for 8 iterations" in message and "iteration 9" in message
    assert "What this means:" in message and "How to avoid it:" in message


def test_stall_message_names_one_node_group_that_is_both():
    """``decomp_KOR``: 8e9 / 8e6 = 1000 times the next alone, and 1.6e13 / 8e9 = 2000 times its cost alone now."""
    message = _stalled({"decomp_B": 8.0e9, "decomp_KOR": 1.6e13}, {"decomp_B": 8.0e6, "decomp_KOR": 8.0e9})
    assert "Node group 'decomp_KOR' is the likely cause — its stand-alone cost is already 1000x" in message
    assert "recourse ~2000x" in message
    assert "forced worst" not in message and "decomp_B" not in message


# ---------------------------------------------------------------------------
# Env resolver — mirrors the workers knob
# ---------------------------------------------------------------------------
def test_max_stall_defaults_when_unset(monkeypatch):
    monkeypatch.delenv("FLEXTOOL_BENDERS_MAX_STALL", raising=False)
    assert _resolve_benders_max_stall() == _STALL_WINDOW_DEFAULT


def test_max_stall_env_override(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_BENDERS_MAX_STALL", "20")
    assert _resolve_benders_max_stall() == 20


def test_max_stall_non_positive_ignored(monkeypatch):
    monkeypatch.setenv("FLEXTOOL_BENDERS_MAX_STALL", "0")
    assert _resolve_benders_max_stall() == _STALL_WINDOW_DEFAULT
    monkeypatch.setenv("FLEXTOOL_BENDERS_MAX_STALL", "-5")
    assert _resolve_benders_max_stall() == _STALL_WINDOW_DEFAULT


def test_max_stall_non_integer_ignored_with_warning(monkeypatch, caplog):
    import logging

    monkeypatch.setenv("FLEXTOOL_BENDERS_MAX_STALL", "not-a-number")
    with caplog.at_level(logging.WARNING):
        assert _resolve_benders_max_stall() == _STALL_WINDOW_DEFAULT
    assert any("non-integer" in r.message for r in caplog.records)
