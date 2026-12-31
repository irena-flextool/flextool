"""The N-1 factors against hand values (``preprocess/flex_data/_n_1_factors.py``, ``preprocess/_line_graph.py``).

Nodes 1-4, lines 12, 23, 34, 41 and 13 of equal reactance.  1 MW from node 1 to node 2: directly over 12, or over 3, which is
reached by 13 (one line) beside 41 and 34 (two in a row): 2/3 of a line, and 23 after it, 5/3 in all.  So 12 carries
(5/3) / (1 + 5/3) = 5/8 and the way round 3/8, of which 13 takes 2/3 (1/4) and 41, 34 1/3 (1/8, against their direction).

Outage of 12: its flow goes the way round, 2/3 over 13, 1/3 over 41 and 34, all of it over 23 (against its direction).
Outage of 13: 1 MW from 1 to 3 went 1/2 over 13 and 1/4 each way round, so its flow divides in two halves.

A double line D (2 circuits, susceptance 1000) beside E (500): D carries 2/3.  One circuit out (share 1/2): the circuit left of D
has half of its rating and carries 3/4 of D's flow before, E gets 1/4 of D's flow: of 1 MW, D 2/3 · 3/4 = 1/2 and E
1/3 + 2/3 · 1/4 = 1/2, as two equal lines do.
"""
from __future__ import annotations

import numpy as np
import pytest

from flextool.engine.preprocess._line_graph import bridges
from flextool.engine.preprocess.flex_data._n_1_factors import outage_factors, transfer_factors

NODES = ("1", "2", "3", "4")
LINES = (("12", "1", "2", 7.0), ("23", "2", "3", 7.0), ("34", "3", "4", 7.0), ("41", "4", "1", 7.0), ("13", "1", "3", 7.0))


def _phi(nodes, lines) -> np.ndarray:
    big = transfer_factors(nodes, lines)
    at = {n: i for i, n in enumerate(nodes)}
    return np.column_stack([big[:, at[a]] - big[:, at[b]] for _n, a, b, _s in lines])


def test_transfer_and_outage_factors_of_a_mesh() -> None:
    phi = _phi(NODES, LINES)
    assert phi[:, 0] == pytest.approx([5 / 8, -3 / 8, -1 / 8, -1 / 8, 1 / 4])
    factor, left = outage_factors(phi, np.ones(5))
    assert factor[:, 0] == pytest.approx([0.0, -1.0, -1 / 3, -1 / 3, 2 / 3])
    assert factor[:, 4] == pytest.approx([1 / 2, 1 / 2, -1 / 2, -1 / 2, 0.0])
    assert left == pytest.approx([0.0] * 5)


def test_one_circuit_of_a_double_line() -> None:
    phi = _phi(("A", "B"), (("D", "A", "B", 1000.0), ("E", "A", "B", 500.0)))
    assert phi[0, 0] == pytest.approx(2 / 3)
    factor, left = outage_factors(phi, np.array([0.5, 1.0]))
    assert left[0] == pytest.approx(3 / 4) and factor[1, 0] == pytest.approx(1 / 4)
    assert factor[0, 1] == pytest.approx(1.0) and left[1] == 0.0


def test_one_circuit_of_a_double_line_without_another_path() -> None:
    """The circuit left carries everything: μ = 1, on half of the rating."""
    _factor, left = outage_factors(_phi(("A", "B"), (("D", "A", "B", 1000.0),)), np.array([0.5]))
    assert left[0] == pytest.approx(1.0)


def test_two_networks_do_not_meet() -> None:
    lines = LINES + (("ab", "a", "b", 3.0), ("bc", "b", "c", 3.0), ("ca", "c", "a", 3.0))
    factor, _left = outage_factors(_phi((*NODES, "a", "b", "c"), lines), np.ones(8))
    assert (factor[5:, :5] == 0.0).all() and (factor[:5, 5:] == 0.0).all()
    assert np.abs(factor[5:, 5]) == pytest.approx([0.0, 1.0, 1.0])


def test_bridges() -> None:
    """The mesh has none; a line to a node of its own is one; a second line beside it makes it none."""
    mesh = [(name, a, b) for name, a, b, _s in LINES]
    assert bridges(mesh) == set()
    radial = [*mesh, ("45", "4", "5"), ("56", "5", "6")]
    assert bridges(radial) == {"45", "56"}
    assert bridges([*radial, ("45b", "5", "4")]) == {"56"}
    assert bridges([("ab", "a", "b"), ("cd", "c", "d")]) == {"ab", "cd"}
