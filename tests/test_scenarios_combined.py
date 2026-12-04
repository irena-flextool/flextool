"""End-to-end scenario tests (``tests/_scenario_cases.py``) of group ``combined``: the Comprehensive section of
``tests/scenarios.yaml`` and those after it: the all-in-one models, promoted regressions, the stochastic and the how-
to scenarios."""
from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).parent))

from _scenario_cases import scenario_tests  # noqa: E402  # imports after sys.path manipulation above

_forget_solved, test_scenario, test_obj_decomposition = scenario_tests("combined")
