"""Putting back an empty method parameter default changes no result (what the upgrade to data version 90 says).

A run uses FlexTool's method defaults when none is stored.  Each case builds one fixture twice: the database as
shipped, and the same database with its method parameter defaults emptied (``NULL``, as an old Spine library or an
example of FlexTool 3.23 to 4.1.1 left them).  Both are solved and every
solve's objective, column names and column values must be equal (twin == case; one process, so exactly equal).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from flextool.update_flextool.db_handle import open_database_mapping
from flextool.update_flextool.shipped_defaults import default_differences, shipped_method_defaults
from tests.db_utils import new_db
from tests.update_flextool._value_list_cases import clear_defaults

#: The nightly tier.  On a pull request test_v90_shipped_defaults puts the empty defaults back; here a model is solved
#: with them.
pytestmark = pytest.mark.nightly_heavy

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
#: Every method default but one: a run takes an empty ``unit__node__profile`` ``profile_method`` as *none*, and the upgrade
#: to data version 90 writes that on the links (``test_v90_shipped_defaults``).
ALL = sorted(".".join(k) for k in shipped_method_defaults() if k != ("unit__node__profile", "profile_method"))


def _build(tmp_path: Path, fixture: str, stem: str, emptied) -> str:
    path = tmp_path / f"{stem}.sqlite"
    url = new_db(path, FIXTURES / fixture)
    if emptied:
        clear_defaults(path, emptied, None)
        with open_database_mapping(url) as db:
            assert [f"{d.entity_class}.{d.parameter}" for d in default_differences(db)] == sorted(emptied)
    return url


def _run(tmp_path_factory, url: str, scenario: str) -> dict:
    from flextool.engine import run_chain_from_db

    steps = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp("work"), keep_solutions=True)
    assert steps and all(s.solution is not None for s in steps.values())
    return steps


def _assert_same_results(shipped: dict, emptied: dict) -> None:
    assert list(shipped) == list(emptied)
    for name, a in shipped.items():
        b = emptied[name]
        assert a.solution.obj == b.solution.obj, name
        assert a.solution.col_names == b.solution.col_names, name
        assert np.array_equal(a.solution.col_value, b.solution.col_value), name


@pytest.mark.solver
@pytest.mark.parametrize(("fixture", "scenario", "emptied"), [
    # groups invest_stochastic (node town) and rolling_stochastic have no include_stochastics in this scenario;
    # the storage nodes rely on the storage method defaults; every method parameter default emptied
    ("stochastics.json", "2_day_stochastic_dispatch", ALL),
    # DC power flow: nodes commodity_gen1/2 have no node_type of their own, so with node.node_type emptied the
    # engine takes them as balance nodes (FlexTool's default), as the shipped default does
    ("case14_dc_power_flow.json", "dc_opf_test", ALL),
], ids=["stochastic", "dc_power_flow"])
def test_emptied_method_parameter_defaults_give_the_shipped_results(tmp_path, tmp_path_factory, fixture, scenario,
                                                                    emptied) -> None:
    shipped = _run(tmp_path_factory, _build(tmp_path, fixture, "shipped", ()), scenario)
    emptied_run = _run(tmp_path_factory, _build(tmp_path, fixture, "emptied", emptied), scenario)
    _assert_same_results(shipped, emptied_run)
    if fixture.startswith("case14"):
        last = next(reversed(list(emptied_run.values())))
        assert {"commodity_gen1", "commodity_gen2"} <= set(last.flex_data.nodeBalance["n"].cast(str).to_list())
