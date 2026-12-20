"""Output tables of supported inputs that the writers got wrong while the LP was right.

* A ``balance_within_period`` node has its node balance, slack and group dispatch lines (``tests.json`` ``coal``
  with ``west`` a ``balance_within_period`` node, ``coal_plant`` its only supply).  The period balance closes with the
  upward slack: slack = demand − coal_plant's output over the 48 one-hour steps (5103 MWh), annualized
  × 8760 / 48 (931 297.5 MWh).
* With a commodity price ladder the per-entity cost tables carry the commodity cost (``coal_ladder_annual``: tiers
  20 CUR/MWh up to 100 000 MWh, 25 up to 100 000 more, 30 above; ``coal_plant`` the only buyer of coal).  Hand
  value from the annualized coal draw D of ``coal_plant``: 100 000 · 20 + 100 000 · 25 + (D − 200 000) · 30 CUR,
  equal to the system ``commodity_cost`` line.

The output tables under labels that do not sort as text in time order: ``test_label_order_invariance``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from tests.engine._unit_db import b64, make_db
from tests.engine.test_write_spinedb_from_parquet import _scenario_chain

pytestmark = pytest.mark.solver


def _write_csv(tmp_path_factory, alt: str, scenario: str, values: list, *, mutate=None) -> Path:
    """Run ``scenario`` of tests.json + the override ``values`` and write its CSV results; return the CSV folder."""
    from flextool.engine import run_chain_from_db
    from flextool.process_outputs.write_outputs import write_outputs

    url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=_scenario_chain(scenario),
                        mutate=mutate)
    work = tmp_path_factory.mktemp(f"{alt}_w")
    steps = run_chain_from_db(url, scenario_name=scen, work_folder=work, keep_solutions=True)
    assert steps and all(s.optimal for s in steps.values())
    last = next(reversed(list(steps.values())))
    write_outputs(scenario_name=scen, output_location=str(work), subdir=scen, write_methods=["csv"],
                  solution=last.solution, solve_name=last.solve_name,
                  solve_steps=[(s.solve_name, s.flex_data, s.effective_solution) for s in steps.values()],
                  flex_data_provider=last.flex_data_provider, raw_output_dir=str(work / "output_raw"))
    return work / "output_csv" / scen


def _table(folder: Path, name: str, header_rows: int = 1) -> pd.DataFrame:
    return pd.read_csv(folder / f"{name}.csv", header=list(range(header_rows)))


def test_balance_within_period_node_has_its_balance_slack_and_group_lines(tmp_path_factory) -> None:
    out = _write_csv(tmp_path_factory, "bwp", "coal", [["node", "west", "node_type", b64("balance_within_period",
                                                                                           "str")]])
    # The period balance of west (48 one-hour steps): slack = demand − coal_plant's output over the period.
    demand = -_table(out, "node_inflow__dt")["west"].sum()
    made = _table(out, "unit__outputNode__dt", header_rows=2)[("coal_plant", "west")].sum()
    slack = demand - made
    assert slack > 1000.0   # the case needs the slack (the summary: "Created, west, p2020, 5103")
    slack_d = _table(out, "slack__upward__node_state__d")
    assert slack_d["west"].tolist() == [pytest.approx(slack * 8760.0 / 48.0, rel=1e-6)]
    slack_dt = _table(out, "slack__upward__node_state__dt")
    assert slack_dt["west"].notna().all()
    assert slack_dt["west"].sum() == pytest.approx(slack, rel=1e-6)

    node_d = _table(out, "node__d", header_rows=2)
    assert "west" in set(node_d.columns.get_level_values(0))

    flows = _table(out, "group_flows__dt", header_rows=3)
    lines = {(a, b) for g, a, b in flows.columns if g == "electricity"}
    assert ("slack", "upward") in lines
    assert ("inflow", "electricity") in lines
    assert flows[("electricity", "slack", "upward")].sum() == pytest.approx(slack, rel=1e-6)
    assert flows[("electricity", "inflow", "electricity")].sum() == pytest.approx(-demand, rel=1e-6)


def test_price_ladder_cost_is_on_the_consuming_unit(tmp_path_factory) -> None:
    out = _write_csv(tmp_path_factory, "ladder", "coal_ladder_annual", [])
    draw = _table(out, "unit__inputNode__d", header_rows=2)
    coal = -float(draw[("coal_plant", "coal_market")].iloc[0])   # annualized MWh (an input is written negative)
    expected = (100_000 * 20 + 100_000 * 25 + (coal - 200_000) * 30) / 1e6
    unit = _table(out, "cost_unit_annualized__d")
    assert unit.loc[unit["unit"] == "coal_plant", "commodity_cost"].tolist() == [pytest.approx(expected, rel=1e-6)]
    system = _table(out, "annualized_costs__d")
    assert system["commodity_cost"].tolist() == [pytest.approx(expected, rel=1e-6)]
