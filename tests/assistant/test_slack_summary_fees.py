"""The slack summary keeps compliance fees apart from slack penalties (priced limits, all fee families).

The run writes a user-constraint fee table (rps below its target: 4 000 CUR/a in the first period, 0 in the second),
a CO2-cap fee table (co2g's period cap: 87 600 CUR/a in the first period) and the annualized costs with a slack
penalty line (``upward slack penalty`` 1.5 M CUR) and two fee lines (``user constraint period fee`` 0.004 M CUR,
``CO2 fee`` 0.0876 M CUR).  Expected: the fee tables' cost entries and the fee lines under ``compliance_fees``; the
penalty line alone under ``penalty_costs``.
"""
from __future__ import annotations

import json
from pathlib import Path

from flextool.assistant.context import make_context
from flextool.assistant.registry import call_tool
from tests.assistant.conftest import make_project, record_run


def _tables(folder: Path) -> None:
    import pandas as pd

    from tests.assistant.results_tables import PERIODS, write_result

    periods = pd.Index(PERIODS, name="period")
    cols = pd.MultiIndex.from_tuples([("rps", "below", "1", "deviation"), ("rps", "below", "1", "cost")],
                                     names=["constraint", "side", "tier", "quantity"])
    write_result(folder, "constraint_fee_d_cstp", pd.DataFrame([[100.0, 4_000.0], [0.0, 0.0]], index=periods,
                                                               columns=cols), "coal")
    cols = pd.MultiIndex.from_tuples([("co2g", "period", "above", "1", "deviation"),
                                      ("co2g", "period", "above", "1", "cost")],
                                     names=["group", "limit", "side", "tier", "quantity"])
    write_result(folder, "group_fee_d_glstp", pd.DataFrame([[4_380.0, 87_600.0], [0.0, 0.0]], index=periods,
                                                           columns=cols), "coal")
    costs = pd.DataFrame({"upward slack penalty": [1.5, 0.0], "user constraint period fee": [0.004, 0.0],
                          "CO2 fee": [0.0876, 0.0]}, index=periods)
    costs.columns.name = "category"
    write_result(folder, "annualized_costs_d_p", costs, "coal")


def test_fees_are_listed_apart_from_the_penalties(tmp_path: Path, tests_db: Path) -> None:
    from tests.assistant.results_tables import PERIODS, succeed_writing

    project = make_project(tmp_path, tests_db)
    record_run(project, "coal_1", "coal", succeed_writing(_tables))
    out = call_tool(make_context(project), "get_slack_summary", {"run": "coal_1"})
    assert out.ok, out.message
    payload = json.loads(out.text)
    first = PERIODS[0]
    assert [e["category"] for e in payload["penalty_costs"]["entries"]] == ["upward slack penalty"]
    fees = payload["compliance_fees"]
    assert {t["table"]: t["entries"] for t in fees["tables"]} == {
        "constraint_fee_d_cstp": [{"entity": ["rps", "below", "1"], "period": first, "value": 4_000.0}],
        "group_fee_d_glstp": [{"entity": ["co2g", "period", "above", "1"], "period": first, "value": 87_600.0}],
    }
    assert sorted((e["category"], e["value"]) for e in fees["costs"]["entries"]) == [
        ("CO2 fee", 0.0876), ("user constraint period fee", 0.004)]


def test_a_run_without_fees_has_none(tmp_path: Path, tests_db: Path) -> None:
    import pandas as pd

    from tests.assistant.results_tables import PERIODS, succeed_writing, write_result

    def tables(folder: Path) -> None:
        costs = pd.DataFrame({"upward slack penalty": [1.5, 0.0]}, index=pd.Index(PERIODS, name="period"))
        costs.columns.name = "category"
        write_result(folder, "annualized_costs_d_p", costs, "coal")

    project = make_project(tmp_path, tests_db)
    record_run(project, "coal_1", "coal", succeed_writing(tables))
    out = call_tool(make_context(project), "get_slack_summary", {"run": "coal_1"})
    assert out.ok, out.message
    assert json.loads(out.text)["compliance_fees"] is None
