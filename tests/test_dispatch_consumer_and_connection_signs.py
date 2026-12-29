"""Regression tests for dispatch-plot sign / double-count bugs.

Three independent bugs in ``flextool/scenario_comparison/dispatch_data.py``
that surfaced on the H2_trade model (electrolysers + battery storage):

1. Group dispatch rendered consumers (electrolysers) as PRODUCERS — the
   not-in-aggregate node->unit path negated ``unit_inputNode_dt_ee``, which is
   already stored negated, flipping consumption to positive.
2. Group dispatch dropped ALL non-aggregated connections (batteries,
   transport links) when a model had no aggregated connections, because the
   connection frames were only loaded inside the ``processGroup_Connection``
   guard.
3. Once the connection frames load, the redundant ``not_in_aggregate_connection``
   "total" path double-counted every connection already drawn by the
   directional paths.

Plus the matching per-node bug: ``prepare_node_dispatch_data`` negated the
already-negated input and then clipped, silently dropping unit consumption.

The fixtures are built in-memory (no checked-in DB / no project output).
"""

import unittest

import pandas as pd
import polars as pl

from flextool.result_table import ResultTable
from flextool.scenario_comparison.data_models import (
    DispatchMappings,
    TimeSeriesResults,
)
from flextool.scenario_comparison import dispatch_data
from tests._support.result_frames import frame, members, table


def prepare_dispatch_data(*args, **kwargs) -> tuple:
    """The flows (a DataFrame) and the demand (a Series) of ``dispatch_data.prepare_dispatch_data``."""
    return tuple(None if made is None else frame(made) for made in dispatch_data.prepare_dispatch_data(*args, **kwargs))


def prepare_node_dispatch_data(*args, **kwargs) -> tuple:
    """The flows (a DataFrame) and the demand (a Series) of ``dispatch_data.prepare_node_dispatch_data``."""
    return tuple(None if made is None else frame(made) for made in dispatch_data.prepare_node_dispatch_data(*args, **kwargs))


SCEN = "s"
NODE = "elec_n"
GROUP = "eg"


def _dt_index() -> pd.MultiIndex:
    return pd.MultiIndex.from_tuples(
        [("p", "t0"), ("p", "t1")], names=["period", "time"]
    )


def _col(*entities: str) -> pd.MultiIndex:
    # (scenario, e0, e1) column with a 'scenario' level as in
    # the compared tables, matching the real combined-results layout.
    return pd.MultiIndex.from_tuples(
        [(SCEN, *entities)], names=["scenario", "e0", "e1"]
    )


def _frame(entities: tuple[str, str], values: list[float]) -> ResultTable:
    return table(pd.DataFrame(
        {(SCEN, *entities): values}, index=_dt_index()
    ).set_axis(_col(*entities), axis=1))


def _build_results() -> TimeSeriesResults:
    res = TimeSeriesResults()
    # Producer (PV) -> elec node: positive output, also gives the steps.
    res.unit_outputNode_dt_ee = _frame(("pv", NODE), [5.0, 5.0])
    # Consumer (electrolyser) <- elec node: stored ALREADY NEGATED.
    res.unit_inputNode_dt_ee = _frame(("elc", NODE), [-2.0, -3.0])
    # Battery connection at the elec end: mixed sign (discharge +, charge -).
    res.connection_leftward_dt_eee = _frame(("bc", NODE), [1.0, -2.0])
    # Rightward is keyed on the battery end (not the elec node).
    res.connection_rightward_dt_eee = _frame(("bc", "batt_n"), [-0.9, 1.8])
    return res


def _scen_indexed(rows: list[dict]) -> pl.DataFrame:
    df = pd.DataFrame(rows)
    df["scenario"] = SCEN
    return members(df)


def _build_mappings() -> DispatchMappings:
    m = DispatchMappings()
    m.dispatch_groups = _scen_indexed([{"group": GROUP}])
    m.group_node = _scen_indexed([{"group": GROUP, "node": NODE}])
    # processGroup_Connection intentionally EMPTY (the bug-2 trigger).
    m.processGroup_Connection = None
    m.not_in_aggregate_unit_to_node = _scen_indexed(
        [{"group": GROUP, "process": "pv", "unit": "pv", "node": NODE}]
    )
    m.not_in_aggregate_node_to_unit = _scen_indexed(
        [{"group": GROUP, "process": "elc", "node": NODE, "unit": "elc"}]
    )
    m.not_in_aggregate_connection_to_node = _scen_indexed(
        [{"group": GROUP, "process": "bc", "connection": "bc", "node": NODE}]
    )
    m.not_in_aggregate_node_to_connection = _scen_indexed(
        [{"group": GROUP, "process": "bc", "node": NODE, "connection": "bc"}]
    )
    m.not_in_aggregate_connection = _scen_indexed(
        [{"group": GROUP, "connection": "bc"}]
    )
    return m


class TestGroupDispatchSigns(unittest.TestCase):
    def setUp(self) -> None:
        self.df, _ = prepare_dispatch_data(
            _build_results(), _build_mappings(), SCEN, GROUP
        )
        self.cols = [str(c) for c in self.df.columns]

    def test_consumer_is_negative_not_positive(self) -> None:
        # Bug 1: electrolyser consumption must stack DOWN (negative), never
        # appear as production.
        elc = [c for c in self.df.columns if "elc" in str(c)]
        self.assertTrue(elc, f"electrolyser column missing: {self.cols}")
        self.assertTrue(
            (self.df[elc[0]] <= 0).all(),
            f"consumer rendered positive: {self.df[elc[0]].tolist()}",
        )

    def test_producer_stays_positive(self) -> None:
        pv = [c for c in self.df.columns if "pv" in str(c)]
        self.assertTrue(pv)
        self.assertTrue((self.df[pv[0]] >= 0).all())

    def test_battery_connection_present_and_split(self) -> None:
        # Bug 2: the battery connection must appear at all; both signs, so
        # it shows as its import (into the group) and its export.
        self.assertIn("bc import", self.cols)
        self.assertIn("bc export", self.cols)

    def test_no_connection_total_double_count(self) -> None:
        # Bug 3: the bare "(bc)" total column must NOT be emitted alongside the
        # directional "(bc, elec_n)" column.
        self.assertNotIn("(bc)", self.cols)
        self.assertFalse(
            any(c.startswith("(bc)") for c in self.cols),
            f"double-count total column present: {self.cols}",
        )

    def test_battery_energy_counted_once(self) -> None:
        # The connection's elec-side flow appears exactly once across the
        # split columns: pos sum + neg sum == raw leftward sum (1.0 + -2.0).
        batt = [c for c in self.df.columns if str(c).startswith("bc ")]
        total = sum(self.df[c].sum() for c in batt)
        self.assertAlmostEqual(total, -1.0, places=9)


class TestBidirectionalUnitNotDropped(unittest.TestCase):
    """A unit that both produces to and consumes from the same node must keep
    BOTH directions (production must not be overwritten by consumption)."""

    def _results(self) -> TimeSeriesResults:
        res = TimeSeriesResults()
        # 'bu' discharges (output) at t0 and charges (input) at t1, same node.
        res.unit_outputNode_dt_ee = _frame(("bu", NODE), [4.0, 0.0])
        res.unit_inputNode_dt_ee = _frame(("bu", NODE), [0.0, -3.0])
        return res

    def _mappings(self) -> DispatchMappings:
        m = DispatchMappings()
        m.dispatch_groups = _scen_indexed([{"group": GROUP}])
        m.group_node = _scen_indexed([{"group": GROUP, "node": NODE}])
        m.not_in_aggregate_unit_to_node = _scen_indexed(
            [{"group": GROUP, "process": "bu", "unit": "bu", "node": NODE}]
        )
        m.not_in_aggregate_node_to_unit = _scen_indexed(
            [{"group": GROUP, "process": "bu", "node": NODE, "unit": "bu"}]
        )
        return m

    def test_both_directions_survive(self) -> None:
        df, _ = prepare_dispatch_data(
            self._results(), self._mappings(), SCEN, GROUP
        )
        cols = [str(c) for c in df.columns]
        # Its output and its consumption are columns of their own.
        self.assertIn("bu", cols, f"output dropped: {cols}")
        self.assertIn("bu consumption", cols, f"consumption dropped: {cols}")
        self.assertAlmostEqual(df["bu"].sum(), 4.0, places=9)
        self.assertAlmostEqual(df["bu consumption"].sum(), -3.0, places=9)


class TestBandAndUnitOfTheSameName(unittest.TestCase):
    """A flow group band ``wind`` (member wind_1) and a unit ``wind`` outside it stay two columns."""

    def test_band_and_unit_stay_apart(self) -> None:
        res = TimeSeriesResults()
        cols = pd.MultiIndex.from_tuples([(SCEN, "wind_1", NODE), (SCEN, "wind", NODE)],
                                         names=["scenario", "e0", "e1"])
        res.unit_outputNode_dt_ee = table(pd.DataFrame([[3.0, 1.0], [2.0, 1.0]], index=_dt_index(), columns=cols))
        m = DispatchMappings()
        m.dispatch_groups = _scen_indexed([{"group": GROUP}])
        m.group_node = _scen_indexed([{"group": GROUP, "node": NODE}])
        m.processGroup_Unit_to_group = _scen_indexed([{"group": GROUP, "group_aggregate": "wind"}])
        m.processGroup_unit_to_node_members = _scen_indexed(
            [{"group": GROUP, "group_aggregate": "wind", "process": "wind_1", "unit": "wind_1", "node": NODE}])
        m.not_in_aggregate_unit_to_node = _scen_indexed(
            [{"group": GROUP, "process": "wind", "unit": "wind", "node": NODE}])
        df, _ = prepare_dispatch_data(res, m, SCEN, GROUP)
        self.assertEqual(df["wind"].tolist(), [3.0, 2.0])
        self.assertEqual(df["wind (unit)"].tolist(), [1.0, 1.0])


class TestConnectionEndKeying(unittest.TestCase):
    """A connection's flow must be read from the ward frame keyed by the
    in-group node's physical end, not by the mapping's flow direction. A
    unidirectional connection whose in-group node is the RIGHT end (flow lives
    in the rightward frame) must not be dropped."""

    def _results(self) -> TimeSeriesResults:
        res = TimeSeriesResults()
        # Producer at Y seeds the time index and gives the group a column.
        res.unit_outputNode_dt_ee = _frame(("genY", NODE), [1.0, 1.0])
        # Connection C: left end = X (out of group), right end = Y (== NODE,
        # in group). Unidirectional, delivering INTO Y -> flow is in the
        # RIGHTWARD frame keyed by the right node Y. Leftward is keyed by X.
        res.connection_leftward_dt_eee = _frame(("C", "X"), [-5.0, -5.0])
        res.connection_rightward_dt_eee = _frame(("C", NODE), [4.0, 4.0])
        return res

    def _mappings(self) -> DispatchMappings:
        m = DispatchMappings()
        m.dispatch_groups = _scen_indexed([{"group": GROUP}])
        m.group_node = _scen_indexed([{"group": GROUP, "node": NODE}])
        m.not_in_aggregate_unit_to_node = _scen_indexed(
            [{"group": GROUP, "process": "genY", "unit": "genY", "node": NODE}]
        )
        # Receive-only node -> only a connection_to_node row is emitted (node=Y,
        # the right end). The old code looked this up in LEFTWARD and missed.
        m.not_in_aggregate_connection_to_node = _scen_indexed(
            [{"group": GROUP, "process": "C", "connection": "C", "node": NODE}]
        )
        return m

    def test_right_end_connection_not_dropped(self) -> None:
        df, _ = prepare_dispatch_data(
            self._results(), self._mappings(), SCEN, GROUP
        )
        cols = [str(c) for c in df.columns]
        conn = [c for c in df.columns if str(c).startswith("C ")]
        self.assertTrue(conn, f"right-end connection dropped: {cols}")
        # Y imports 4.0 MW per step through C -> positive, counted once.
        self.assertAlmostEqual(df[conn[0]].sum(), 8.0, places=9)
        self.assertEqual(
            len(conn), 1, f"connection counted more than once: {cols}"
        )


class TestNodeDispatchConsumer(unittest.TestCase):
    def test_per_node_consumer_not_dropped(self) -> None:
        # Per-node bug: consumer must appear as a negative ``<unit> consumption`` column.
        df, _ = prepare_node_dispatch_data(_build_results(), SCEN, NODE)
        cols = [str(c) for c in df.columns]
        in_cols = [c for c in df.columns if str(c).endswith(" consumption")]
        self.assertTrue(in_cols, f"consumer dropped from per-node: {cols}")
        self.assertTrue((df[in_cols[0]] <= 0).all())


class TestNodeDispatchConfigOrder(unittest.TestCase):
    """Per-node dispatch honors the plot_settings.yaml entity order.

    ``_display_node_dispatch`` threads ``config_order`` into
    ``prepare_node_dispatch_data``; a unit's output column is the bare unit
    name, matched against the entities of the config.
    """

    def _two_unit_results(self) -> TimeSeriesResults:
        # Two producers into NODE: alpha varies (std > 0), beta is flat
        # (std 0) → std-dev fallback would stack beta (0) before alpha.
        res = TimeSeriesResults()
        cols = pd.MultiIndex.from_tuples(
            [(SCEN, "alpha", NODE), (SCEN, "beta", NODE)],
            names=["scenario", "e0", "e1"],
        )
        res.unit_outputNode_dt_ee = table(pd.DataFrame(
            [[3.0, 1.0], [1.0, 1.0]], index=_dt_index(), columns=cols,
        ))
        return res

    @staticmethod
    def _out_order(df: pd.DataFrame) -> list[str]:
        return [str(c) for c in df.columns if str(c) in ("alpha", "beta")]

    def test_no_config_uses_std_fallback(self) -> None:
        df, _ = prepare_node_dispatch_data(self._two_unit_results(), SCEN, NODE)
        # Ascending std-dev: flat beta (0) before varying alpha.
        self.assertEqual(self._out_order(df), ["beta", "alpha"])

    def test_config_order_reorders_node_stack(self) -> None:
        df, _ = prepare_node_dispatch_data(
            self._two_unit_results(), SCEN, NODE,
            config_order=["alpha", "beta"],
        )
        # File order wins: alpha before beta despite the std-dev fallback —
        # the unit columns matched the entities of config_order.
        self.assertEqual(self._out_order(df), ["alpha", "beta"])


if __name__ == "__main__":
    unittest.main()
