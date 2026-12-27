"""Price ladders: read by shape, not by column name (#169), with tier labels that are text, kept as written.

``commodity.price_ladder_annual`` admits a depth-2 Map (``tier -> {price, quantity}``, the same ladder
in every model period) or a depth-3 Map (``period -> tier -> {price, quantity}``); ``price_ladder_cumulative``
is depth-2 only.  The pre-c25 ``_ladder_split`` / ``commodity__tier_ann`` / ``commodity__tier_cum`` detected
the tier and period columns by LITERAL NAME (``"tier" in cols``, ``"period" in cols``).  Spine names a Map's
index column after its ``index_name``, defaulting to ``"x"`` (and ``"x_2"``, ``"x_3"`` for deeper, unset
levels) when the author leaves it unset -- so a depth-2 ladder (no ``period`` column at all) and any
``x``-labelled ladder (no ``tier`` column either) both failed the literal check, and a commodity authoring
depth 2 next to another authoring depth 3 had its rows scrambled (the reader discovers index columns from
the single deepest row and places every row's values there by position).

The fix reads each entity's raw label PATH (:func:`._param_shapes.resolve_facet_groups`, never the label
text) to group entities by depth, and takes the axes of each depth-pure group BY POSITION
(:func:`._param_shapes.facet_long_frame`).  Built through the full production load (``run_chain_from_db``):
a bare ``SpineDbReader`` without the axis contract Enums does not exercise the same
code paths (``_discover_index_cols`` names columns differently once the contract Enum-casts and scenario-trims
``period``-named columns).

A tier label names a tier: ``01``, ``1`` and ``a`` are three different tiers, and the LP buys the tiers by
price whatever their labels.  Before, the input derivation turned labels into integers (``01`` → ``1``) and
skipped labels that were not integers, while the price / quantity Params kept the label as written: with
tiers ``01/02/03`` the ``v_trade`` columns were on tiers ``1/2/3`` and the prices on ``01/02/03``, so the
commodity was bought at no cost; tiers ``a/b/c`` were dropped.  A tier with a quantity but no price was given
the price 0; it is now an error.

Each shape is alone in a model (:func:`_runs`) and is compared, with :func:`tests._support.fields.field_diff` (frame +
dtype equality, not just row content), against the LABELLED twin of ``tests.json`` that already resolves correctly --
never against a number this code itself produced.  Ladders that differ in their labels stand side by side, each with a
commodity, market, plant and demand of its own, and give the same part of the LP after mapping the labels back.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl
import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from flextool.update_flextool.db_handle import open_database_mapping
from tests._support.coded_warnings import capture_coded
from tests._support.fields import field_diff, field_frame
from tests.db_utils import b64, scenario_chain
from tests.engine._lp_rows import part_of_lp
from tests.engine._unit_db import BASE_FIXTURE_JSON, make_db, utf8

STOCH_JSON = Path(__file__).resolve().parents[1] / "fixtures" / "stochastics.json"
INF = float("inf")

#: (price, quantity) of the three tiers, cheapest first; the last tier is unlimited.  The ladders of tests.json.
ANN_TIERS = [(20.0, 100000.0), (25.0, 100000.0), (30.0, INF)]
CUM_TIERS = [(20.0, 1000000.0), (25.0, 1000000.0), (30.0, INF)]
PLAIN, PADDED, LETTERS, PAIR = ("1", "2", "3"), ("01", "02", "03"), ("a", "b", "c"), ("1", "01", "3")

_LADDER_FIELDS = {
    "annual": ("p_ladder_ann_price", "p_ladder_ann_quantity", "commodity__tier_ann", "cndi_ladder_ann"),
    "cumulative": ("p_ladder_cum_price", "p_ladder_cum_quantity", "ci_ladder_cumulative", "cndi_ladder_cum"),
}


def _tier(price: float | None, quantity: float | None) -> dict:
    return {"type": "map", "index_type": "str", "rank": 1, "index_name": "x",
            "data": [[facet, x] for facet, x in (("price", price), ("quantity", quantity)) if x is not None]}


def _ladder(labels, tiers) -> dict:
    """The depth-2 ladder, ``x`` on both levels."""
    return {"type": "map", "index_type": "str", "rank": 2, "index_name": "x",
            "data": [[label, _tier(*tier)] for label, tier in zip(labels, tiers, strict=True)]}


def _by_period(ladder: dict, periods, index_name: str = "x") -> dict:
    return {"type": "map", "index_type": "str", "rank": 3, "index_name": index_name, "data": [[p, ladder] for p in periods]}


def _coal(kind: str, ladder: dict) -> list:
    return [["commodity", "coal", f"price_ladder_{kind}", b64(ladder)]]


def _systems(kind: str, ladders: dict[str, dict]) -> dict:
    """Per suffix a commodity with the ladder, its market, a 500 MW plant (efficiency 0.4) and a town that needs 300 MW:
    750 MWh of fuel an hour."""
    ents, vals = [], []
    for s, ladder in ladders.items():
        coal, market, plant, town = (f"{name}_{s}" for name in ("fuel", "market", "plant", "town"))
        ents += [["commodity", coal, None], ["node", market, None], ["node", town, None], ["unit", plant, None],
                 ["commodity__node", [coal, market], None], ["unit__inputNode", [plant, market], None],
                 ["unit__outputNode", [plant, town], None]]
        vals += [["commodity", coal, "price_method", b64(f"price_ladder_{kind}")],
                 ["commodity", coal, f"price_ladder_{kind}", b64(ladder)],
                 ["node", market, "node_type", b64("commodity")], ["node", town, "node_type", b64("balance")],
                 ["node", town, "inflow", b64(-300.0)], ["node", town, "penalty_up", b64(900.0)],
                 ["node", town, "penalty_down", b64(800.0)], ["unit", plant, "efficiency", b64(0.4)],
                 ["unit", plant, "existing", b64(500.0)]]
    return dict(entities=ents, values=vals)


@dataclass
class Solved:
    steps: list             # in the order of the run
    marked: bool            # the upgrade marked the database
    notices: list[str]      # the notices on tier labels


def _runs() -> dict[str, dict]:
    """name: the chain of alternatives, the override values and entities; *marker*: the database is upgraded."""
    annual, cumulative = (["init", "west", "coal", f"ladder_{kind}_on"] for kind in ("ann", "cum"))
    periods = ("p2020", "p2025", "p2030", "p2035")
    two_tiers = _ladder(("1", "2"), ((20.0, 1.0), (30.0, INF)))
    unlabelled = _ladder(PLAIN, ANN_TIERS)
    unlabelled["data"][2][1] = _tier(30.0, None)
    unpriced = _ladder(PLAIN, ANN_TIERS)
    unpriced["data"][1][1] = _tier(None, 100000.0)
    mixed = _systems("annual", {"plain": _ladder(PLAIN, ANN_TIERS), "letters": _ladder(LETTERS, ANN_TIERS),
                                "pair": _ladder(PAIR, ANN_TIERS), "open": unlabelled})
    mixed["entities"].append(["commodity", "coal2", None])
    mixed["values"].append(["commodity", "coal2", "price_ladder_annual", b64(_ladder(("1", "2"), ((50.0, 2.0), (60.0, INF))))])
    rolls = [["solve", "y2020_2day_dispatch", param, b64(value)] for param, value in (
        ("solve_mode", "rolling_window"), ("rolling_solve_horizon", 24.0), ("rolling_solve_jump", 12.0))]
    binding = _systems("cumulative", {s: _ladder(labels, [(20.0, 2000.0), *CUM_TIERS[1:]])
                                      for s, labels in (("plain", PLAIN), ("padded", PADDED))})
    labels = _systems("cumulative", {"plain": _ladder(PLAIN, CUM_TIERS), "padded": _ladder(PADDED, CUM_TIERS),
                                     "letters": _ladder(LETTERS, CUM_TIERS)})
    stoch = dict(fixture_json=STOCH_JSON, chain=scenario_chain(STOCH_JSON, "2_day_stochastic_dispatch"))
    return {
        "annual_labelled": dict(chain=annual), "cumulative_labelled": dict(chain=cumulative),
        "annual_depth2": dict(chain=annual, values=_coal("annual", _ladder(PLAIN, ANN_TIERS)), marker=True),
        "annual_padded": dict(chain=annual, values=_coal("annual", _ladder(PADDED, ANN_TIERS)), marker=True),
        "annual_all_x": dict(chain=annual, values=_coal("annual", _by_period(_ladder(PLAIN, ANN_TIERS), periods))),
        "annual_mixed": dict(chain=annual, **mixed),
        "annual_unpriced": dict(chain=annual, values=_coal("annual", unpriced)),
        "cumulative_x": dict(chain=cumulative, entities=labels["entities"],
                             values=_coal("cumulative", _ladder(PLAIN, CUM_TIERS)) + labels["values"]),
        "cumulative_rolls": dict(chain=cumulative, entities=binding["entities"],
                                 values=_coal("cumulative", _ladder(PLAIN, CUM_TIERS)) + binding["values"] + rolls),
        # The first solve of the fixture's chain multi_year, which has two periods; no other ladder has letters here.
        "two_periods": dict(chain=scenario_chain(BASE_FIXTURE_JSON, "multi_year"), values=[
            *_coal("annual", _ladder(("a", "b"), ((20.0, 1.0), (30.0, INF)))),
            ["commodity", "coal", "price_method", b64("price_ladder_annual")], ["model", "flexTool", "solves", b64(["y2020_5week"])]]),
        "stochastic_depth2": dict(stoch, values=_coal("annual", two_tiers)),
        "stochastic_depth3": dict(stoch, values=_coal("annual", _by_period(two_tiers, ["period1"], "period")))}


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """The runs of :func:`_runs`, through the production loader, each solved when a test first asks for it."""
    from flextool.engine import run_chain_from_db
    from flextool.update_flextool import db_migration as m
    from flextool.update_flextool.db_migration import v77

    runs, got = _runs(), {}

    def get(name: str) -> Solved:
        if name in got:
            return got[name]
        run = runs[name]
        url, scenario = make_db(tmp_path_factory, alt=name, values=run.get("values", []), base_chain=run["chain"],
                                entities=run.get("entities"), fixture_json=run.get("fixture_json", BASE_FIXTURE_JSON))
        marked = False
        if run.get("marker"):
            with open_database_mapping(url) as db:
                v77._v77_ladder_tier_marker(db)
                marked = m.BEHAVIOUR_CHANGE_MARKER_PREFIX + "ladder_tier_labels_as_written" in {
                    md["name"] for md in db.get_items("metadata")}
                if marked:
                    db.commit_session("marker")
        with capture_coded() as log:
            steps = run_chain_from_db(url, scenario, work_folder=tmp_path_factory.mktemp(f"{name}_w"), warm=False,
                                      keep_solutions=True)
        assert steps and all(s.solution is not None and s.solution.optimal for s in steps.values())
        got[name] = Solved(list(steps.values()), marked, [
            text for call in log.calls for text in call.details.values() if "tier labels are now kept as written" in text])
        return got[name]

    return get


def _relabelled(value, mapping: dict[str, str]):
    """``value`` (a Param or frame) with its tier column (``i`` / ``tier``) mapped through ``mapping``."""
    frame = value.frame if hasattr(value, "frame") else value
    col = "i" if "i" in frame.columns else "tier"
    out = frame.with_columns(pl.col(col).cast(pl.Utf8).replace_strict(mapping))
    if hasattr(value, "frame"):
        from polar_high import Param
        return Param(value.dims, out)
    return out


def _of_commodity(value, commodity: str) -> pl.DataFrame:
    """The rows of *commodity* in ``value`` (a Param or frame), its suffix taken off every name."""
    frame = value.frame if hasattr(value, "frame") else value
    frame = frame.with_columns(pl.col(c).cast(pl.Utf8) for c, kind in frame.schema.items() if kind != pl.Float64)
    suffix = "_" + commodity.partition("_")[2]
    return frame.filter(pl.col("c") == commodity).with_columns(
        pl.col(c).str.strip_suffix(suffix) for c in ("c", "n") if c in frame.columns)


def _assert_same_ladder(step, suffix: str, labels, kind: str) -> None:
    """The system *suffix*, whose tiers are *labels*, has the ladder fields and the part of the LP of the system ``plain``,
    whose tiers are 1, 2, 3."""
    mapping = dict(zip(labels, PLAIN, strict=True))
    for field in _LADDER_FIELDS[kind]:
        got, want = (_of_commodity(getattr(step.flex_data, field), f"fuel_{s}") for s in (suffix, "plain"))
        assert want.height, field
        assert field_diff(_relabelled(got, mapping), want) is None, field

    def renamed(name: str) -> str:
        family, _, index = name.partition("[")
        return f"{family}[{','.join(mapping.get(part, part) for part in index.removesuffix(']').split(','))}]"

    columns, bounds, rows = part_of_lp(step, f"_{suffix}")
    want = part_of_lp(step, "_plain")
    assert all(want) and any(name.startswith("v_trade[") for name in want[1])
    assert {renamed(c): {renamed(r): v for r, v in terms.items()} for c, terms in columns.items()} == want[0]
    assert [{renamed(name): v for name, v in part.items()} for part in (bounds, rows)] == list(want[1:])


# ---------------------------------------------------------------------------
# shapes, each alone in its model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["annual_depth2", "annual_all_x"])
def test_annual_ladder_without_names_matches_labelled_depth3(solved, case):
    """The ladder of ``coal_ladder_annual`` (depth 3, labelled, the same three tiers in each of the four periods) as a
    depth-2 map, and as a depth-3 map with ``index_name="x"`` on every level (period, tier AND facet; before:
    ``[name, x, x_2, x_3, value]``, so the literal column-name check returned ``(None, None)``)."""
    a, b = solved(case).steps[-1], solved("annual_labelled").steps[-1]
    for field in _LADDER_FIELDS["annual"]:
        assert field_diff(getattr(a.flex_data, field), getattr(b.flex_data, field)) is None, field
    assert a.solution.obj == pytest.approx(b.solution.obj, rel=1e-9)


def test_cumulative_x_on_both_levels_matches_labelled(solved):
    """The ladder of ``coal_ladder_cumulative`` (labelled) with ``x`` on both levels, as has every ladder of its model."""
    case, twin = (solved(name).steps[-1].flex_data for name in ("cumulative_x", "cumulative_labelled"))
    for field in ("p_ladder_cum_price", "p_ladder_cum_quantity", "commodity__tier_cum"):
        got, want = getattr(case, field), getattr(twin, field)
        types = [{c: kind.base_type() for c, kind in field_frame(value).schema.items()} for value in (got, want)]
        assert types[0] == types[1], field
        assert field_diff(_of_commodity(got, "coal"), _of_commodity(want, "coal")) is None, field


def test_mixed_depths_each_commodity_keeps_its_own(solved):
    """``coal`` keeps its depth-3 annual ladder; ``coal2`` authors the depth-2 form with different tier values, in the same
    scenario.  Before the fix: the reader discovers index columns from coal's depth-3 row (the single deepest), and
    coal2's depth-2 values land in those columns by position -- its tier keys end up in the ``period`` slot."""
    fd = solved("annual_mixed").steps[0].flex_data

    # coal: depth-3, one row per authored tier (p2020 only -- the sole period realized by
    # ``coal_ladder_annual``'s non-rolling base solve, even though tests.json's ``ladder_ann_on``
    # authors the same three tiers for p2025/p2030/p2035 too for the rolling-chain debug cases).
    coal_rows = fd.p_ladder_ann_price.frame.filter(pl.col("c").cast(pl.Utf8) == "coal").sort("i")
    assert coal_rows["d"].to_list() == ["p2020", "p2020", "p2020"]
    assert coal_rows["value"].to_list() == [20.0, 25.0, 30.0]

    # coal2: depth-2, cross-joined with every one of the solve's own periods.
    coal2_rows = fd.p_ladder_ann_price.frame.filter(pl.col("c").cast(pl.Utf8) == "coal2").sort("i", "d")
    solve_periods = sorted(set(fd.dt["d"].cast(pl.Utf8).to_list()))
    assert sorted(set(coal2_rows["d"].cast(pl.Utf8).to_list())) == solve_periods
    assert coal2_rows.filter(pl.col("i") == "1")["value"].to_list() == [50.0] * len(solve_periods)
    assert coal2_rows.filter(pl.col("i") == "2")["value"].to_list() == [60.0] * len(solve_periods)

    tiers = fd.commodity__tier_ann.sort("c", "i")
    assert tiers.filter(pl.col("c").cast(pl.Utf8) == "coal")["i"].to_list() == ["1", "2", "3"]
    assert tiers.filter(pl.col("c").cast(pl.Utf8) == "coal2")["i"].to_list() == ["1", "2"]


def test_annual_depth2_one_row_per_tier_per_period(solved):
    """A solve of two periods (p2020, p2025) that share one timeset; the tiers are a and b, the only labels of the model."""
    fd = solved("two_periods").steps[0].flex_data
    periods = sorted(set(fd.dt["d"].cast(pl.Utf8).to_list()))
    assert periods == ["p2020", "p2025"]
    rows = fd.p_ladder_ann_price.frame.filter(pl.col("c").cast(pl.Utf8) == "coal").sort("i", "d")
    assert sorted(set(rows["d"].cast(pl.Utf8).to_list())) == periods
    assert rows.filter(pl.col("i") == "a")["value"].to_list() == [20.0, 20.0]
    assert rows.filter(pl.col("i") == "b")["value"].to_list() == [30.0, 30.0]
    assert utf8(fd.cndi_ladder_ann).select("c", "i", "d").unique().sort("i", "d").rows() == [
        ("coal", i, d) for i in ("a", "b") for d in periods]


def test_stochastic_depth2_excludes_branch_periods(solved):
    """A depth-2 annual ladder on a stochastic solve must equal its depth-3 equivalent (authored on the
    anchor period only): depth-3 has no branch-period rows today (design.md O-2), and the emit expands
    depth 2 over the model's own periods, not the branches either -- so depth 2 must exclude them too, or
    it would be a form-dependent LP no fixture covers."""
    case, twin = (solved(name).steps[0].flex_data for name in ("stochastic_depth2", "stochastic_depth3"))
    periods = sorted(set(case.dt["d"].cast(pl.Utf8).to_list()))
    assert len(periods) > 1, "expected branch periods in dt (the anchor plus at least one branch)"
    for field in ("p_ladder_ann_price", "p_ladder_ann_quantity", "commodity__tier_ann"):
        assert field_diff(getattr(case, field), getattr(twin, field)) is None, field
    # Explicitly confirm the branch periods carry no row of their own (O-2, not fixed here).
    rows = case.p_ladder_ann_price.frame
    assert sorted(set(rows["d"].cast(pl.Utf8).to_list())) == ["period1"]


# ---------------------------------------------------------------------------
# tier labels
# ---------------------------------------------------------------------------


def test_padded_tier_labels_alone_are_kept_as_written(solved) -> None:
    """Tiers ``01/02/03`` ≡ tiers ``1/2/3``, each the only ladder of its model.  Before: ``01`` labels made coal free
    (objective 9.30e8 instead of 1.249e9)."""
    case, twin = solved("annual_padded").steps[-1], solved("annual_depth2").steps[-1]
    assert case.solution.obj == pytest.approx(twin.solution.obj, rel=1e-9)
    for field in _LADDER_FIELDS["annual"]:
        got = getattr(case.flex_data, field)
        assert field_diff(_relabelled(got, dict(zip(PADDED, PLAIN))), getattr(twin.flex_data, field)) is None, field


@pytest.mark.parametrize(("run", "suffix"), [("annual_mixed", "letters"), ("annual_mixed", "pair"),
                                             ("cumulative_x", "padded"), ("cumulative_x", "letters")])
def test_tier_labels_are_kept_as_written(solved, run, suffix) -> None:
    """Tiers ``01/02/03``, ``a/b/c`` (skipped before) and ``1/01/3`` (two tiers; before, both became tier 1) ≡ tiers ``1/2/3``."""
    labels = {"padded": PADDED, "letters": LETTERS, "pair": PAIR}[suffix]
    _assert_same_ladder(solved(run).steps[-1], suffix, labels, run.partition("_")[0])


def test_rolling_cumulative_ladder_carries_text_labels(solved) -> None:
    """A rolling solve with a cumulative ladder whose first tier binds (quantity 2 000 MWh: 750 are burnt an hour) carries the
    bought MWh per tier label from roll to roll: tiers ``01/02/03`` ≡ ``1/2/3`` in every roll.  Before, the carry
    keys were integers and the labels did not match."""
    steps = solved("cumulative_rolls").steps
    assert len(steps) > 1
    for step in steps:
        _assert_same_ladder(step, "padded", PADDED, "cumulative")
    carried = [s.flex_data.p_ladder_cum_realized_mwh for s in steps]
    assert any(c is not None and _of_commodity(c, "fuel_padded")["value"].sum() > 0.0 for c in carried), (
        "the later rolls carry the earlier rolls' purchases")


def test_tier_with_quantity_but_no_price_is_an_error(solved) -> None:
    """A tier with a quantity and no price stops the run, naming the commodity, the period and the tier."""
    with pytest.raises(FlexToolConfigError, match=r"tier '2' of commodity 'coal' \(period p2020\) has a quantity "
                                                  r"but no price"):
        solved("annual_unpriced")


def test_tier_without_quantity_is_unlimited(solved) -> None:
    """A last tier with a price and no quantity ≡ the ``inf`` twin."""
    step = solved("annual_mixed").steps[-1]
    assert part_of_lp(step, "_open") == part_of_lp(step, "_plain")


@pytest.mark.parametrize("run,marked", [("annual_padded", True), ("annual_depth2", False)], ids=["relabelled", "plain"])
def test_upgrade_marks_relabelled_ladders_and_runs_name_them(solved, run, marked) -> None:
    """The database upgrade marks a database whose ladder has a tier label earlier releases read as another tier
    (``01``), not one with plain whole-number labels; with the marker, a run prints the notice naming coal."""
    got = solved(run)
    assert got.marked is marked
    assert len(got.notices) == (1 if marked else 0)
    if marked:
        assert "Affected commodities: coal." in got.notices[0]
