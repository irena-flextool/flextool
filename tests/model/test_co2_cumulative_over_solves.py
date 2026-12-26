"""``co2_max_cumulative`` in a run of several solves: each may emit what is left after what the solves before it really emitted,
and solves that hold only some of the periods share the cap by the years that the periods represent.

Model: that of ``test_ladder_cumulative_total`` with a CO2 cap in place of the ladder.  Node ``elec`` with demand 1 MW, 1 h
steps, no discounting.  ``coal_u`` burns coal at 10 CUR/MWh, 1 t/MWh; ``clean`` costs 40 CUR/MWh in p1, 30 in p2 and 25 in p3,
so a tonne of the cap saves 30, 20 and 15 CUR.  p1: 4 h, 2 years, one solved tonne stands for w = 2 · 8760/4 = 4 380 t;  p2 and
p3: 2 h, 3 years, w = 3 · 8760/2 = 13 140.  Cap 21 900 t unless a case says otherwise.  Expected values are the coal of a
period in MWh of its solved hours (= t).

A.  *A period that an earlier solve has realized.*
    ``s1`` and ``s2`` both hold p1 and p2; s1 realizes p1, s2 p2.  What s2 plans again in p1 is never emitted: it counts
    nothing, whatever it is, and what s1 emitted counts in full.
    1. ``clean`` 60 in p2 (a tonne saves 50 there): s1 emits nothing in p1; s2 has 21 900 / 13 140 = 5/3.  (4.8.1: 1, 13 140 t
       in all: s2 kept a part for its plan in p1.)
    2. s2's p1 is another sample, 2 h without demand: s1 4 (17 520), s2 (21 900 − 17 520) / 13 140 = 1/3.  (4.8.1: 0.778, in
       all 27 740 t: s1's 4 t were weighed anew over the hours of both samples.)
    3. s1 holds p1 only: 2 of 5 years, 8 760 → 2.  s2: 13 140 → 1, though its plan in p1, 4 t, is larger than what s1 emitted.
    4. An upper solve plans p1, p2, p3 in 2 h steps and hands its plan for p1 to a dispatch in 1 h steps, rolling 2 h.  Demand
       in p1 2, 0, 2, 0 MW, coal at most 1 MW: the upper solve sees 1 MW all the time and plans 4 (17 520) there; the
       dispatch burns 1 in each roll (8 760).  The next solve has 21 900 − 8 760 = 13 140 → 1 in p2, nothing in p3 (after
       the plan it would be 4 380 → 1/3), whether or not it holds p1 again.
    5. *cap_from_upper_level* twice: ``u1`` over ``d1`` {p1}, ``u2`` over ``d2`` {p2}; both upper solves hold p1 and p2, u2 hands
       its plan for both.  d1 emits 4 (17 520); u2 has 4 380 left and plans 1/3 in p2; its 4 t in p1 are no part of the
       plan that d2 gets: 1/3.  (4.8.1: 5/3, in all 39 420 t.)
B.  *Shares by years.*
    1. ``s1`` {p1}, ``s2`` {p2}: s1 2 of 5 years, 8 760 → 2; s2 the rest, 13 140 → 1.  ``clean`` 9 in p1: 0, and all 21 900 → 5/3.
       s2 first: 3 of 5 years, 13 140 → 1, then 8 760 → 2.  (4.8.1: the run stopped.)
    2. ``s1`` {p1, p2, p3} realizes p1, ``s2`` {p2}, ``s3`` {p3}: s1 reaches all, 4 (17 520) and 1/3 in p2; s2 5 of 8 years, 13 687.5
       − 17 520 < 0: nothing, not "no solution"; s3 4 380 → 1/3.
    3. p1 in two parts with p2 between, as for the ladder.  Halves: 1; then 2 in the second half (planned) and 2/3 in p2; 2.
       3 h and 1 h, s2 with another 2 h of p1: 1.5; 2 and 5/6; 1.  s2 with all 4 h of p1, p2 of 1 year, 17 520 t: 2; p2 4/3;
       2/3.
    4. The same upper solve over ``d1`` {p1} and ``d2`` {p2}, 2 h rolls, *evenly_over_time*: d1 1/5 and 2/5, 4 380 → 1 and 1; d2
       21 900 − 8 760 → 1.
    5. ``rolling_duration`` 5 h of 6: p2 is 1 h long and reached whole: 1/5, 2/5, all → 1, 1 and 13 140 / 13 140 = 1.  (4.8.1: 0.5,
       a part stayed with the hour that nobody solves.)  4 h, p1 only, with 8 760 t: 1/2 and all → 1, 1.
    6. p1 of 0 years: its 4 t count nothing; ``s2`` {p2} has all, 5/3.
    7. Coal must run 1 MW in p1 (17 520 < 21 900): one solve can, ``s1`` {p1} may emit 8 760: no solution, and the message
       names the cap.
    8. One solve of p1 and p2 that rolls 2 h, alone or below an upper solve: 1/5, 2/5, all → 1, 1, 1, as before.
    9. ``s1`` {p1, p2} realizes p1 in rolls of 1 h that look 6 h ahead, and goes on over p2.  Every roll of p1 reaches all: 1 each,
       17 520.  The roll of all p2 has 4 380 left, 1/3.  The last one holds half of p2, 3.5 of 5 years: its solve has looked at
       all before, so it has the same 4 380, 1/3, not "no solution" (as 4.8.1: 15 330 − 17 520 < 0).  ``s2`` realizes p2, 1/3.
       The same with a removal that costs 35 a tonne, more than the 30 that a tonne of the cap saves, in the first hour of p2.
    10. 50 GW in every hour, 5 years each, so a tonne of p1 stands for 10 950: a cap of 1.1 Gt is 100 456.6 MWh, which ``s1``
       {p1, p2, p3} burns in p1, where a tonne saves most.  Nothing is left for s2 {p2, p3} and s3 {p3}.  The solver keeps the
       row of s1 to its tolerance: a few kilograms of the 1.1 Gt more are no debt.  The same with a
       removal (35 CUR/t, in p1 only) and 1 Gt, where it is half a tonne, and for one solve in rolls of 4 h that look 8 h ahead.
    11. A cap of 0 is not divided: nothing is burned, and the log says nothing.
C.  *Solves that realize the plan of another one* reach as far as that plan.  A stochastic solve of p1 and p2 with forecasts
    from its first step (realized wind 0): the realization of p1 has all, 4; ``s2`` {p2} then 1/3.  A realization solve that rolls (2 h) with its
    stochastic solve (2 h / 6 h, realized wind 0): 2, 2, then 4 380 → 1/3.  The same for the real-time stage of a market design.
    ``s0`` {p2}, then ``st`` {p1, p2 with two forecasts that leave 1 and 1.6 MWh}: s0 3/5, 1; st 8 760 → 2, the forecasts of the
    finished p2 what they need.
D.  *Removal* (``dac``, a unit that delivers into the coal node; its cost is net of the coal price).  A solve does not count on
    removal that it does not realize itself: what it realizes, all its rolls together, stays within the cap that was left.
    1. Cap 8 760, ``clean`` 9 in p1, solves as A; removal at 5 CUR/t, 0.5 MW in s1's p1, 2 MW in s2's p1, another 2 h.  s1 removes
       2 t in p1 (−8 760), so 17 520 are left: 4/3 in p2.  What s2 plans to remove in p1 counts nothing.  (4.8.1: 2, in all
       17 520 t.)
    2. Cap 17 520, solves as B2, demand 2 MW in p1, removal 4 MW at 2 CUR/t in p3 only.  s1 plans it, but emits 17 520 → 4 in p1,
       not 8; in p2 and p3 its plan uses the removal: 2 and 2, 4 removed.  s2 cannot remove: 0.  s3 has nothing left: coal 2 and
       removal 2.  In all 17 520.  (One solve would emit 8 in p1 and pay it back in p3.)
    3. Cap 17 520, which s1 {p1, p2, p3} uses in p1; ``s2`` rolls 1 h / 2 h over p2, p3, removal 2 MW at 5 CUR/t in the second
       hour of each.  Roll 1 emits 1 and plans to remove it.  Roll 2 keeps to that: coal 1 − removal 2 = −1, so no coal in the
       first hour of p3.  Then +1 and −1: in all 17 520.
    4. Cap 0, p1 only: rolls 1 h / 2 h under an upper solve; demand in the first hour, removal in the second only.  +1, −1, 0, 0.
       (If a roll's own debt were forgiven, the last roll had no solution.)
    5. The removal in one period only, p2, and a later solve without it.  D2's cap and demand, solves as B2: s1 4; s2 coal 2 and
       removal 2; s3 nothing left, 0.  Nobody owes anything.
    6. *cap_from_upper_level*: cap 0, demand 1 MW, p1 to p3 of 2 h and 1 year each, removal 1.5 MW in p2 and p3.  ``u`` plans 2 t in p1
       and removes them in p2 and p3.  ``d1`` {p1} does not hold the removal: 0, though the plan has 2.  When coal must run in p1,
       d1 has no solution, and the message says that removal of another solve gives no room.  One solve ``d`` over all three
       periods removes itself what it emits: it follows the plan, 2 in each period, 3 removed in p2 and in p3.  ``d`` {p1, p2} and
       ``e`` {p3}: at the end of p2 the plan is still 2 − 1 = 1 t above the cap, so d gets 1 less: 1 in p1; 2 and 3 removed in p2; e
       has nothing left, 2 and 2 removed.
    7. s1 realizes the first 2 of the 4 h of p1 and p2, but holds p1 whole; ``sz`` realizes the rest of p1.  Cap 8 760, demand 1 MW,
       removal 4 MW at 2 CUR/t in the third and fourth hour of p1.  p1 is one period of 4 h.  s1: its two hours of p1 and p2 may
       emit 8 760 net, not more: a tonne saves 30 in p1, so 2 there, and 0 in p2.  sz: nothing left: coal 2, removal 2.
       The same for a solve that follows a plan (*cap_from_upper_level*), p1 only, demand 2 MW in the first two hours: ``u`` plans
       to burn 6 and to remove 4; ``s1`` burns 2 in its hours, not 4.
       A stochastic solve of p1 and p2 that realizes p1, cap 8 760, removal in p2 only, two forecasts: on each path p1 has 2, and the
       forecasts of p2 remove what they burn, 1 and 1.6.  Forecasts from the first step: the same, though p1 needs 2 and 3.2
       there, and the realization, which has no wind and needs 4, has 2 too.
    8. D2 with a fee.  35: more than the 30 that a tonne saves in p1: 4 there, as without a fee.  25: all 8 are burned and s1 counts
       the fee for 17 520 t; in p2 a tonne saves 20 < 25: 0; in p3 removal at 2 costs less than the fee: coal 2, removal 2 + 17 520 /
       13 140 = 10/3.  The run ends at the cap, so nothing is paid.
    9. A cap for net removal, −8 760.  p1 only, no demand, rolls of 1 h under an upper solve: a quarter in each, 0.5 t.  p1 and p2,
       no demand, removal 0.2 MW in p1 and 1 MW in p2: ``s1`` {p1, p2} realizes p1, 2 of 5 years, 3 504 t → 0.8; ``s2`` {p2} the rest,
       5 256 / 13 140 = 0.4.  Without s2 the run ends at −3 504 t, above the cap, and the log says so.  With all of it a
       thousandth, −8.76 t and p1 and p2 of 0.002 and 0.003 years: −3.504 t, and the log says so too.
    10. *What the solver rounds is no debt, and a small debt is one.*  One solve in rolls of 1 h / 2 h, cap 0, p1 of 12 h where one
       solved tonne stands for 1 t, removal cheaper from hour to hour (15 to 9 CUR/t, burning coal saves 30): each roll burns
       all it needs, 0.6, and removes as much as it owes in all, most in its last hour.  Demand 0.3 MW, removal 0.45 MW: the
       first roll removes 0.45 in its second hour and 0.15 in its first: +0.15.  The next ones owe 0.15 and remove 0.75, 0.3 in
       their first hour: 0.  The last holds one hour: −0.15.  Demand 0.05, removal 0.15: +0.05 (0.1 in the second hour), +0.05
       (0.15 there), then 0.05 of 0.2 in the first hour: 0; at last −0.1.  In both the run ends at 0.  (With 1 t forgiven
       per run: +0.15 each time until 1.05 were owed, no solution; 0.55 t above the cap.)
       p1 of 6 h and p2 of 4 h, 10 years each, 160 to 350 GW, removal in the first two hours only: rolls of 5 h, all coal in the
       first, 1 258 210.1 MWh, all of it removed, and none in the second.  The solver leaves the first a few tonnes above 0, of
       18 Gt burned and as much removed.
       A plan below which a roll removes at full power: ``u`` {p1, p2} over ``d1`` {p1} and ``d2`` {p2}, rolls of 2 h, cap 0, 50 to
       120 GW, removal in p1 only, less than p2 burns.  Coal saves 8 CUR in p1, 78 in p2, so all 398 260.6 t removed in
       p1 are kept for p2: d1 burns nothing and removes all it can in each roll, d2 burns the 398 260.6.
       The same for a cap per period: the 5 h rolls as above (p2 cannot remove: 0).  Below a plan, rolls of 1 h, removal in the first
       three hours of p1 and of p2, demand 0.6 to 2.7 GW: u burns in each period what it can remove or what it needs, whichever
       is less, and the rolls follow.
       The slack: tolerance 1e-7 times the tonnes burned and removed.  A roll that owes 1 000 t of 5 Mt has a right side of −999.5; one that
       owes 0.2 t has 0, and so has a group that cannot remove CO2.  The same for the first roll below a plan that burns and
       removes 5 Mt and is −1 000 t by the end of the roll: −999.5.
    11. A cap for net removal in a group where nothing can emit: coal comes from another node.  −8 760 t (or −8 760 t a year), p1
       only, 1 year, so 4 of the solved hours' tonnes; removal up to 2 MW at 5 CUR/t: 4 t, (4 · 5 + 4 · 10 of coal) · 2 190 =
       131 400 CUR; rolls of 2 h: 2 and 2.  With a cap of 8 760 nothing is removed: 87 600 CUR.
E.  *Fee* above the cap, settled once from what was emitted.
    1. A2's solves with s2's own p1, fee 5: coal throughout, 17 520 + 26 280 = 43 800: 21 900 t above the cap, 109 500 CUR, by
       years 8 760 t on p1 and 13 140 t on p2.  (4.8.1: 13 140 t, 65 700 CUR.)
    2. A2, fee 25 (a tonne saves 20 in p2): 1/3 as without the fee, nothing to settle.
    3. B1 with a ladder, 5 up to 4 380 t, then 50: s1 (8 760 + 2/5 · 4 380) / 4 380 = 2.4, s2 1.2; 4 380 t, 21 900 CUR.
    4. B2 with a ladder that ends, 5 up to 100 t: s1 plans 22 000 t, 4 and 4 480 / 13 140; s2 what is used is beyond its part and
       the ladder: 0, not "no solution"; s3 4 480 / 13 140; 100 t, 500 CUR.
    5. Rolls below an upper solve whose plan they follow (*cap_from_upper_level*), p1 only, demand 2 MW in the first two hours.
       Cap 4 380, a ladder 5 up to 4 380 t that ends there or goes on at 50: the upper solve burns what the cap and the first
       tier allow, 8 760 t → 2.  The first roll (2 h) burns the same: that plan has used the first tier.  (With the roll's half
       of the ladder on top of the plan: 2.5.)  4 380 t, 21 900 CUR.  The same with ``co2_max_annual``, 2 190 t a year (1 t of the
       solved hours) and the first tier as large: 2, not 2.5; 1 t, 5 CUR.  With a first tier at 35, more than a tonne saves,
       the plan stays within the cap and has used no tier: 1, and nothing to settle.
    6. The solves of A5, a ladder 25 up to 13 140 t, demand in p2 in the first hour only, rolls of 1 h there: u2 plans 1/3 in p2
       and nothing above the cap.  The first roll burns 1/3 and pays nothing: it goes on in the ladder where the plan ended, at its start.
    7. B2's solves, ``clean`` 60 / 30 / 25, totals 8 760 / 21 900 / 43 800, a ladder 5 up to 4 380 t that ends.  s1 has the whole
       ladder: 13 140 t, 3 in p1.  At s2 the ladder of the time reached is 5/8 · 4 380 = 2 737.5 t, less than what s1 used of it
       above the total of p1; that total is over and stops nobody.  s2: 21 900 + 2 737.5 − 13 140 → 0.875; s3: 43 800 + 4 380 −
       24 637.5 = 23 542.5 → 1.791667.  4 380 t, 21 900 CUR.  The same where the group could remove CO2 at 100 CUR/t, which
       nobody does.  With 8 760 for p2 too, s2 has nothing left, 0, and s3 more than its 2 MWh.
    8. p1 of 0 years, cap 13 140, fee 17: a tonne in p2 saves 20, so 2 are burned there and 13 140 t pay 17 each.  (4.8.1: the
       objective had 4/3 of the fee, 22.7, as if p1 had a year: 1 in p2.)
    9. Only ``s1`` {p1, p2}, which realizes p1, fee 5: the run ends after 2 of its 5 years.  17 520 − 8 760 = 8 760 t.
F.  *Price* ``co2_price_cumulative_d_g``: per period of the solve that realized it.  B1 with ``clean`` 9 in p1: 0 in p1, 20 in p2.  D2: a
    tonne more for what s1 realizes saves 30 in p1; in p2 20; in p3 it saves a removal, 2.
G.  *A total per period*, from the start of the model to the end of the period.
    1. p1 8 760, p2 21 900: 2 in p1, (21 900 − 8 760) / 13 140 = 1 in p2; (20 + 80) · 4 380 + (10 + 30) · 13 140 = 963 600 CUR, in one
       solve or in two (438 000 and 525 600).  A tonne in p2 is worth 20, one in p1, which counts in both totals, 30.
       ``clean`` 9 in p1: 0, then 21 900 / 13 140 = 5/3.  No total in p1 (``inf``): 4 and 1/3; as two solves, the total of p2
       is divided between p1 and p2: 2 and 1.  p1 4 380, p2 17 520, rolls of 2 h: half of 4 380 → 0.5, 0.5, then 13 140 → 1.
    2. Three periods, one solve each, totals 8 760 in p1, none in p2, 21 900 in p3, ``clean`` 9 in p1: 0; p2 8 760 + 3/6 ·
       13 140 = 15 330 → 7/6; p3 6 570 → 1/2.
    3. G1's totals with a fee of 25, ``clean`` 60 in p1: burning coal in p1 saves 50, so all 4 t there, 17 520, 8 760 above the
       first total.  That excess is paid; it raises the second total too: 21 900 + 8 760 − 17 520 = 13 140 → 1 in p2, where a
       tonne more saves 20 < 25.  Settled once: 8 760 t, 219 000 CUR, 2/5 on p1; the same in two solves.  (A fee at each total
       would be paid twice.)
    4. *cap_from_upper_level*: ``u`` {p1, p2} over ``d1`` {p1} and ``d2`` {p2}, totals 21 900 at the end of both, ``clean`` 40 and 60.
       u keeps all for p2, 5/3.  d1 stays within p1's own total with 4 t (17 520), but the total of p2 has nothing unused in
       the plan: 0, and d2 has the 5/3.
       The table of the plan (``group__co2_plan__period__t``) shows the smallest limit at the end of a solve.  G1's totals,
       ``clean`` 9 in p2: u burns 2 in p1, all of the first total, and nothing in p2.  At the end of d1 the total of p2 would
       allow 8 760 + 2/5 · 13 140 = 14 016, that of p1 8 760.
    5. p2 with two forecasts that leave 1 and 1.6 MWh, a total of its own for ``p2_high``: p1 8 760, p2 21 900, p2_high 8 760.  p1
       2; ``low`` 1; ``high`` 0.
    6. ``s2`` {p2} before ``s1`` {p1}.  G1's totals: p2 adds 13 140 → 1, p1 has its own 8 760 → 2.  The same with totals listed
       the other way round, p2 13 140 and then p1 21 900.
    7. Input errors: a total that falls; a solved period without one.  Without the errors: only p2 is solved, 5/3.
"""
from __future__ import annotations

import polars as pl
import pytest

from flextool.engine.preprocess import _provider_keys as K
from tests._support.provider import record_totals
from tests.db_utils import b64, b64_map
from tests.model import test_ladder_cumulative_total as lad
from tests.model.test_co2_cap_fees import _report, ladder

pytestmark = pytest.mark.solver

CAP = 21900.0
#: Of the tonnes burned and removed so far, and in the plan above: how much looser a right side is that asks for removal (D10).
OFF = 1e-7
THIRD = 1.0 / 3.0
P3 = {"periods": {**lad.PERIODS, "p3": (7, 2)}, "years": {**lad.YEARS, "p3": 3.0}, "clean": {**lad.CLEAN, "p3": 25.0}}
#: s1 looks ahead over all three periods and realizes the first; s2 and s3 hold one each.
AHEAD_THEN_ONE_EACH = [("s1", ["p1", "p2", "p3"], {"realized_periods": b64(["p1"])}), ("s2", ["p2"], {}), ("s3", ["p3"], {})]
ROLL_1_2 = {"solve_mode": b64("rolling_window"), "rolling_solve_jump": b64(1.0), "rolling_solve_horizon": b64(2.0)}


def _model(cap, *, fee=None, removal: "tuple[float | dict, dict] | None" = None, demand: "dict[int, float] | None" = None,
           sample: "tuple[int, int] | None" = None, steps: int = 10, nested: bool = False, extra=((), ()), size: float = 10.0,
           per: str = "cumulative", **model) -> dict:
    """The model above.  *cap*: a number, or ``{period: total}``; *removal* ``(net CUR/t, or {step: net CUR/t}, {step: MW})``;
    *demand* ``{step: MW}`` where it is not 1; *sample* ``(first step, hours)`` of one more timeset ``ts_q``; *nested*: the
    group follows upper plans (*cap_from_upper_level*); *size*: MW of each unit; *per* ``"annual"``: the cap (and the fee) is a
    ``co2_max_annual``; the rest as ``test_ladder_cumulative_total._model``."""
    names = [f"t{i:03d}" for i in range(1, steps + 1)]
    entities, values = [["group", "co2g", None], ["group__node", ["co2g", "coal_n"], None], *extra[0]], list(extra[1])
    values += [["commodity", "coal", "price", b64(10.0), "init"], ["commodity", "coal", "co2_content", b64(1.0), "init"],
               ["group", "co2g", "co2_method", b64(per), "init"],
               ["group", "co2g", f"co2_max_{per}", b64_map(cap) if isinstance(cap, dict) else b64(cap), "init"]]
    if fee is not None:
        values.append(["group", "co2g", f"fee_above_co2_max_{per}", ladder(fee) if isinstance(fee, list) else b64(fee), "init"])
    if nested:
        values.append(["group", "co2g", "co2_max_nested_method", b64("cap_from_upper_level"), "init"])
    if removal is not None:
        cost, limit = removal
        arc = ["dac", "coal_n"]
        entities += [["unit", "dac", None], ["unit__outputNode", arc, None], ["profile", "dac_up", None],
                     ["unit__node__profile", [*arc, "dac_up"], None]]
        values += [["unit", "dac", "existing", b64(size), "init"], ["unit", "dac", "efficiency", b64(1.0), "init"],
                   ["unit__outputNode", arc, "other_operational_cost",
                    b64_map({names[k - 1]: c + 10.0 for k, c in cost.items()}, "time") if isinstance(cost, dict) else b64(cost + 10.0),
                    "init"],
                   ["unit__node__profile", [*arc, "dac_up"], "profile_method", b64("upper_limit"), "init"],
                   ["profile", "dac_up", "profile",
                    b64_map({t: limit.get(k, 0.0) / size for k, t in enumerate(names, 1)}, "time"), "init"]]
    if sample is not None:
        entities.append(["timeset", "ts_q", None])
        values += [["timeset", "ts_q", "timeline", b64("tl"), "init"],
                   ["timeset", "ts_q", "timeset_duration", b64_map({names[sample[0] - 1]: float(sample[1])}, "time"), "init"]]
    spec = lad._model(lad.tier_a(1.0), extra=(entities, []), **model)
    replaced = {("commodity", "price_method"), ("commodity", "price_ladder_cumulative"), ("timeline", "timestep_duration"),
                ("node", "inflow")}
    spec["parameter_values"] = [[*v[:3], b64(size), v[4]] if (v[0], v[2]) == ("unit", "existing") else v
                                for v in spec["parameter_values"] if (v[0], v[2]) not in replaced] + values + [
        ["timeline", "tl", "timestep_duration", b64_map(dict.fromkeys(names, 1.0), "time"), "init"],
        ["node", "elec", "inflow", b64_map({t: -(demand or {}).get(k, 1.0) for k, t in enumerate(names, 1)}, "time"), "init"]]
    if removal is not None:
        spec["entity_alternatives"].append(["unit", ["dac"], "init", True])
    return spec


def _mwh(step, unit: str = "coal_u") -> dict[str, float]:
    """``{period: MWh}`` of *unit* in *step*."""
    flow = step.solution.value("v_flow").with_columns(pl.col("p", "d").cast(pl.Utf8)).filter(pl.col("p") == unit)
    assert flow["sink"].n_unique() == 1 or unit == "coal_u"
    flow = flow.filter(pl.col("sink").cast(pl.Utf8) == ("coal_n" if unit == "dac" else "elec"))
    size = dict(step.flex_data.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8), "value").iter_rows())[unit]
    return dict(flow.group_by("d").agg(pl.col("value").sum() * size).iter_rows())


def _coal(spec: dict, folder) -> list[dict[str, float]]:
    return [_mwh(step) for step in lad._run(spec, folder).values()]


def _settled(folder, per: str = "cumulative") -> dict[tuple[str, str], tuple[float, float]]:
    """``{(tier, period): (tonnes, CUR)}`` of the settled fee; those of an annual cap are of the solved hours."""
    rows = _report(folder).filter(pl.col("family") == f"CO2 {per} cap")
    return {(t, p): (x, c) for t, p, x, c in rows.select("tier", "period", "deviation", "cost").iter_rows()}


_approx = lad._approx


# ---------------------------------------------------------------------------
# A. A period that an earlier solve has realized


@pytest.mark.parametrize("first, clean_p2, again, expected", [
    (lad.BOTH[0], 60.0, None, [{"p1": 0.0, "p2": 5.0 / 3.0}, 5.0 / 3.0]),
    (lad.BOTH[0], 30.0, (7, 2), [{"p1": 4.0, "p2": THIRD}, THIRD]),
    (lad.CHAIN[0], 30.0, None, [{"p1": 2.0}, 1.0])])
def test_what_is_planned_again_in_a_finished_period_counts_nothing(tmp_path, first, clean_p2, again, expected):
    second = lad.BOTH[1]
    if again:
        second = ("s2", ["p1", "p2"], {**second[2], "period_timeset": lad._period_timesets(p1="ts_q", p2="ts_p2")})
    s1, s2 = _coal(_model(CAP, solves=[first, second], clean={"p1": 40.0, "p2": clean_p2}, sample=again,
                          demand={7: 0.0, 8: 0.0}), tmp_path)
    assert s1 == _approx(expected[0])
    assert s2["p2"] == pytest.approx(expected[1], abs=1e-7)


@pytest.mark.parametrize("held", [["p2", "p3"], ["p1", "p2", "p3"]])
def test_the_next_solve_gets_what_the_dispatch_left_not_the_plan(tmp_path, held):
    coarse = {f"ts_u{p[1]}": of for p, of in P3["periods"].items()}
    upper = {"_contains": ["d1"], "plans_to_lower_solve_periods": b64(["p1"]), "realized_periods": None,
             "new_stepduration": b64(2.0), "period_timeset": lad._period_timesets(p1="ts_u1", p2="ts_u2", p3="ts_u3")}
    limit = lad._must_run(dict.fromkeys(range(1, 9), 1.0))
    limit[1][0][3] = b64("upper_limit")
    more = [row for name, (first, hours) in coarse.items() for row in (
        ["timeset", name, "timeline", b64("tl"), "init"],
        ["timeset", name, "timeset_duration", b64_map({f"t{first:03d}": float(hours)}, "time"), "init"])]
    spec = _model(CAP, nested=True, demand={1: 2.0, 2: 0.0, 3: 2.0, 4: 0.0}, **P3,
                  extra=(limit[0] + [["timeset", name, None] for name in coarse], limit[1] + more),
                  solves=[("u1", ["p1", "p2", "p3"], upper), ("d1", ["p1"], lad.ROLLING),
                          ("s2", held, {"realized_periods": b64(["p2", "p3"])})])
    steps = list(lad._run(spec, tmp_path).values())
    assert steps[0].handoff.co2_plan["value"].to_list() == pytest.approx([2.0, 4.0], abs=1e-7)   # t, at the end of each step
    d1_first, d1_second, s2 = (_mwh(step) for step in steps[1:])
    assert (d1_first, d1_second) == (_approx({"p1": 1.0}), _approx({"p1": 1.0}))
    assert (s2["p2"], s2["p3"]) == pytest.approx((1.0, 0.0), abs=1e-7)


def test_the_plan_of_an_upper_solve_leaves_out_a_finished_period(tmp_path, caplog):
    def upper(lower: str, hands: list[str]) -> dict:
        return {"realized_periods": None, "_contains": [lower], "plans_to_lower_solve_periods": b64(hands)}

    solves = [("u1", ["p1", "p2"], upper("d1", ["p1"])), ("d1", ["p1"], lad.ROLLING),
              ("u2", ["p1", "p2"], upper("d2", ["p1", "p2"])), ("d2", ["p2"], lad.ROLLING)]
    steps = lad._run(_model(CAP, nested=True, solves=solves), tmp_path)
    u1, *d1, u2, d2 = map(_mwh, steps.values())
    assert (u1, d1) == (_approx({"p1": 4.0, "p2": THIRD}), [_approx({"p1": 2.0})] * 2)
    assert (u2["p2"], d2) == (pytest.approx(THIRD, abs=1e-7), _approx({"p2": THIRD}))
    allowance = steps["u2"].handoff.co2_plan_allowance.filter(~pl.col("total"))
    assert dict(allowance.select("period", "weight").iter_rows()) == {"p1": None, "p2": pytest.approx(13140.0)}   # per planned tonne
    assert lad._shared_lines(caplog) == []   # d1 and d2 take their limits from the plans, not by years


# ---------------------------------------------------------------------------
# B. Shares by years


@pytest.mark.parametrize("solves, clean_p1, expected, shares, carried", [
    (lad.CHAIN, 40.0, [{"p1": 2.0}, {"p2": 1.0}], "s1 40 %, s2 100 %", [("co2g", "p1", 2.0, 8760.0)]),
    (lad.CHAIN, 9.0, [{"p1": 0.0}, {"p2": 5.0 / 3.0}], "s1 40 %, s2 100 %", []),
    (lad.CHAIN[::-1], 40.0, [{"p2": 1.0}, {"p1": 2.0}], "s2 60 %, s1 100 %", [("co2g", "p2", 1.0, 13140.0)])])
def test_solves_of_their_own_periods_share_the_cap_by_years(tmp_path, caplog, monkeypatch, solves, clean_p1, expected, shares,
                                                            carried):
    totals = record_totals(monkeypatch)
    assert _coal(_model(CAP, solves=solves, clean={"p1": clean_p1, "p2": 30.0}), tmp_path) == [_approx(e) for e in expected]
    (line,) = lad._shared_lines(caplog)
    assert f"co2_max_cumulative shared by solves, each at most: {shares} ('co2g')" in line
    after_first = totals[solves[0][0]][K.HANDOFF_CUMULATIVE_CO2]
    rows = [] if after_first is None else after_first.select("group", "period", "value", "represented").rows()
    assert rows == [(g, p, pytest.approx(tonnes, abs=1e-9), pytest.approx(real, abs=1e-5)) for g, p, tonnes, real in carried]


@pytest.mark.parametrize("fee, planned_p2, last, settled", [
    (None, THIRD, THIRD, {}),
    ([("t1", 5.0, 100.0)], 4480.0 / 13140.0, 4480.0 / 13140.0,
     {("t1", "p1"): (25.0, 125.0), ("t1", "p2"): (37.5, 187.5), ("t1", "p3"): (37.5, 187.5)})])
def test_nothing_is_left_after_a_solve_that_looked_further_ahead(tmp_path, fee, planned_p2, last, settled):
    assert _coal(_model(CAP, fee=fee, solves=AHEAD_THEN_ONE_EACH, **P3), tmp_path) == [
        _approx({"p1": 4.0, "p2": planned_p2, "p3": 0.0}), _approx({"p2": 0.0}), _approx({"p3": last})]
    if fee:
        assert _settled(tmp_path) == {key: pytest.approx(value, abs=1e-3) for key, value in settled.items()}


@pytest.mark.parametrize("cap, years_p2, hours, again, expected", [
    (CAP, 3.0, 2, (3, 2), [{"p1": 1.0}, {"p1": 2.0, "p2": 2.0 * THIRD}, {"p1": 2.0}]),
    (CAP, 3.0, 3, (7, 2), [{"p1": 1.5}, {"p1": 2.0, "p2": 5.0 / 6.0}, {"p1": 1.0}]),
    (17520.0, 1.0, 3, (1, 4), [{"p1": 2.0}, {"p1": 4.0, "p2": 4.0 * THIRD}, {"p1": 2.0 * THIRD}])])
def test_a_solve_between_the_parts_of_a_split_period(tmp_path, cap, years_p2, hours, again, expected):
    """``s1`` realizes the first *hours* of p1, ``s3`` the rest; ``s2`` realizes p2 and holds *again* as p1."""
    rest = [["timeset", "ts_rest", "timeline", b64("tl"), "init"],
            ["timeset", "ts_rest", "timeset_duration", b64_map({f"t{hours + 1:03d}": 4.0 - hours}, "time"), "init"]]
    solves = [("s1", ["p1"], {}),
              ("s2", ["p1", "p2"], {**lad.BOTH[1][2], "period_timeset": lad._period_timesets(p1="ts_q", p2="ts_p2")}),
              ("s3", ["p1"], {"period_timeset": lad._period_timesets(p1="ts_rest")})]
    spec = _model(cap, periods={"p1": (1, hours), "p2": (5, 2)}, years={"p1": 2.0, "p2": years_p2}, sample=again, solves=solves,
                  extra=([["timeset", "ts_rest", None]], rest))
    assert _coal(spec, tmp_path) == [_approx(e) for e in expected]


def test_the_rolls_below_an_upper_solve_share_the_cap_over_time(tmp_path, caplog):
    solves = [("up", ["p1", "p2"], {"realized_periods": None, "_contains": ["d1", "d2"]}),
              ("d1", ["p1"], lad.ROLLING), ("d2", ["p2"], lad.ROLLING)]
    assert _coal(_model(CAP, solves=solves), tmp_path) == [
        _approx({"p1": 4.0, "p2": THIRD}), _approx({"p1": 1.0}), _approx({"p1": 1.0}), _approx({"p2": 1.0})]
    (line,) = lad._shared_lines(caplog)
    assert "each at most: up 100 %, d1 40 %, d2 100 % ('co2g')" in line


@pytest.mark.parametrize("nest", [False, True])
def test_the_rolls_of_one_solve_share_the_cap_over_time(tmp_path, caplog, nest):
    upper = [("up", ["p1", "p2"], {"realized_periods": None, "_contains": ["st"]})] if nest else []
    *above, first, second, third = _coal(_model(CAP, solves=[*upper, ("st", ["p1", "p2"], lad.ROLLING)]), tmp_path)
    assert (first, second, third) == (_approx({"p1": 1.0}), _approx({"p1": 1.0}), _approx({"p2": 1.0}))
    assert above == ([_approx({"p1": 4.0, "p2": THIRD})] if nest else [])
    assert lad._shared_lines(caplog) == []


@pytest.mark.parametrize("removal", [None, (35.0, {5: 1.0})])
def test_a_roll_that_looks_less_far_ahead_than_one_before_it_is_not_stopped(tmp_path, removal):
    rolls = {**lad.ROLLING, "rolling_solve_jump": b64(1.0), "rolling_solve_horizon": b64(6.0), "realized_periods": b64(["p1"])}
    *s1, s2 = _coal(_model(CAP, removal=removal, solves=[("s1", ["p1", "p2"], rolls), lad.BOTH[1]]), tmp_path)
    assert s1 == [*(_approx({"p1": hours, "p2": THIRD}) for hours in (4.0, 3.0, 2.0, 1.0)), *[_approx({"p2": THIRD})] * 2]
    assert s2["p2"] == pytest.approx(THIRD, abs=1e-7)


@pytest.mark.parametrize("cap, duration, expected", [
    (CAP, 5.0, [{"p1": 1.0}, {"p1": 1.0}, {"p2": 1.0}]), (8760.0, 4.0, [{"p1": 1.0}, {"p1": 1.0}])])
def test_hours_that_the_rolls_do_not_reach_get_no_part(tmp_path, cap, duration, expected):
    rolls = {**lad.ROLLING, "rolling_duration": b64(duration)}
    assert _coal(_model(cap, solves=[("st", ["p1", "p2"], rolls)]), tmp_path) == [_approx(e) for e in expected]


def test_a_period_without_years_counts_nothing(tmp_path, caplog):
    assert _coal(_model(CAP, years={"p1": 0.0, "p2": 3.0}, solves=lad.CHAIN), tmp_path) == [
        _approx({"p1": 4.0}), _approx({"p2": 5.0 / 3.0})]
    assert lad._shared_lines(caplog) == []


def test_a_solve_whose_share_is_too_small_names_the_cap(tmp_path):
    from flextool.engine.input._solve_state import ModelStatusError

    def spec(solves=None) -> dict:
        return _model(CAP, solves=solves, clean={"p1": 40.0, "p2": 9.0}, extra=lad._must_run(dict.fromkeys(range(1, 5), 1.0)))

    assert _coal(spec(), tmp_path / "one") == [_approx({"p1": 4.0, "p2": 0.0})]
    with pytest.raises(ModelStatusError, match="co2_max_cumulative is such a constraint: .* may use only its share"):
        _coal(spec(lad.CHAIN), tmp_path / "two")


@pytest.mark.parametrize("rolls", [False, True])
@pytest.mark.parametrize("cap, removal", [(1.1e9, None), (1e9, (35.0, {1: 1e5}))])
def test_what_the_solver_rounds_is_no_debt_in_a_large_system(tmp_path, cap, removal, rolls):
    solves = ([("st", ["p1", "p2", "p3"], {**lad.ROLLING, "rolling_solve_jump": b64(4.0), "rolling_solve_horizon": b64(8.0)})] if rolls else
              [AHEAD_THEN_ONE_EACH[0], ("s2", ["p2", "p3"], {"realized_periods": b64(["p2"])}), ("s3", ["p3"], {})])
    spec = _model(cap, removal=removal, solves=solves, demand=dict.fromkeys(range(1, 9), 50000.0), size=1e6,
                  **{**P3, "years": dict.fromkeys(P3["years"], 5.0)})
    first, *later = _coal(spec, tmp_path)
    assert first == {"p1": pytest.approx(cap / 10950.0, rel=1e-8), "p2": pytest.approx(0.0, abs=1e-3), "p3": pytest.approx(0.0, abs=1e-3)}
    assert len(later) == (1 if rolls else 2)
    assert [mwh for coal in later for mwh in coal.values()] == pytest.approx([0.0] * (2 if rolls else 3), abs=1e-3)


def test_a_cap_of_zero_is_not_divided(tmp_path, caplog):
    assert _coal(_model(0.0, solves=lad.CHAIN), tmp_path) == [_approx({"p1": 0.0}), _approx({"p2": 0.0})]
    assert lad._shared_lines(caplog) == []


# ---------------------------------------------------------------------------
# C. Solves that realize the plan of another one


def test_the_realization_gets_the_part_that_its_stochastic_solve_had(tmp_path):
    entities, values, _rows = lad._forecasts(("t001", "t005"))
    rows = lad._forecasts(("t001",))[2]
    spec = _model(CAP, steps=6, extra=(entities, values), solves=[("st", ["p1", "p2"], rows), ("s2", ["p2"], lad.KNOWN_P2)])
    _plan, realization, later = _coal(lad._with_wind(spec), tmp_path)
    assert (realization, later) == (_approx({"p1": 4.0}), _approx({"p2": THIRD}))


def test_the_rolls_of_a_realization_solve_get_the_part_of_the_rolls_they_follow(tmp_path):
    entities, values, rows = lad._forecasts(("t001", "t003", "t005"), ("p1", "p2"))
    solves = [("st", ["p1", "p2"], {**rows, **lad.AHEAD}), ("real", ["p1", "p2"], lad.AHEAD)]
    steps = lad._run(lad._with_wind(_model(CAP, steps=6, extra=(entities, values), solves=solves)), tmp_path)
    assert [_mwh(step) for name, step in steps.items() if name.startswith("real")] == [
        _approx({"p1": 2.0}), _approx({"p1": 2.0}), _approx({"p2": THIRD})]


def test_the_last_stage_of_a_market_design_gets_the_part_of_the_stages_before_it(tmp_path):
    design = {"solve_mode": b64("market_design"), "market_stages": b64(["da", "rt"])}
    spec = _model(CAP, solves=[("market", ["p1", "p2"], design), ("rt", ["p1", "p2"], lad.ROLLING),
                               ("da", ["p1", "p2"], {**lad.AHEAD, "rolling_solve_jump": b64(6.0)})])
    spec["parameter_values"] = [[*v[:3], b64(["market"]), v[4]] if v[:3] == ["model", "flextool", "solves"] else v
                                for v in spec["parameter_values"]]
    steps = lad._run(spec, tmp_path)
    assert [_mwh(step) for name, step in steps.items() if name.startswith("rt")] == [
        _approx({"p1": 2.0}), _approx({"p1": 2.0}), _approx({"p2": THIRD})]


def test_the_forecasts_of_a_finished_period_count_nothing(tmp_path):
    entities, values, rows = lad._forecasts()
    solves = [("s0", ["p2"], lad.KNOWN_P2), ("st", ["p1", "p2"], rows)]
    assert _coal(lad._with_wind(_model(CAP, steps=6, extra=(entities, values), solves=solves)), tmp_path) == [
        _approx({"p2": 1.0}), _approx({"p1": 2.0, "p2_high": 1.0, "p2_low": 1.6})]


# ---------------------------------------------------------------------------
# D. Removal


def test_removal_that_is_planned_again_in_a_finished_period_counts_nothing(tmp_path):
    second = ("s2", ["p1", "p2"], {**lad.BOTH[1][2], "period_timeset": lad._period_timesets(p1="ts_q", p2="ts_p2")})
    s1, s2 = lad._run(_model(8760.0, clean={"p1": 9.0, "p2": 30.0}, solves=[lad.BOTH[0], second], sample=(7, 2),
                             removal=(5.0, {**dict.fromkeys(range(1, 5), 0.5), 7: 2.0, 8: 2.0})), tmp_path).values()
    assert (_mwh(s1), _mwh(s1, "dac")) == (_approx({"p1": 0.0, "p2": 4.0 * THIRD}), _approx({"p1": 2.0, "p2": 0.0}))
    assert _mwh(s2)["p2"] == pytest.approx(4.0 * THIRD, abs=1e-7)


TWICE_IN_P1 = dict.fromkeys(range(1, 5), 2.0)


@pytest.mark.parametrize("where, plan, second, third", [
    ({7: 4.0, 8: 4.0}, {"p1": 0.0, "p2": 0.0, "p3": 4.0}, (0.0, 0.0), (2.0, 2.0)),
    ({5: 4.0, 6: 4.0}, {"p1": 0.0, "p2": 4.0, "p3": 0.0}, (2.0, 2.0), (0.0, 0.0))])
def test_a_solve_does_not_count_on_removal_that_another_one_would_realize(tmp_path, where, plan, second, third):
    s1, s2, s3 = lad._run(_model(17520.0, solves=AHEAD_THEN_ONE_EACH, demand=TWICE_IN_P1, removal=(2.0, where), **P3),
                          tmp_path).values()
    assert (_mwh(s1), _mwh(s1, "dac")) == (_approx({"p1": 4.0, "p2": 2.0, "p3": 2.0}), _approx(plan))
    assert (_mwh(s2)["p2"], _mwh(s2, "dac")["p2"]) == pytest.approx(second, abs=1e-7)
    assert (_mwh(s3)["p3"], _mwh(s3, "dac")["p3"]) == pytest.approx(third, abs=1e-7)


def test_a_plan_that_removes_later_is_no_licence_for_the_solve_below_it(tmp_path):
    from flextool.engine.input._solve_state import ModelStatusError

    def spec(lower: dict, **more) -> dict:
        upper = {"realized_periods": None, "_contains": list(lower), "plans_to_lower_solve_periods": b64(sorted(sum(lower.values(), [])))}
        three = {p: (1 + 2 * k, 2) for k, p in enumerate(("p1", "p2", "p3"))}
        return _model(0.0, nested=True, periods=three, years=dict.fromkeys(three, 1.0), clean=dict.fromkeys(three, 40.0),
                      removal=(5.0, dict.fromkeys(range(3, 7), 1.5)),
                      solves=[("u", list(three), upper), *((name, periods, lad.ROLLING) for name, periods in lower.items())], **more)

    for case, (lower, burned, removed) in enumerate([
            # The plan burns 6 and removes 6; d: 2, then 2 and 3.  What a roll removes less, the next one owes, and gets its own slack.
            ({"d1": ["p1"]}, [0.0], [0.0]),
            ({"d": ["p1", "p2", "p3"]}, [2.0, 2.0, 2.0], [0.0, 3.0 - OFF * (12 + 2), 3.0 + OFF * (12 + 2) - OFF * (12 + 2 + 5)]),
            ({"d": ["p1", "p2"], "e": ["p3"]}, [1.0, 2.0, 2.0], [0.0, 3.0 - OFF * (12 + 1), 2.0])]):
        u, *rolls = lad._run(spec(lower), tmp_path / str(case)).values()
        assert _mwh(u) == _approx({"p1": 2.0, "p2": 2.0, "p3": 2.0})
        assert [sum(_mwh(roll).values()) for roll in rolls] == pytest.approx(burned, abs=1e-7)
        assert [sum(_mwh(roll, "dac").values()) for roll in rolls] == pytest.approx(removed, abs=1e-7)
    with pytest.raises(ModelStatusError, match="CO2 removal that another solve would realize gives it no more room"):
        _coal(spec({"d1": ["p1"]}, extra=lad._must_run({1: 1.0, 2: 1.0})), tmp_path / "must_run")


@pytest.mark.parametrize("planned", [False, True])
def test_removal_in_hours_of_a_period_that_another_solve_realizes_gives_no_room(tmp_path, planned):
    rest = [["timeset", "ts_rest", "timeline", b64("tl"), "init"],
            ["timeset", "ts_rest", "timeset_duration", b64_map({"t003": 2.0}, "time"), "init"]]
    sz = ("sz", ["p1"], {"period_timeset": lad._period_timesets(p1="ts_rest")})
    upper = {"realized_periods": None, "_contains": ["s1"], "plans_to_lower_solve_periods": b64(["p1"])}
    model = (dict(nested=True, solves=[("u", ["p1"], upper), ("s1", ["p1"], {}), sz], demand={1: 2.0, 2: 2.0},
                  periods={"p1": (1, 4)}, years={"p1": 2.0}, clean={"p1": 40.0})
             if planned else dict(solves=[("s1", ["p1", "p2"], {}), sz]))
    *plan, s1, sz = lad._run(_model(8760.0, removal=(2.0, {3: 4.0, 4: 4.0}), extra=([["timeset", "ts_rest", None]], rest), **model),
                             tmp_path).values()
    assert [(_mwh(u), _mwh(u, "dac")) for u in plan] == ([(_approx({"p1": 6.0}), _approx({"p1": 4.0}))] if planned else [])
    flow = s1.solution.value("v_flow").with_columns(pl.col("p", "d", "t").cast(pl.Utf8)).filter(pl.col("p") == "coal_u")
    by_step = dict(flow.group_by("t").agg(pl.col("value").sum() * 10.0).iter_rows())
    assert by_step["t001"] + by_step["t002"] == pytest.approx(2.0, abs=1e-7)
    assert by_step.get("t005", 0.0) + by_step.get("t006", 0.0) == pytest.approx(0.0, abs=1e-7)
    assert (_mwh(sz), _mwh(sz, "dac")) == (_approx({"p1": 2.0}), _approx({"p1": 2.0}))


@pytest.mark.parametrize("made, planned", [("t005", [{"p1": 2.0}]), ("t001", [{"p1_high": 2.0, "p1_low": 2.0}, {"p1": 2.0}])])
def test_no_forecast_path_counts_on_removal_that_another_solve_would_realize(tmp_path, made, planned):
    entities, values, rows = lad._forecasts((made,))
    spec = _model(8760.0, steps=6, extra=(entities, values), solves=[("st", ["p1", "p2"], rows)], removal=(2.0, {5: 4.0, 6: 4.0}))
    st, *realization = lad._run(lad._with_wind(spec), tmp_path).values()
    assert [_mwh(st), *map(_mwh, realization)] == [_approx({**planned[0], "p2_high": 1.0, "p2_low": 1.6}), *map(_approx, planned[1:])]
    assert {p: mwh for p, mwh in _mwh(st, "dac").items() if p.startswith("p2")} == _approx({"p2_high": 1.0, "p2_low": 1.6})


@pytest.mark.parametrize("fee, burned, removed", [(35.0, [4.0, 0.0, 2.0], 2.0), (25.0, [8.0, 0.0, 2.0], 10.0 / 3.0)])
def test_a_solve_counts_the_fee_for_what_it_realizes_above_the_cap(tmp_path, fee, burned, removed):
    steps = lad._run(_model(17520.0, fee=fee, solves=AHEAD_THEN_ONE_EACH, demand=TWICE_IN_P1, removal=(2.0, {7: 4.0, 8: 4.0}), **P3),
                     tmp_path).values()
    assert [_mwh(step)[p] for step, p in zip(steps, P3["periods"])] == pytest.approx(burned, abs=1e-7)
    assert _mwh(list(steps)[-1], "dac")["p3"] == pytest.approx(removed, abs=1e-7)
    assert sum(tonnes for tonnes, _cost in _settled(tmp_path).values()) == pytest.approx(0.0, abs=1e-3)


def test_the_rolls_of_a_solve_keep_their_own_debt(tmp_path):
    solves = [AHEAD_THEN_ONE_EACH[0], ("s2", ["p2", "p3"], ROLL_1_2)]
    _s1, *rolls = lad._run(_model(17520.0, solves=solves, removal=(5.0, {6: 2.0, 8: 2.0}), **P3), tmp_path / "chain").values()
    assert [(_mwh(r), _mwh(r, "dac")) for r in rolls] == [
        (_approx({"p2": 2.0}), _approx({"p2": 2.0})), (_approx({"p2": 1.0, "p3": 0.0}), _approx({"p2": 2.0, "p3": 0.0})),
        # The last one: 4 t of s1 (4/3 of a tonne here), then 1, 1 + 2 and 1 burned and removed before it.
        (_approx({"p3": 2.0}), _approx({"p3": 2.0})), (_approx({"p3": 1.0}), _approx({"p3": 2.0 - OFF * (4.0 * THIRD + 5.0)}))]
    nested = [("up", ["p1"], {"realized_periods": None, "_contains": ["st"]}), ("st", ["p1"], ROLL_1_2)]
    _up, *rolls = lad._run(_model(0.0, periods={"p1": (1, 4)}, years={"p1": 2.0}, clean={"p1": 40.0}, solves=nested,
                                  demand={2: 0.0, 3: 0.0, 4: 0.0}, removal=(5.0, {2: 1.0})), tmp_path / "nested").values()
    assert [(_mwh(r)["p1"], _mwh(r, "dac")["p1"]) for r in rolls] == [
        pytest.approx(x, abs=1e-8) for x in ((1.0, 1.0), (0.0, 1.0 - OFF * 1.0), (0.0, 0.0), (0.0, 0.0))]


def test_the_rolls_below_an_upper_solve_share_a_cap_for_net_removal_over_time(tmp_path):
    each_hour = {**lad.ROLLING, "rolling_solve_jump": b64(1.0), "rolling_solve_horizon": b64(1.0)}
    solves = [("up", ["p1"], {"realized_periods": None, "_contains": ["st"]}), ("st", ["p1"], each_hour)]
    spec = _model(-8760.0, periods={"p1": (1, 4)}, years={"p1": 2.0}, clean={"p1": 40.0}, solves=solves,
                  demand=dict.fromkeys(range(1, 5), 0.0), removal=(5.0, dict.fromkeys(range(1, 5), 1.0)))
    up, *rolls = lad._run(spec, tmp_path).values()
    assert _mwh(up, "dac") == _approx({"p1": 2.0})
    assert [_mwh(roll, "dac") for roll in rolls] == [_approx({"p1": 0.5})] * 4


def test_solves_share_a_cap_for_net_removal_by_years(tmp_path, caplog):
    def run(solves: list, folder) -> list:
        return [_mwh(step, "dac") for step in lad._run(_model(
            -8760.0, solves=solves, demand=dict.fromkeys(range(1, 7), 0.0),
            removal=(5.0, {**dict.fromkeys(range(1, 5), 0.2), 5: 1.0, 6: 1.0})), folder).values()]

    def above() -> list[str]:
        return [r.getMessage() for r in caplog.records if "W-0655" in r.getMessage()]

    s1, s2 = run([lad.BOTH[0], ("s2", ["p2"], {})], tmp_path / "two")
    assert (s1, s2) == (_approx({"p1": 0.8, "p2": 0.4}), _approx({"p2": 0.4}))
    assert above() == []
    assert run([lad.BOTH[0]], tmp_path / "one") == [_approx({"p1": 0.8, "p2": 0.4})]
    (line,) = above()
    assert "emissions above co2_max_cumulative: -3,504 t CO2 by the end of p2, limit -8,760 t ('co2g')" in line


def test_a_run_that_ends_a_few_tonnes_above_the_cap_says_so(tmp_path, caplog):
    spec = _model(-8.76, solves=[lad.BOTH[0]], years={"p1": 0.002, "p2": 0.003}, demand=dict.fromkeys(range(1, 7), 0.0),
                  removal=(5.0, {**dict.fromkeys(range(1, 5), 0.2), 5: 1.0, 6: 1.0}))
    assert [_mwh(step, "dac") for step in lad._run(spec, tmp_path).values()] == [_approx({"p1": 0.8, "p2": 0.4})]
    (line,) = [r.getMessage() for r in caplog.records if "W-0655" in r.getMessage()]
    assert "emissions above co2_max_cumulative: -3.504 t CO2 by the end of p2, limit -8.76 t ('co2g')" in line


def _realized_net(step) -> float:
    """The tonnes that *step* emits net of removal in the hours that it realizes."""
    hours = set(step.flex_data.realized_dispatch.select(pl.all().cast(pl.Utf8)).iter_rows())
    size = dict(step.flex_data.p_unitsize.frame.select(pl.col("p").cast(pl.Utf8), "value").iter_rows())
    flow = step.solution.value("v_flow").select(pl.col("p", "sink", "d", "t").cast(pl.Utf8), "value")
    return sum({("coal_u", "elec"): 1.0, ("dac", "coal_n"): -1.0}.get((p, sink), 0.0) * v * size[p]
               for p, sink, d, t, v in flow.iter_rows() if (d, t) in hours)


@pytest.mark.parametrize("demand, removal, first, last", [(0.3, 0.45, [0.15, 0.0], -0.15), (0.05, 0.15, [0.05, 0.05], -0.1)])
def test_a_small_group_removes_what_its_first_rolls_emitted(tmp_path, demand, removal, first, last):
    hours = range(1, 13)
    spec = _model(0.0, steps=12, periods={"p1": (1, 12)}, years={"p1": 12.0 / 8760.0}, clean={"p1": 40.0},
                  solves=[("st", ["p1"], ROLL_1_2)], demand=dict.fromkeys(hours, demand),
                  removal=({h: 15.0 - 0.5 * h for h in hours}, dict.fromkeys(hours, removal)))
    rolls = [_realized_net(step) for step in lad._run(spec, tmp_path).values()]
    assert rolls == pytest.approx([*first, *[0.0] * 9, last], abs=1e-6)
    assert sum(rolls) == pytest.approx(0.0, abs=1e-6)


def _rolls(jump: float, horizon: float) -> dict:
    return {**lad.ROLLING, "rolling_solve_jump": b64(jump), "rolling_solve_horizon": b64(horizon)}


@pytest.mark.parametrize("per", ["cumulative", "annual"])
def test_what_the_solver_rounds_is_no_debt_where_emissions_and_removal_cancel(tmp_path, per):
    demand = [313007.2, 159468.8, 350032.4, 162156.3, 273545.4, 138254.6, 293835.5, 152158.3, 281880.5, 286058.8]
    spec = _model(0.0, per=per, size=2336224.003336296, periods={"p1": (1, 6), "p2": (7, 4)}, years={"p1": 10.0, "p2": 10.0},
                  clean={"p1": 40.0, "p2": 60.0}, solves=[("st", ["p1", "p2"], _rolls(5.0, 5.0))],
                  demand=dict(enumerate(demand, 1)), removal=(5.0, {1: 542969.6, 2: 840413.9}))
    first, second = lad._run(spec, tmp_path).values()
    for unit in ("coal_u", "dac"):
        assert _mwh(first, unit) == {"p1": pytest.approx(sum(demand[:5]), rel=1e-8)}
        assert _mwh(second, unit) == pytest.approx({"p1": 0.0, "p2": 0.0}, abs=1e-2)


def _nested_plan(rolls: dict) -> list:
    """``u`` over ``d1`` {p1} and ``d2`` {p2}, which roll as *rolls* and follow its plan."""
    upper = {"realized_periods": None, "_contains": ["d1", "d2"], "plans_to_lower_solve_periods": b64(["p1", "p2"])}
    return [("u", ["p1", "p2"], upper), ("d1", ["p1"], rolls), ("d2", ["p2"], rolls)]


def test_a_roll_can_follow_a_plan_that_removes_at_full_power(tmp_path):
    demand = [95475.8, 102773.3, 49798.8, 83876.7, 114146.9, 93423.1, 56842.8, 54616.3, 93416.9, 91413.0, 105766.0, 123003.2]
    removal = [56978.0, 98845.1, 28342.9, 32216.5, 92900.7, 88977.4]
    spec = _model(0.0, steps=12, size=928135.9221096693, nested=True, periods={"p1": (1, 6), "p2": (7, 6)}, years={"p1": 10.0, "p2": 10.0},
                  clean={"p1": 20.0, "p2": 90.0}, solves=_nested_plan(_rolls(2.0, 2.0)), demand=dict(enumerate(demand, 1)),
                  removal=(2.0, dict(enumerate(removal, 1))))
    _u, *rolls = lad._run(spec, tmp_path).values()
    assert [_mwh(roll)["p1"] for roll in rolls[:3]] == pytest.approx([0.0] * 3, abs=1e-1)
    assert [_mwh(roll, "dac")["p1"] for roll in rolls[:3]] == pytest.approx(
        [sum(removal[k:k + 2]) for k in (0, 2, 4)], rel=1e-6)
    assert sum(_mwh(roll)["p2"] for roll in rolls[3:]) == pytest.approx(sum(removal), rel=1e-6)


def test_a_roll_can_follow_a_plan_within_a_cap_per_period(tmp_path):
    demand = [892.7, 952.7, 900.9, 1136.2, 1436.5, 1691.2, 1630.4, 1658.8, 1714.5, 946.6, 1618.0, 715.5]
    removal = {1: 1721.1, 2: 1617.0, 3: 2086.3, 7: 1278.9, 8: 1378.9, 9: 1666.5}
    spec = _model(0.0, per="annual", steps=12, size=12260.0, nested=True, periods={"p1": (1, 6), "p2": (7, 6)},
                  years={"p1": 10.0, "p2": 10.0}, clean={"p1": 40.0, "p2": 90.0}, solves=_nested_plan(_rolls(1.0, 1.0)),
                  demand=dict(enumerate(demand, 1)), removal=(2.0, removal))
    u, *rolls = lad._run(spec, tmp_path).values()
    expected = {"p1": min(sum(demand[:6]), 5424.4), "p2": min(sum(demand[6:]), 4324.3)}
    for steps in ([u], rolls):
        for unit in ("coal_u", "dac"):
            done = [_mwh(step, unit) for step in steps]
            assert {p: sum(of.get(p, 0.0) for of in done) for p in expected} == pytest.approx(expected, rel=1e-6)


def test_a_right_side_that_asks_for_removal_is_looser_by_the_rounding_only(tmp_path):
    from dataclasses import replace

    from polar_high import Param

    from flextool.engine.model.core._co2 import _co2_annual_cap_with_carry, co2_cumulative_limits

    def of_p1(value: float) -> Param:
        return Param(("g", "d"), pl.DataFrame({"g": ["co2g"], "d": ["p1"], "value": [value]}))

    def right(per: str, removal: bool, owed: float, gross: float, planned: bool = False) -> float:
        """The right side of a roll before which *owed* tonnes were emitted net and *gross* burned and removed; *planned*: of the
        first roll below a plan of these *gross* tonnes that is -*owed* by the end of the roll."""
        spec = _model(0.0, per=per, periods={"p1": (1, 4)}, years={"p1": 4.0 / 8760.0}, clean={"p1": 40.0},
                      removal=(5.0, {4: 1.0}) if removal else None)
        (step,) = lad._run(spec, tmp_path / f"{per}{removal}{owed}{planned}").values()
        fields = (("plan_quota_annual", "plan_quota_cumulative", "plan_quota_realized"), ("plan_rounding_annual", "plan_rounding_cumulative")) if planned else (
            ("cum_realized_tonnes", "cum_realized_represented", "own_realized_represented"), ("cum_rounding_tonnes", "cum_rounding_represented"))
        d = replace(step.flex_data, **{f"p_co2_{name}": of_p1(value) for names, value in zip(fields, (-owed if planned else owed, 1e-7 * gross))
                                       for name in names})
        if per == "cumulative":
            (value,) = co2_cumulative_limits(d).right.values()
            return value
        return _co2_annual_cap_with_carry(d).frame["value"][0] * 4.0 / 8760.0   # tonnes a year

    for per in ("cumulative", "annual"):
        assert [right(per, True, 1000.0, 5e6), right(per, True, 1000.0, 5e6, planned=True)] == pytest.approx([-999.5] * 2, rel=1e-9)
        assert right(per, True, 0.2, 5e6) == 0.0
        assert right(per, True, -3.0, 5e6) == pytest.approx(3.0, rel=1e-9)   # room is not rounded up
    assert right("cumulative", False, 1000.0, 5e6) == 0.0


@pytest.mark.parametrize("per", ["cumulative", "annual"])
def test_a_cap_for_net_removal_holds_where_nothing_can_emit(tmp_path, per):
    def run(cap: float, folder, rows: "dict | None" = None) -> dict:
        other = ([["node", "coal_m", None], ["commodity__node", ["coal", "coal_m"], None]],
                 [["node", "coal_m", "node_type", b64("commodity"), "init"]])
        spec = _model(cap, per=per, extra=other, periods={"p1": (1, 4)}, years={"p1": 1.0}, clean={"p1": 40.0},
                      solves=[("st", ["p1"], rows or {})], removal=(5.0, dict.fromkeys(range(1, 5), 2.0)))
        spec["entities"] = [["unit__inputNode", ["coal_u", "coal_m"], None] if e[0] == "unit__inputNode" else e for e in spec["entities"]]
        spec["entity_alternatives"].append(["node", ["coal_m"], "init", True])
        return lad._run(spec, folder)

    (st,) = run(-8760.0, tmp_path / "one").values()
    assert (_mwh(st), _mwh(st, "dac")) == (_approx({"p1": 4.0}), _approx({"p1": 4.0}))
    assert st.solution.obj == pytest.approx(131400.0, rel=1e-9)
    assert [_mwh(roll, "dac") for roll in run(-8760.0, tmp_path / "rolls", lad.ROLLING).values()] == [
        {"p1": pytest.approx(2.0, abs=1e-6)}] * 2
    (st,) = run(8760.0, tmp_path / "room").values()
    assert _mwh(st, "dac") == _approx({"p1": 0.0})
    assert st.solution.obj == pytest.approx(87600.0, rel=1e-9)


# ---------------------------------------------------------------------------
# E. The fee, F. the price


def test_the_fee_is_settled_on_all_that_was_emitted(tmp_path, caplog):
    s1, s2 = _coal(_model(CAP, fee=5.0, solves=lad.BOTH), tmp_path)
    assert (s1, s2["p2"]) == (_approx({"p1": 4.0, "p2": 2.0}), pytest.approx(2.0, abs=1e-7))
    assert _settled(tmp_path) == {("1", "p1"): pytest.approx((8760.0, 43800.0)), ("1", "p2"): pytest.approx((13140.0, 65700.0))}
    assert not [r for r in caplog.records if "W-0655" in r.getMessage()]   # what is above the cap is paid for


@pytest.mark.parametrize("beyond", [[], [("t2", 50.0, None)]])
def test_the_rolls_below_a_plan_do_not_get_the_tiers_that_it_has_used(tmp_path, beyond):
    upper = {"realized_periods": None, "_contains": ["st"], "plans_to_lower_solve_periods": b64(["p1"])}
    spec = _model(4380.0, nested=True, fee=[("t1", 5.0, 4380.0), *beyond], demand={1: 2.0, 2: 2.0, 3: 0.0, 4: 0.0},
                  periods={"p1": (1, 4)}, years={"p1": 2.0}, clean={"p1": 40.0},
                  solves=[("up", ["p1"], upper), ("st", ["p1"], lad.ROLLING)])
    assert _coal(spec, tmp_path) == [_approx({"p1": 2.0}), _approx({"p1": 2.0}), _approx({"p1": 0.0})]
    settled = _settled(tmp_path)
    assert settled["t1", "p1"] == pytest.approx((4380.0, 21900.0))
    assert sum(tonnes for tonnes, _cost in settled.values()) == pytest.approx(4380.0)


@pytest.mark.parametrize("price, beyond, burned", [(5.0, [], 2.0), (5.0, [("t2", 50.0, None)], 2.0), (35.0, [("t2", 50.0, None)], 1.0)])
def test_the_rolls_below_a_plan_go_on_in_the_ladder_of_a_cap_per_period(tmp_path, price, beyond, burned):
    upper = {"realized_periods": None, "_contains": ["st"], "plans_to_lower_solve_periods": b64(["p1"])}
    spec = _model(2190.0, per="annual", nested=True, fee=[("t1", price, 2190.0), *beyond],
                  demand={1: 2.0, 2: 2.0, 3: 0.0, 4: 0.0}, periods={"p1": (1, 4)}, years={"p1": 2.0}, clean={"p1": 40.0},
                  solves=[("up", ["p1"], upper), ("st", ["p1"], lad.ROLLING)])
    assert _coal(spec, tmp_path) == [_approx({"p1": burned}), _approx({"p1": burned}), _approx({"p1": 0.0})]
    settled = _settled(tmp_path, "annual")
    assert [sum(column) for column in zip(*settled.values())] == pytest.approx([burned - 1.0, (burned - 1.0) * 5.0], abs=1e-6)


def test_the_rolls_below_a_plan_within_the_cap_burn_what_it_planned(tmp_path):
    def upper(lower: str, hands: list[str]) -> dict:
        return {"realized_periods": None, "_contains": [lower], "plans_to_lower_solve_periods": b64(hands)}

    each_hour = {**lad.ROLLING, "rolling_solve_jump": b64(1.0), "rolling_solve_horizon": b64(1.0)}
    solves = [("u1", ["p1", "p2"], upper("d1", ["p1"])), ("d1", ["p1"], {}),
              ("u2", ["p1", "p2"], upper("d2", ["p1", "p2"])), ("d2", ["p2"], each_hour)]
    *_, first, second = _coal(_model(CAP, nested=True, fee=[("t1", 25.0, 13140.0)], demand={6: 0.0}, solves=solves), tmp_path)
    assert (first, second) == (_approx({"p2": THIRD}), _approx({"p2": 0.0}))
    assert sum(tonnes for tonnes, _cost in _settled(tmp_path).values()) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("total_p2, removal, in_p2, in_p3", [
    (21900.0, None, 0.875, 23542.5 / 13140.0), (21900.0, (100.0, {1: 1.0}), 0.875, 23542.5 / 13140.0),
    (8760.0, (100.0, {1: 1.0}), 0.0, 2.0)])
def test_a_fee_ladder_that_a_look_ahead_has_used_does_not_stop_a_later_solve(tmp_path, total_p2, removal, in_p2, in_p3):
    spec = _model({"p1": 8760.0, "p2": total_p2, "p3": 43800.0}, fee=[("t1", 5.0, 4380.0)], solves=AHEAD_THEN_ONE_EACH,
                  removal=removal, **{**P3, "clean": {"p1": 60.0, "p2": 30.0, "p3": 25.0}})
    s1, s2, s3 = _coal(spec, tmp_path)
    assert (s1["p1"], s2, s3) == (pytest.approx(3.0, abs=1e-7), _approx({"p2": in_p2}), _approx({"p3": in_p3}))
    settled = _settled(tmp_path)
    assert [sum(column) for column in zip(*settled.values())] == pytest.approx([4380.0, 21900.0])


def test_a_period_without_years_does_not_change_the_fee(tmp_path):
    assert _coal(_model(13140.0, fee=17.0, years={"p1": 0.0, "p2": 3.0}), tmp_path) == [_approx({"p1": 4.0, "p2": 2.0})]
    assert _settled(tmp_path) == {("1", "p2"): pytest.approx((13140.0, 223380.0))}


def test_a_run_that_ends_early_is_settled_against_the_years_it_realized(tmp_path):
    assert _coal(_model(CAP, fee=5.0, solves=lad.BOTH[:1]), tmp_path) == [_approx({"p1": 4.0, "p2": 2.0})]
    assert _settled(tmp_path) == {("1", "p1"): pytest.approx((8760.0, 43800.0))}


def test_a_fee_above_the_savings_keeps_the_cap(tmp_path):
    second = ("s2", ["p1", "p2"], {**lad.BOTH[1][2], "period_timeset": lad._period_timesets(p1="ts_q", p2="ts_p2")})
    _s1, s2 = _coal(_model(CAP, fee=25.0, solves=[lad.BOTH[0], second], sample=(7, 2), demand={7: 0.0, 8: 0.0}), tmp_path)
    assert s2["p2"] == pytest.approx(THIRD, abs=1e-7)
    assert sum(tonnes for tonnes, _cost in _settled(tmp_path).values()) == pytest.approx(0.0, abs=1e-3)


def test_a_fee_ladder_is_shared_by_years_like_the_cap(tmp_path):
    assert _coal(_model(CAP, fee=[("t1", 5.0, 4380.0), ("t2", 50.0, None)], solves=lad.CHAIN), tmp_path) == [
        _approx({"p1": 2.4}), _approx({"p2": 1.2})]
    settled = _settled(tmp_path)
    assert (settled["t1", "p1"], settled["t1", "p2"]) == (pytest.approx((1752.0, 8760.0)), pytest.approx((2628.0, 13140.0)))
    assert settled["t2", "p1"][0] + settled["t2", "p2"][0] == pytest.approx(0.0, abs=1e-3)


def test_the_price_of_a_period_is_that_of_the_solve_that_realized_it(tmp_path):
    from tests.engine._unit_db import write_run_outputs

    steps = lad._run(_model(CAP, solves=lad.CHAIN, clean={"p1": 9.0, "p2": 30.0}), tmp_path)
    prices = pl.read_parquet(write_run_outputs(steps, tmp_path / "w", "base", tmp_path) / "co2_price_cumulative_d_g.parquet")
    (column,) = [c for c in prices.columns if "co2g" in c]
    assert dict(prices.select("period", column).iter_rows()) == _approx({"p1": 0.0, "p2": 20.0})


def test_the_price_counts_the_limit_of_what_a_solve_realizes_itself(tmp_path):
    from tests.engine._unit_db import write_run_outputs

    steps = lad._run(_model(17520.0, solves=AHEAD_THEN_ONE_EACH, demand=TWICE_IN_P1, removal=(2.0, {7: 4.0, 8: 4.0}), **P3), tmp_path)
    prices = pl.read_parquet(write_run_outputs(steps, tmp_path / "w", "base", tmp_path) / "co2_price_cumulative_d_g.parquet")
    (column,) = [c for c in prices.columns if "co2g" in c]
    assert dict(prices.select("period", column).iter_rows()) == _approx({"p1": 30.0, "p2": 20.0, "p3": 2.0})


# ---------------------------------------------------------------------------
# G. A total per period

TOTALS = {"p1": 8760.0, "p2": 21900.0}


@pytest.mark.parametrize("cap, clean_p1, rows, expected", [
    (TOTALS, 9.0, {}, [{"p1": 0.0, "p2": 5.0 / 3.0}]), ({**TOTALS, "p1": float("inf")}, 40.0, {}, [{"p1": 4.0, "p2": THIRD}]),
    ({"p1": 4380.0, "p2": 17520.0}, 40.0, lad.ROLLING, [{"p1": 0.5}, {"p1": 0.5}, {"p2": 1.0}])])
def test_a_total_per_period(tmp_path, caplog, cap, clean_p1, rows, expected):
    spec = _model(cap, solves=[("st", ["p1", "p2"], rows)], clean={"p1": clean_p1, "p2": 30.0})
    assert _coal(spec, tmp_path) == [_approx(e) for e in expected]
    assert lad._shared_lines(caplog) == []


def test_a_total_per_period_is_the_same_in_one_solve_and_in_two_and_prices_each_period(tmp_path, caplog):
    from tests.engine._unit_db import write_run_outputs

    for name, solves, costs in (("one", None, [963_600.0]), ("two", lad.CHAIN, [438_000.0, 525_600.0])):
        folder = tmp_path / name
        steps = lad._run(_model(TOTALS, solves=solves), folder)
        assert {p: v for step in steps.values() for p, v in _mwh(step).items()} == _approx({"p1": 2.0, "p2": 1.0})
        assert [step.solution.obj for step in steps.values()] == pytest.approx(costs, rel=1e-9)
        prices = pl.read_parquet(write_run_outputs(steps, folder / "w", "base", folder) / "co2_price_cumulative_d_g.parquet")
        (column,) = [c for c in prices.columns if "co2g" in c]
        assert dict(prices.select("period", column).iter_rows()) == _approx({"p1": 30.0, "p2": 20.0})
    assert lad._shared_lines(caplog) == []


def test_a_period_without_a_total_shares_that_of_a_later_one(tmp_path, caplog):
    assert _coal(_model({**TOTALS, "p1": float("inf")}, solves=lad.CHAIN), tmp_path / "two") == [
        _approx({"p1": 2.0}), _approx({"p2": 1.0})]
    each = [(f"s{p[1]}", [p], {}) for p in P3["periods"]]
    assert _coal(_model({"p1": 8760.0, "p2": float("inf"), "p3": 21900.0}, solves=each,
                        **{**P3, "clean": {**P3["clean"], "p1": 9.0}}), tmp_path / "three") == [
        _approx({"p1": 0.0}), _approx({"p2": 7.0 / 6.0}), _approx({"p3": 0.5})]
    lines = [line.split("each at most: ")[1] for line in lad._shared_lines(caplog)]
    assert [line.split(" ('co2g')")[0] for line in lines] == [
        "of the total of p2: s1 40 %, s2 100 %", "of what the total of p3 adds to that of p1: s2 50 %, s3 100 %"]


@pytest.mark.parametrize("solves", [None, lad.CHAIN])
def test_a_tonne_above_two_totals_pays_the_fee_once(tmp_path, solves):
    steps = lad._run(_model(TOTALS, fee=25.0, solves=solves, clean={"p1": 60.0, "p2": 30.0}), tmp_path)
    assert {p: v for step in steps.values() for p, v in _mwh(step).items()} == _approx({"p1": 4.0, "p2": 1.0})
    assert _settled(tmp_path) == {("1", "p1"): pytest.approx((3504.0, 87600.0)), ("1", "p2"): pytest.approx((5256.0, 131400.0))}


def test_a_plan_is_followed_within_every_total_that_it_counts_in(tmp_path):
    upper = {"realized_periods": None, "_contains": ["d1", "d2"], "plans_to_lower_solve_periods": b64(["p1", "p2"])}
    solves = [("u", ["p1", "p2"], upper), ("d1", ["p1"], lad.ROLLING), ("d2", ["p2"], lad.ROLLING)]
    assert _coal(_model({"p1": CAP, "p2": CAP}, nested=True, solves=solves, clean={"p1": 40.0, "p2": 60.0}), tmp_path) == [
        _approx({"p1": 0.0, "p2": 5.0 / 3.0}), *[_approx({"p1": 0.0})] * 2, _approx({"p2": 5.0 / 3.0})]


def test_the_table_of_the_plan_shows_the_smallest_limit(tmp_path):
    upper = {"realized_periods": None, "_contains": ["d1", "d2"], "plans_to_lower_solve_periods": b64(["p1", "p2"])}
    solves = [("u", ["p1", "p2"], upper), ("d1", ["p1"], {}), ("d2", ["p2"], {})]
    assert _coal(_model(TOTALS, nested=True, solves=solves, clean={"p1": 40.0, "p2": 9.0}), tmp_path) == [
        _approx({"p1": 2.0, "p2": 0.0}), _approx({"p1": 2.0}), _approx({"p2": 0.0})]
    parts = [pl.read_parquet(path) for path in sorted((tmp_path / "w" / "output_raw").glob("co2_plan_report__d*.parquet"))]
    limits = pl.concat(parts).filter(pl.col("parameter") == "limit_cumulative")
    assert dict(limits.select("period", "value").iter_rows()) == {"p1": pytest.approx(8760.0), "p2": pytest.approx(21900.0)}


def test_a_forecast_with_a_total_of_its_own(tmp_path):
    entities, values, rows = lad._forecasts()
    spec = _model({**TOTALS, "p2_high": 8760.0}, steps=6, extra=(entities, values), solves=[("st", ["p1", "p2"], rows)])
    assert _coal(lad._with_wind(spec), tmp_path) == [_approx({"p1": 2.0, "p2_high": 0.0, "p2_low": 1.0})]


@pytest.mark.parametrize("cap", [TOTALS, {"p2": 13140.0, "p1": 21900.0}])
def test_the_totals_are_in_the_order_of_time(tmp_path, cap):
    """The solves do not tell the order of p1 and p2, and the run meets p2 first; so the map's own order holds."""
    assert _coal(_model(cap, solves=lad.CHAIN[::-1]), tmp_path) == [_approx({"p2": 1.0}), _approx({"p1": 2.0})]


@pytest.mark.parametrize("cap, message", [
    ({"p1": 21900.0, "p2": 8760.0}, "the total falls from 21900 \\(p1\\) to 8760 \\(p2\\)"),
    ({"p1": 21900.0}, "'co2_max_cumulative' .*: no total for period 'p2'")])
def test_a_total_that_falls_or_is_missing_is_an_input_error(tmp_path, cap, message):
    from flextool.engine.input._solve_state import FlexToolConfigError

    with pytest.raises(FlexToolConfigError, match=message):
        _coal(_model(cap), tmp_path)


def test_the_total_of_a_period_that_is_not_solved_has_no_effect(tmp_path):
    spec = _model({"p1": 1.0, "p2": 21900.0}, solves=[("s2", ["p2"], {})])
    spec["entities"].append(["solve", "other", None])   # p1 is a period of the database
    spec["parameter_values"].append(["solve", "other", "period_timeset", lad._period_timesets(p1="ts_p1"), "init"])
    assert _coal(spec, tmp_path) == [_approx({"p2": 5.0 / 3.0})]
