"""Relabelling invariance: the LP does not depend on how step, period and forecast labels sort as text.

Step and period names are free labels (``docs/reference/entities_and_time.md``: a step name is "abstract like
't0001' or ... a datetime format of choice"); the timeline keeps its steps in list order, a solve keeps its
periods in ``period_timeset`` order and its forecasts in ``stochastic_branches`` order.  So renaming every label,
while keeping those orders, must give the same LP with the names renamed.

Each case runs one fixture scenario twice:

* *padded*: step names as in the fixture (``t0001`` ...), the periods relabelled so that text order = solve
  order (``p2020, p2025, p2030, p2035`` -> ``p02, p10, p15, p20``) and the forecasts likewise (``f02, f03, f09,
  f10``);
* *unpadded*: step ``t0001`` -> ``t9``, ``t0002`` -> ``t10``, ... (the first step sorts after the others, the
  last before them), periods ``p2, p10, p15, p20`` (``p10`` sorts before ``p2``) and forecasts ``f2, f3, f9, f10``
  (``f10`` sorts first, ``f9`` last).

The unpadded run's names are renamed back (``t9`` -> ``t0001``, ``p2`` -> ``p02``, ``period1_f2`` ->
``period1_f02``) and every built LP is compared with the padded run's, build by build, up to row and column order
(``lp_snapshot.canonical_diff``, exact).  The expected difference is none: a relabelling cannot change the model.

Cases (single, rolling and nested solves take different producers of the time structure, and the stochastic and
representative-period cases reach the model rows and hand-offs that pick a first or last step, period, base period
or forecast):

* single: ``y2020_2029_2x5y`` (two periods of 48 hourly steps, coal and wind investments) plus a battery bound
  ``bind_forward_only`` (the storage start step and the forward-only predecessor of the first step);
* rolling: the same two periods as a rolling dispatch (horizon 12 h, jump 8 h);
* nested: ``multi_fullYear_battery_nested_24h_invest_one_solve`` with a shorter dispatch roll (horizon 36 h, jump
  24 h, ``storage_nested_method`` fix_price): an invest solve on 24 h steps, a storage solve on 6 h steps and the
  rolling dispatch, over four periods;
* rp_sequence: two solves on a representative-period timeset (blocks at ``t0001`` and ``t0009``) with three base
  periods ``t0001, t0013, t0025`` (unpadded ``t9, t21, t33``: the first base sorts last), a
  ``bind_forward_only_blended_weights`` battery whose base-period chain level the first solve hands to the second;
* blocks_rolling: a ``bind_intraperiod_blocks`` battery in a rolling dispatch over two periods of three timeset
  blocks each (the block starts and the scope start levels handed to the next roll);
* fan_forward / fan_within_solve: the stochastic two-day dispatch (a fan of four forecasts in the solve's first
  period) with ``hydro_reservoir`` bound ``bind_forward_only`` from its reference value (the equal start of the
  forecasts) or ``bind_within_solve`` (the equal end of every path);
* rp_fan: representative periods (``lh2_three_region_rp_invest``) with a fan of two forecasts in the first
  period (``rp_stoch_first_period`` of ``lp_snapshot``): the forecasts' equal base-period chain start
  (``rp_inter_period_fan_start``);
* retire: ``multi_year_one_solve`` (one solve over four periods) with ``coal_plant``'s ``existing`` falling from
  the first to the second period (the retirement causes take "the period before");
* split_cycle / split_blocks: the rolling stochastic week (``rk_storage_cycle`` / ``rk_blocks`` of
  ``lp_snapshot``): realization rolls split ``period1`` into the jump and one tail per forecast, the storage
  cycles within the period's part per path (the seam end d*);
* no_profile: the shipped ``howto_demand`` model, scenario ``basic`` (demand served by a coal unit, three periods
  of a three-week timeset), which has no ``profile`` entity: the output side then builds its profile frame from
  the solve's time steps instead of pivoting a parameter.

The output tables (``test_output_tables_invariant_under_label_order``): every CSV result table of the unpadded run
equals the padded run's, row for row and cell for cell, after renaming (rows in the run's period and step order,
not by name).  Cases retire, rolling, fan_forward and no_profile; not the nested case, whose LPs are equal but whose battery
dispatch has equal-cost alternatives that the solver picks by row order (same objective, other flows).
"""
from __future__ import annotations

import base64
import csv
import json
import re
from pathlib import Path

import pytest

from tests.engine import _solve_copy_models as scm

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PERIODS = {"p2020": ("p02", "p2"), "p2025": ("p10", "p10"), "p2030": ("p15", "p15"), "p2035": ("p20", "p20"),
           "y2030": ("p02", "p2"), "y2040": ("p10", "p10")}
FORECASTS = {"realized": ("f02", "f2"), "upper": ("f03", "f3"), "lower": ("f09", "f9"), "mid": ("f10", "f10")}
STEP_OFFSET = 8  # unpadded t0001 -> t9
_STEP = re.compile(r"^t0*(\d+)$")
_NOT_LABELS = ("type", "index_type", "index_name", "value_type")
_RP_WEIGHTS = {"type": "map", "index_type": "str", "index_name": "base_period", "rank": 1,
               "data": [[base, {"type": "map", "index_type": "str", "index_name": "representative_period", "rank": 1,
                                "data": [["t0001", w], ["t0009", 1.0 - w]]}]
                        for base, w in (("t0001", 0.25), ("t0013", 0.5), ("t0025", 0.75))]}


def _scenario(name: str, base: list[str], values: list, entities: list = ()):
    """``tests.json`` + an override alternative ``name`` on the alternatives ``base`` (scenario ``name``)."""
    def make(data: dict) -> dict:
        return scm.lp_snapshot()._overlay(data, name=name, base=base, values=values, entities=list(entities))
    return make


def _patch(name: str, values: list = ()):
    """The ``lp_snapshot`` fixture patch ``name`` (scenario ``name``), with ``values`` added to its alternative."""
    def make(data: dict) -> dict:
        data = scm.lp_snapshot().PATCHES[name](data)
        for cls, ent, param, val in values:
            data["parameter_values"].append([cls, ent, param, scm.lp_snapshot()._pack(val), name])
        return data
    return make


def _rp_fan(data: dict) -> dict:
    """``lp_snapshot``'s ``rp_stoch_first_period`` with the forecasts named ``upper`` / ``mid`` (relabelled below) and
    ``lh2_B`` (``bind_forward_only_blended_weights``) starting free, so ``rp_inter_period_fan_start`` ties its
    forecasts' chain starts."""
    scm.lp_snapshot()
    from lp_snapshot_fixtures import _coarse_storage as cs

    return cs._overlay(data, name="relabel", base="lh2_three_region_rp_invest",
                       entities=[["group", "rp_stoch_g"], ["group__node", ["rp_stoch_g", "lh2_B"]]],
                       values=[["solve", cs._RP_SOLVE, "stochastic_branches",
                                cs._rp_stoch_branches("y2030", "t0001", {"upper": 0.3, "mid": 0.7})],
                               ["solve", cs._RP_SOLVE, "dispatch_realization_method", "within_solve"],
                               ["group", "rp_stoch_g", "include_stochastics", "yes"],
                               ["storage", "lh2_B", "storage_start_end_method", "fix_nothing"]]
                       + [["storage", n, "storage_binding_method", m] for n, m in cs._RP_METHODS_MIX.items()])


def _howto_demand_basic(data: dict) -> dict:
    """``tests.json``'s schema with the data of the shipped ``howto_demand`` model's scenario ``basic`` (both at the
    same data version): its periods ``p1, p2, p3`` renamed ``p2020, p2025, p2030`` (relabelled below) and its values
    packed as the fixtures pack them.  No ``profile`` entity."""
    from flextool._resources import package_data_path

    demand = json.loads(package_data_path("schemas/canonical_databases/howto_demand.json").read_text(encoding="utf-8"))
    assert demand["metadata"] == data["metadata"]
    assert not any(e[0] == "profile" for e in demand["entities"])
    keep = {"start", "coal"}
    periods = {'"p1"': '"p2020"', '"p2"': '"p2025"', '"p3"': '"p2030"'}

    def pack(text: str) -> str:
        text = re.sub(r'"p[123]"', lambda m: periods[m.group()], text)
        return base64.b64encode(text.encode("utf-8")).decode("ascii")

    data = dict(data)
    data["entities"] = demand["entities"]
    data["entity_alternatives"] = [r for r in demand["entity_alternatives"] if r[2] in keep]
    data["alternatives"] = [r for r in demand["alternatives"] if r[0] in keep]
    data["scenarios"] = [r for r in demand["scenarios"] if r[0] == "basic"]
    data["scenario_alternatives"] = [r for r in demand["scenario_alternatives"] if r[0] == "basic"]
    data["parameter_values"] = [[cls, ent, par, [pack(text), kind], alt]
                                for cls, ent, par, (text, kind), alt in demand["parameter_values"] if alt in keep]
    return data


def _chain(scenario: str) -> list[str]:
    """The alternatives of ``scenario`` in ``tests.json``, first first."""
    rows = [r for r in json.loads((FIXTURES / "tests.json").read_text(encoding="utf-8"))["scenario_alternatives"]
            if r[0] == scenario]
    after = {a: b for _, a, b in rows}
    alt = next(a for a in after if a not in set(after.values()))
    chain = []
    while alt is not None:
        chain.append(alt)
        alt = after.get(alt)
    return chain


def _pmap(values: dict, index_name: str = "period") -> dict:
    return scm.lp_snapshot()._pmap(values, index_name)


CASES = {
    "single": ("tests.json", _scenario(
        "relabel", ["init", "west", "wind", "coal", "coal_invest", "wind_invest", "battery", "2x5y"],
        [["storage", "battery", "storage_binding_method", "bind_forward_only"],
         ["storage", "battery", "storage_start_end_method", "fix_nothing"]])),
    "rolling": ("tests.json", _scenario(
        "relabel", ["init", "west", "wind", "coal", "battery", "2x5y"],
        [["solve", "y2020_2029_2x5y", "solve_mode", "rolling_window"],
         ["solve", "y2020_2029_2x5y", "rolling_solve_horizon", 12.0],
         ["solve", "y2020_2029_2x5y", "rolling_solve_jump", 8.0]])),
    "nested": ("tests.json", _scenario(
        "relabel", ["init", "west", "coal", "coal_invest", "wind", "wind_invest", "battery", "battery_invest",
                    "invest_solveSequence_5weeks", "invest_allYears_5weeks", "fullYear", "dispatch_fullYear_roll",
                    "storage_fullYear_6h", "invest_24h", "bind_battery_forward", "unlimited_investment"],
        [["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", 36.0],
         ["solve", "dispatch_fullYear_roll", "rolling_solve_jump", 24.0],
         ["storage", "battery", "storage_nested_method", "fix_price"]])),
    "retire": ("tests.json", _scenario(
        "relabel", _chain("multi_year_one_solve"),
        [["unit", "coal_plant", "existing", _pmap({"p2020": 500.0, "p2025": 400.0, "p2030": 400.0, "p2035": 400.0})],
         ["unit", "coal_plant", "lifetime_method", "reinvest_choice"],
         ["unit", "wind_plant", "lifetime_method", "reinvest_choice"]])),
    "rp_sequence": ("tests.json", _scenario(
        "relabel", ["init", "west", "wind", "battery", "5weeks", "invest_solveSequence_5weeks"],
        [["timeset", "rpw", "timeline", "y2020"],
         ["timeset", "rpw", "timeset_duration", _pmap({"t0001": 4.0, "t0009": 4.0}, "time")],
         ["timeset", "rpw", "representative_period_weights", _RP_WEIGHTS],
         ["model", "flexTool", "solves", {"type": "array", "value_type": "str", "index_name": "sequence_index",
                                          "data": ["y2020_5week", "y2025_5week"]}],
         ["solve", "y2020_5week", "period_timeset", _pmap({"p2020": "rpw", "p2025": "rpw"})],
         ["solve", "y2025_5week", "period_timeset", _pmap({"p2025": "rpw", "p2030": "rpw"})],
         ["storage", "battery", "storage_binding_method", "bind_forward_only_blended_weights"],
         ["storage", "battery", "storage_solve_horizon_method", "free"]],
        entities=[["timeset", "rpw"]])),
    "blocks_rolling": ("tests.json", _patch(
        "rolling_intraperiod_blocks",
        [["timeset", "fullYear", "timeset_duration", _pmap({"t0001": 24.0, "t0025": 24.0, "t0049": 24.0}, "time")]])),
    "fan_forward": ("stochastics.json", _scenario(
        "relabel", ["base", "init", "system", "2day"],
        [["storage", "hydro_reservoir", "storage_binding_method", "bind_forward_only"],
         ["storage", "hydro_reservoir", "storage_start_end_method", "fix_nothing"]])),
    "fan_within_solve": ("stochastics.json", _scenario(
        "relabel", ["base", "init", "system", "2day"],
        [["storage", "hydro_reservoir", "storage_binding_method", "bind_within_solve"],
         ["storage", "hydro_reservoir", "storage_start_end_method", "fix_nothing"]])),
    "rp_fan": ("lh2_three_region_rp_invest.json", _rp_fan),
    "split_cycle": ("stochastics.json", _patch("rk_storage_cycle")),
    "split_blocks": ("stochastics.json", _patch("rk_blocks")),
    "no_profile": ("tests.json", _howto_demand_basic),
}


def _relabel(obj, unpadded: bool):
    side = 1 if unpadded else 0
    if isinstance(obj, str):
        if obj in PERIODS:
            return PERIODS[obj][side]
        if obj in FORECASTS:
            return FORECASTS[obj][side]
        m = _STEP.match(obj) if unpadded else None
        return f"t{int(m.group(1)) + STEP_OFFSET}" if m else obj
    if isinstance(obj, list):
        return [_relabel(x, unpadded) for x in obj]
    if isinstance(obj, dict):
        return {k: (v if k in _NOT_LABELS else _relabel(v, unpadded)) for k, v in obj.items()}
    return obj


def _fixture(case: str, unpadded: bool) -> dict:
    """The case's fixture JSON with its override alternative, every label in a parameter value relabelled."""
    file, make = CASES[case]
    data = make(json.loads((FIXTURES / file).read_text(encoding="utf-8")))
    rows = []
    for cls, ent, par, (payload, kind), alt in data["parameter_values"]:
        value = _relabel(json.loads(base64.b64decode(payload)), unpadded)
        rows.append([cls, ent, par, [base64.b64encode(json.dumps(value).encode()).decode(), kind], alt])
    data["parameter_values"] = rows
    return data


def _scenario_of(data: dict) -> str:
    return data["scenarios"][-1][0]


def _run(case: str, unpadded: bool, folder: Path) -> list:
    folder.mkdir(parents=True, exist_ok=True)
    data = _fixture(case, unpadded)
    path = folder / "f.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    built, _steps = scm.run_capturing(scm.build_db(path, folder), _scenario_of(data), folder)
    return built


def _back(name: str) -> str:
    """An unpadded label of an LP row or column -> its padded label."""
    periods = {u: p for p, u in PERIODS.values()}
    forecasts = {u: p for p, u in FORECASTS.values()}
    if name in periods:
        return periods[name]
    if name in forecasts:
        return forecasts[name]
    if re.fullmatch(r"t\d+", name):
        return f"t{int(name[1:]) - STEP_OFFSET:04d}"
    head, sep, tail = name.rpartition("_")
    if sep and tail in forecasts:
        return f"{periods.get(head, head)}_{forecasts[tail]}"
    return name


def _renames(built: list) -> dict[str, str]:
    """Every unpadded label in the captured LPs' row and column names -> its padded label."""
    lps = scm.lp_snapshot()
    names = set()
    for _solve, path, _off in built:
        m = lps.parse_mps(path)
        for n in (*m.rows, *m.cols):
            head, _, rest = n.partition("[")
            names.update(rest.rstrip("]").split(","))
    return {n: _back(n) for n in names if _back(n) != n}


@pytest.mark.parametrize("case", list(CASES))
def test_lp_invariant_under_label_order(tmp_path, case):
    padded = _run(case, False, tmp_path / "padded")
    unpadded = _run(case, True, tmp_path / "unpadded")
    lps = scm.lp_snapshot()
    renames = _renames(unpadded)
    # The unpadded run really carries the unpadded step names (else the comparison is vacuous).
    assert "t9" in renames and "t10" in renames, sorted(renames)[:10]
    assert padded and len(padded) == len(unpadded)
    diffs = {}
    for (solve, pa, off_a), (_solve_b, pb, off_b) in zip(padded, unpadded):
        a = lps.parse_mps(pa)
        b = lps.renamed_model(lps.parse_mps(pb), renames, set())
        msgs = lps.canonical_diff(a, b, 0.0, off_a, off_b)
        if msgs:
            diffs[solve] = msgs
    assert not diffs, diffs


def _outputs(case: str, unpadded: bool, folder: Path) -> Path:
    """The CSV result tables of the case's run (:func:`_run`)."""
    from flextool.process_outputs.write_outputs import write_outputs

    folder.mkdir(parents=True, exist_ok=True)
    data = _fixture(case, unpadded)
    path = folder / "f.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    scenario = _scenario_of(data)
    _built, steps = scm.run_capturing(scm.build_db(path, folder), scenario, folder)
    last = next(reversed(list(steps.values())))
    work = folder / "w"
    write_outputs(scenario_name=scenario, output_location=str(work), subdir=scenario, write_methods=["csv"],
                  solution=last.solution, solve_name=last.solve_name,
                  flex_data=last.flex_data,
                  flex_data_provider=last.flex_data_provider, raw_output_dir=str(work / "output_raw"))
    return work / "output_csv" / scenario


def _cells(path: Path, rename: bool) -> list[list[str]]:
    """The cells of a CSV table, an unpadded label (also one within a cell: a cohort name's ``invest:p2``, the
    summary's ``Created, west, p2, …``) -> its padded label; the summary's first line (the time it was written)
    left out."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if path.name == "summary_solve.csv":
        rows = rows[1:]
    if not rename:
        return rows
    return [[re.sub(r"[^,: ]+", lambda m: _back(m.group()), cell) for cell in row] for row in rows]


#: Wall-clock timings, not results.
_NOT_RESULTS = {"timings.csv"}


@pytest.mark.parametrize("case", ["retire", "rolling", "fan_forward", "no_profile"])
def test_output_tables_invariant_under_label_order(tmp_path, case):
    """Every CSV result table of the unpadded run equals the padded run's, row for row, after renaming.  In the
    ``retire`` case ``coal_plant``'s ``existing`` falls 500 → 400 MW from the first to the second period, so the
    second period has 100 MW of end of life (results.md: total[d] − total[d⁻] = invested − end_of_life −
    economic); before, the unpadded run took "the period before p10" by name and reported none.  In the
    ``no_profile`` case the unpadded run's output processing stopped ("Join on level between two MultiIndex objects
    is ambiguous"): its profile frame (no profile entity) was in time order and its availability frame in text
    order."""
    padded = _outputs(case, False, tmp_path / "padded")
    unpadded = _outputs(case, True, tmp_path / "unpadded")
    if case == "retire":
        with (unpadded / "unit_retirement__d.csv").open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["unit"] == "coal_plant"]
        assert {r["period"]: float(r["end_of_life"]) for r in rows} == {"p2": 0.0, "p10": 100.0, "p15": 0.0,
                                                                       "p20": 0.0}
    files = sorted(p.name for p in padded.glob("*.csv") if p.name not in _NOT_RESULTS)
    assert files == sorted(p.name for p in unpadded.glob("*.csv") if p.name not in _NOT_RESULTS)
    differ = [name for name in files if _cells(padded / name, False) != _cells(unpadded / name, True)]
    assert not differ, f"result tables that depend on how the labels sort: {differ}"
