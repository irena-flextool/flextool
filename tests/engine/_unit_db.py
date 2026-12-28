"""Shared helpers for the unit-floor / input-share / reserve tests.

Every database is ``tests/fixtures/tests.json`` plus one override
alternative appended to a base alternative chain, built under the pytest
tmp dir and migrated (never a checked-in ``.sqlite``).
"""
from __future__ import annotations

import base64
import collections
import contextlib
import json
import weakref
from pathlib import Path

import polars as pl
import pytest

from tests._support.result_files import FolderWithoutResults, result_files
from tests.db_utils import b64, new_db

FLEXTOOL_ROOT = Path(__file__).resolve().parents[2]
BASE_FIXTURE_JSON = FLEXTOOL_ROOT / "tests" / "fixtures" / "tests.json"

CHP = "coal_chp"            # indirect: coal_market -> west + heat, 1000 MW, eff 0.9
PLANT = "coal_plant"        # direct:   coal_market -> west, 500 MW, eff 0.4
COAL = "coal_market"
GAS = "gas_market"
CHP_CHAIN = ["init", "west", "coal_chp", "heat"]
PLANT_CHAIN = ["init", "west", "coal"]
GAS_ENTITIES = [
    ["commodity", "gas", None],
    ["node", GAS, None],
    ["commodity__node", ["gas", GAS], None],
    ["unit__inputNode", [CHP, GAS], None],
]


#: The "parameter" of an override row ``[class, entity, ENTITY_ACTIVE, bool]`` that sets the entity's activity in the
#: override alternative (an ``entity_alternative`` row), e.g. :func:`no_ratio_constraint`.
ENTITY_ACTIVE = "entity_alternative.active"


def inactive(entity_class: str, entity) -> list:
    """The override row that makes *entity* inactive in the override alternative."""
    return [entity_class, entity, ENTITY_ACTIVE, False]


def append_override_rows(data: dict, alt: str, values: list) -> None:
    """Append the override *values* ``[class, entity, parameter, packed value]`` to the Spine import data *data* in
    alternative *alt*; an :data:`ENTITY_ACTIVE` row becomes the entity's ``entity_alternative`` row there."""
    for cls, ent, param, val in values:
        if param == ENTITY_ACTIVE:
            data["entity_alternatives"].append([cls, [ent] if isinstance(ent, str) else list(ent), alt, val])
        else:
            data["parameter_values"].append([cls, ent, param, val, alt])


TIMESTEPS = [f"t{i:04d}" for i in range(1, 73)]


def time_map(values: dict[str, float], default: float) -> list:
    """A ``time`` map over the fixture's timesteps (``default`` where
    absent)."""
    return b64({"index_type": "str", "index_name": "time",
                "data": [[t, values.get(t, default)] for t in TIMESTEPS]},
               "map")


def add_override_alternative(data: dict, alt: str, values: list, base_chain: list[str],
                             entities: list | None = None) -> str:
    """Append the override alternative ``alt`` to the Spine import data
    ``data`` (changed in place; no files): the alternative, ``entities``
    (new ``node`` / ``storage`` / ``unit`` / ``connection`` entities active in ``alt``),
    the parameter ``values`` ``[class, entity, parameter, packed value]`` in
    ``alt`` (:func:`append_override_rows`: an :data:`ENTITY_ACTIVE` row sets
    an entity's activity), and the scenario ``<alt>_test`` = ``base_chain`` +
    ``alt``.  Returns the scenario name."""
    data["alternatives"].append([alt, ""])
    for ent in entities or []:
        data["entities"].append(ent)
        if ent[0] in ("node", "storage", "unit", "connection"):
            data["entity_alternatives"].append([ent[0], [ent[1]], alt, True])
    append_override_rows(data, alt, values)
    scenario = f"{alt}_test"
    chain = list(base_chain) + [alt]
    data["scenarios"].append([scenario, False, ""])
    for a, before in zip(chain, chain[1:] + [None]):
        data["scenario_alternatives"].append([scenario, a, before])
    return scenario


def make_db(tmp_path_factory: pytest.TempPathFactory, *, alt: str,
            values: list, base_chain: list[str],
            entities: list | None = None,
            fixture_json: Path = BASE_FIXTURE_JSON, mutate=None) -> tuple[str, str]:
    """``fixture_json`` (default ``tests.json``), changed in place by *mutate* (a callable on the packed data) when
    given, + override alternative ``alt`` appended to ``base_chain`` (:func:`add_override_alternative`);
    returns ``(url, scenario)``."""
    path = tmp_path_factory.mktemp(f"{alt}_db") / f"{alt}.sqlite"
    if mutate is None:
        rows: dict = collections.defaultdict(list)
        scenario = add_override_alternative(rows, alt, values, base_chain, entities)
        return new_db(path, Path(fixture_json), **rows), scenario
    data = json.loads(Path(fixture_json).read_text(encoding="utf-8"))
    mutate(data)
    scenario = add_override_alternative(data, alt, values, base_chain, entities)
    return new_db(path, data), scenario


def run(tmp_path_factory, url: str, scenario: str) -> dict:
    """The solved steps of *scenario*, for tests of the solution in memory: the run writes no result files
    (``tests/_support/result_files.py``).  :class:`RunCache` gives the work folder too."""
    from flextool.engine import run_chain_from_db

    with result_files(False):
        steps = run_chain_from_db(
            url, scenario, work_folder=tmp_path_factory.mktemp(f"{scenario}_w"),
            keep_solutions=True)
    assert steps, "run_chain_from_db produced no orchestration steps"
    for step in steps.values():
        assert step.solution is not None, "solve produced no solution"
    return steps


class RunCache:
    """One cascade per distinct model within a test module.

    Tests of one module that solve the same model share its run: the key is the fixture JSON, the base chain, the
    override values and entities and the run options, not the override alternative's name (it only names the
    scenario).  A run made while a test patches the engine (``monkeypatch`` on the build, the scaling, ...) must not
    go through the cache.  Callers only read the cached steps and work folder (copy the folder before writing into
    it).  Hold one per module, ``_RUNS = RunCache()``: ``tests/conftest.py`` frees the runs of every cache when a
    module ends, so the cache never crosses modules (``--dist loadfile`` keeps a module on one worker).
    """

    _all: "weakref.WeakSet[RunCache]" = weakref.WeakSet()

    def __init__(self) -> None:
        self._runs: dict[tuple[str, bool], tuple[dict, Path, str]] = {}
        self._all.add(self)

    def get(self, tmp_path_factory: pytest.TempPathFactory, *, alt: str, values: list, base_chain: list[str],
            entities: list | None = None, fixture_json: Path = BASE_FIXTURE_JSON, results: bool = False,
            **run_kwargs) -> tuple[dict, Path | FolderWithoutResults, str]:
        """``(steps, work_folder, scenario)`` of the model, solved on first use (``keep_solutions=True``).

        *results*: the test reads the result files (``work_folder / "output_raw"``, :func:`write_run_outputs`).
        Without it they are not written, and the folder raises when they are read
        (``tests/_support/result_files.py``)."""
        from flextool.engine import run_chain_from_db

        model = json.dumps([str(fixture_json), list(base_chain), values, entities, sorted(run_kwargs.items())],
                           default=str)
        key = (model, results or (model, True) in self._runs)       # a run with its files serves both
        if key not in self._runs:
            url, scen = make_db(tmp_path_factory, alt=alt, values=values, base_chain=base_chain,
                                entities=entities, fixture_json=fixture_json)
            wf = tmp_path_factory.mktemp(f"{alt}_w")
            with result_files(results):
                steps = run_chain_from_db(url, scen, work_folder=wf, keep_solutions=True, **run_kwargs)
            self._runs[key] = (steps, wf, scen)
        steps, wf, scen = self._runs[key]
        return steps, wf if results else FolderWithoutResults(wf, "RunCache.get(..., results=True)"), scen

    def clear(self) -> None:
        self._runs.clear()

    @classmethod
    def free_all(cls) -> None:
        for cache in cls._all:
            cache.clear()


def write_run_outputs(steps: dict, work_folder: Path, scenario: str, out: Path, *,
                      write_methods=("parquet",), results_db_url: str | None = None) -> Path:
    """Write the outputs of a cached run (:class:`RunCache`) with the default output settings into *out* (the
    cached work folder is only read); returns the scenario's parquet folder."""
    import os

    from flextool.engine.preprocess._flex_data_provider import FlexDataProvider
    from flextool.process_outputs.write_outputs import write_outputs

    last = list(steps.values())[-1]
    cwd = os.getcwd()
    try:
        os.chdir(out)
        write_outputs(scenario_name=scenario, output_location=str(out), subdir=scenario,
                      output_config_path=str(FLEXTOOL_ROOT / "flextool" / "schemas" / "default_plots.yaml"),
                      write_methods=list(write_methods), fallback_output_location=str(out),
                      raw_output_dir=str(work_folder / "output_raw"), solution=last.solution,
                      solve_name=last.solve_name, flex_data_provider=last.flex_data_provider or FlexDataProvider(),
                      flex_data=last.flex_data,
                      results_db_url=results_db_url)
    finally:
        os.chdir(cwd)
    return next(out.rglob("output_parquet")) / scenario


#: Name suffix of the realization solve the engine adds after a stochastic solve with a ``realized: yes``
#: designation (``solve._orchestration._guards._spawn_realized_dispatch_siblings``); its rolls are ``<name>_roll_<k>``.
def add_linear_twin(data: dict, mw: float, units: tuple[str, ...]) -> None:
    """Adds to ``rolling_separate_dispatch.json`` (*data*, packed, in place) a node ``town`` with a constant demand of *mw* and the
    twins ``<name>_linear`` of *units* (``wind_plant``, ``coal_plant``, ``gas_plant``): the values they have in *data*, but
    ``linear`` units online, and not in ``fix_in_uc``.  So a case of linear units stands beside the one of the fixture's integer units."""
    fuel = {"coal_plant": "coal_market", "gas_plant": "gas_market"}
    twin = {unit: f"{unit.removesuffix('_plant')}_linear" for unit in units}
    data["entities"].append(["node", "town", None])
    rows = [["unit", twin[r[1]], r[2], b64("linear", "str") if r[2] == "startup_method" else r[3], r[4]]
            for r in data["parameter_values"] if r[0] == "unit" and r[1] in twin]
    for unit, name in twin.items():
        data["entities"] += [["unit", name, None], ["unit__outputNode", [name, "town"], None]]
        if unit in fuel:
            data["entities"].append(["unit__inputNode", [name, fuel[unit]], None])
        else:
            data["entities"] += [["unit__node__profile", [name, "town", "wind"], None], ["group__unit", ["add_stochastics", name], None]]
            rows.append(["unit__node__profile", [name, "town", "wind"], "profile_method", b64("upper_limit", "str"), "system"])
    data["entity_alternatives"] += [["node", ["town"], "system", True], *(["unit", [name], "system", True] for name in twin.values())]
    rows += [["node", "town", k, v, "system"] for k, v in (("node_type", b64("balance", "str")), ("inflow", b64(-mw, "float")),
                                                           ("penalty_up", b64(5000.0, "float")), ("penalty_down", b64(0.0, "float")))]
    data["parameter_values"] += rows


REALIZATION_SUFFIX = "__realized_dispatch"


def as_single_within_solve(data: dict, solve: str, mode: str = "single_solve") -> None:
    """The packed fixture *data* with the market design *solve* (the form data version 88 gives a ``separate_dispatch``
    solve) made a plain *mode* solve with ``dispatch_realization_method`` ``within_solve`` again: its
    ``market_stages`` are dropped, its ``market_design`` rows get *mode*, and each alternative of them gets the
    method (the stages stay in the data, unused)."""
    rows = [r for r in data["parameter_values"] if not (r[0] == "solve" and r[1] == solve
                                                         and r[2] in ("market_stages", "dispatch_realization_method"))]
    design = [r for r in rows if r[0] == "solve" and r[1] == solve and r[2] == "solve_mode"
              and json.loads(base64.b64decode(r[3][0])) == "market_design"]
    assert design, f"{solve} is no market design"
    for r in design:
        r[3] = b64(mode, "str")
        rows.append(["solve", solve, "dispatch_realization_method", b64("within_solve", "str"), r[4]])
    data["parameter_values"] = rows


def as_market_design(data: dict, solve: str, group: str = "fix_in_uc", members: tuple = (),
                     dispatch_periods: "tuple[str, ...] | None" = None) -> tuple[str, str]:
    """The packed spec *data* with *solve* made the two-stage market design that data version 88 makes of a
    ``separate_dispatch`` solve (``update_flextool.db_migration.v88_separate_dispatch``): the stages ``<solve>_uc``
    and ``<solve>_dispatch`` copy every value of *solve* (``dispatch_realization_method`` ``within_solve``), the uc
    stage fixes ``online`` of the group *group* (made, with the ``group__unit`` *members*), and *solve* gets
    ``solve_mode`` ``market_design`` and ``market_stages`` in the alternative of its ``solve_mode`` (else of its
    first value).  With *dispatch_periods* the realization stage's ``period_timeset`` keeps only those periods (the
    upgrade does so for a single solve that realizes fewer periods than it has).  Returns the stage names."""
    pv = data["parameter_values"]
    own = [r for r in pv if r[0] == "solve" and r[1] == solve and r[2] != "dispatch_realization_method"]
    mode = next((r for r in own if r[2] == "solve_mode"), None)
    alt = (mode or own[0])[4]
    stages = (f"{solve}_uc", f"{solve}_dispatch")
    data["entities"] += [["solve", st, None] for st in stages]
    if not any(e[:2] == ["group", group] for e in data["entities"]):
        data["entities"].append(["group", group, None])
    data["entities"] += [["group__unit", [group, m], None] for m in members]
    rows = [r for r in pv if not (r[0] == "solve" and r[1] == solve
                                  and r[2] in ("dispatch_realization_method", "solve_mode"))]
    for st in stages:
        for r in own:
            value = r[3]
            if st == stages[1] and dispatch_periods is not None and r[2] == "period_timeset":
                m = json.loads(base64.b64decode(value[0]))
                value = b64({**m, "data": [row for row in m["data"] if row[0] in dispatch_periods]}, "map")
            rows.append(["solve", st, r[2], value, r[4]])
        rows.append(["solve", st, "dispatch_realization_method", b64("within_solve", "str"), alt])
    rows += [["solve", solve, "solve_mode", b64("market_design", "str"), alt],
             ["solve", solve, "market_stages", b64({"value_type": "str", "data": list(stages)}, "array"), alt],
             ["solve", stages[0], "fixes",
              b64({"index_type": "str", "index_name": "decision_type", "data": [["online", group]]}, "map"), alt]]
    data["parameter_values"] = rows
    return stages


def is_realization(name: str) -> bool:
    """True for a step of an engine-added realization solve (or one of its rolls)."""
    return REALIZATION_SUFFIX in name


# What a rolling roll continues from: the realized end's storage level, units online, their history and the last
# flow (``solve._realized_timeline.RealizedEnd``), and the handoff's recorded start levels of the closures.
_ROLL_END_FIELDS = ("roll_end_state", "roll_end_online", "online_history", "roll_end_flow")
_ROLL_CARRY_FIELDS = ("cycle_start_state", "scope_start_state")


def record_roll_carry(monkeypatch) -> dict:
    """Record the handoff and the realized end of every sub-solve of the next run, in solve order (the rolls of a
    solve share its name), for :func:`replay_roll_carry`."""
    from flextool.engine.preprocess import flex_data
    from flextool.engine.preprocess.flex_data import _realized_end

    seen: dict = {"handoff": [], "end": []}

    def recorder(original, kind):
        def recording(sol, work_folder, solve_name, *args, **kwargs):
            result = original(sol, work_folder, solve_name, *args, **kwargs)
            seen[kind].append((solve_name, result))
            return result
        recording.__wrapped__ = original
        return recording

    monkeypatch.setattr(flex_data, "build_handoff_from_solution",
                        recorder(flex_data.build_handoff_from_solution, "handoff"))
    monkeypatch.setattr(_realized_end, "realized_end", recorder(_realized_end.realized_end, "end"))
    return seen


def replay_roll_carry(monkeypatch, seen: dict) -> None:
    """Make every sub-solve of the next run hand on the carry that the same sub-solve of the recorded run
    (:func:`record_roll_carry`, same solves in the same order) handed on, instead of its own.  Two models with the
    same optimum per roll can realise different levels at a roll end when that level is not unique (a degenerate
    optimum), and a rolling solve continues each roll from it, so their rolling totals can differ; replayed, each
    roll of both starts from the same carry and the rolls compare one to one."""
    from flextool.engine.preprocess import flex_data
    from flextool.engine.preprocess.flex_data import _realized_end

    assert seen["handoff"] and seen["end"], "nothing recorded: the run was not solved under record_roll_carry"

    def replayer(original, recorded, fields):
        original = getattr(original, "__wrapped__", original)
        recorded = list(recorded)

        def replaying(sol, work_folder, solve_name, *args, **kwargs):
            result = original(sol, work_folder, solve_name, *args, **kwargs)
            name, source = recorded.pop(0)
            assert name == solve_name, (name, solve_name)
            for field in fields:
                setattr(result, field, getattr(source, field))
            return result
        return replaying

    monkeypatch.setattr(flex_data, "build_handoff_from_solution",
                        replayer(flex_data.build_handoff_from_solution, seen["handoff"], _ROLL_CARRY_FIELDS))
    monkeypatch.setattr(_realized_end, "realized_end",
                        replayer(_realized_end.realized_end, seen["end"], _ROLL_END_FIELDS))


def without_realization(steps: dict) -> dict:
    """*steps* without the engine-added realization solves: the stochastic (or deterministic) solves only."""
    return {k: s for k, s in steps.items() if not is_realization(k)}


def last_stochastic(steps: dict):
    """The last step that is not an engine-added realization solve (the stochastic solve of a single run)."""
    return list(without_realization(steps).values())[-1]


def solve(tmp_path_factory, *, alt: str, values: list, base_chain: list[str],
          entities: list | None = None):
    url, scen = make_db(tmp_path_factory, alt=alt, values=values,
                        base_chain=base_chain, entities=entities)
    return list(run(tmp_path_factory, url, scen).values())[-1]


def utf8(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col(c).cast(pl.Utf8) for c in df.columns
                           if c not in ("value",))


def unitsize(step, unit: str) -> float:
    return float(utf8(step.flex_data.p_unitsize.frame)
                 .filter(pl.col("p") == unit)["value"][0])


def flow(step, unit: str, source: str, sink: str) -> pl.Series:
    """Flow in MW (v_flow × unitsize), ordered by (d, t)."""
    rows = (utf8(step.solution.value("v_flow"))
            .filter((pl.col("p") == unit) & (pl.col("source") == source)
                    & (pl.col("sink") == sink))
            .sort("d", "t"))
    assert rows.height > 0, f"no v_flow rows for {unit} {source}->{sink}"
    return rows["value"] * unitsize(step, unit)


def online(step, unit: str, kind: str = "linear") -> pl.Series:
    """Online capacity in MW, ordered by (d, t)."""
    rows = (utf8(step.solution.value(f"v_online_{kind}"))
            .filter(pl.col("p") == unit).sort("d", "t"))
    assert rows.height > 0, f"no v_online_{kind} rows for {unit}"
    return rows["value"] * unitsize(step, unit)


def reserve(step, unit: str, r: str, node: str) -> pl.Series:
    """Reserve in MW at ``node`` (v_reserve × unitsize), ordered by (d, t)."""
    rows = (utf8(step.solution.value("v_reserve"))
            .filter((pl.col("p") == unit) & (pl.col("r") == r)
                    & (pl.col("n") == node))
            .sort("d", "t"))
    assert rows.height > 0, f"no v_reserve rows for {unit} {r} {node}"
    return rows["value"] * unitsize(step, unit)


def demand(node: str, mw: float) -> list:
    return ["node", node, "inflow", b64(-mw, "float")]


def no_ratio_constraint() -> list:
    """The ratio-fixing user constraint of coal_chp, inactive in the override alternative."""
    return [inactive("constraint", "coal_chp_fix")]


def gas(price: float) -> list:
    return [["node", GAS, "node_type", b64("commodity", "str")],
            ["commodity", "gas", "price", b64(price, "float")]]


def uc(unit: str, min_load: float, method: str = "linear") -> list:
    return [["unit", unit, "startup_method", b64(method, "str")],
            ["unit", unit, "min_load", b64(min_load, "float")]]


@contextlib.contextmanager
def axis_vocabulary(fd):
    """The run's axis vocabulary live for the duration (``fd._axis_enums``; None in Utf8 mode).

    In axis-Enum mode (``FLEXTOOL_AXIS_ENUMS=1``) the model builders and the region split read the axis vocabulary
    from the live context (``set_global_axis_enums``), which ``run_chain_from_db`` resets when the run ends; a test
    that rebuilds or splits a run's FlexData afterwards sets it as the run does.  A FlexData without the attribute
    (a Benders region's, from ``_region_filter.split``) is built under its parent's vocabulary, as the Benders
    solve builds it: the live one is left as it is."""
    from flextool.engine.input._axis_enums import reset_global_axis_enums, set_global_axis_enums

    if not hasattr(fd, "_axis_enums"):
        yield
        return
    token = set_global_axis_enums(fd._axis_enums)
    try:
        yield
    finally:
        reset_global_axis_enums(token)


def build(fd):
    """Build (do not solve) the LP for ``fd``, with the run's axis vocabulary (:func:`axis_vocabulary`)."""
    from polar_high import Problem

    from flextool.engine import build_flextool

    pb = Problem()
    with axis_vocabulary(fd):
        build_flextool(pb, fd)
    return pb


def cstr_over(pb, name: str) -> pl.DataFrame | None:
    """The ``over`` frame (Utf8) of the constraint family ``name``."""
    recs = [r for r in pb.cstrs_named(name) if r.name == name]
    if not recs:
        return None
    return utf8(recs[0].over)


def output_frames(work_folder: Path, solve_name: str, *, prefixes=("v_", "vq_")) -> dict[str, pl.DataFrame]:
    """The ``output_raw/<name>__<solve_name>.parquet`` frames whose name starts with one of
    ``prefixes`` (default: the primal variable outputs), keyed by ``<name>``.  Duals
    (``v_dual_*``) are left out: they are not unique at a degenerate optimum."""
    out = {}
    for f in sorted((Path(work_folder) / "output_raw").glob(f"*__{solve_name}.parquet")):
        name = f.name[: -len(f"__{solve_name}.parquet")]
        if name.startswith(tuple(prefixes)) and not name.startswith("v_dual_"):
            out[name] = pl.read_parquet(f)
    return out


def assert_outputs_equal(wf_a: Path, wf_b: Path, solve_name: str, *,
                         rel_tol: float = 1e-9, abs_tol: float = 1e-6) -> None:
    """The written primal outputs of ``solve_name`` agree between two work folders: same files,
    same labels, values within ``rel_tol`` / ``abs_tol``."""
    from polars.testing import assert_frame_equal

    a, b = output_frames(wf_a, solve_name), output_frames(wf_b, solve_name)
    assert a, f"{solve_name}: no primal outputs written in {wf_a}"
    assert sorted(a) == sorted(b), f"{solve_name}: output files differ: {sorted(a)} vs {sorted(b)}"
    for name in a:
        fa, fb = a[name], b[name]
        keys = [c for c in fa.columns if not fa.schema[c].is_numeric()]
        try:
            assert_frame_equal(fa.sort(keys), fb.sort(keys), check_exact=False, rel_tol=rel_tol, abs_tol=abs_tol,
                               check_column_order=False)
        except AssertionError as exc:
            raise AssertionError(f"{solve_name}: output {name} differs: {exc}") from None


def beside_coal_plant(units) -> tuple[list, list]:
    """The entities and values of further units like coal_plant (from coal_market to west, efficiency 0.4), so that the cases
    of a test on the data of one unit stand in one model; coal_plant itself, the fixture's, may be one of *units*."""
    ents, vals = [], []
    for u in units:
        if u != PLANT:
            ents += [["unit", u, None], ["unit__inputNode", [u, "coal_market"], None], ["unit__outputNode", [u, "west"], None]]
            vals.append(["unit", u, "efficiency", b64(0.4, "float")])
    return ents, vals


#: The ``fullYear_roll`` scenario of tests.json: dispatch_fullYear_roll, 8-h horizon / 4-h jump over the 72-h
#: fullYear timeset of four periods (72 rolls).
FULLYEAR_ROLL_CHAIN = ["init", "west", "battery", "wind", "fullYear", "dispatch_fullYear_roll"]
#: The same with coal_plant.
COAL_ROLL_CHAIN = ["init", "west", "coal", "battery", "wind", "fullYear", "dispatch_fullYear_roll"]


def fullyear_roll_first_hours(hours: float) -> list:
    """Override values that cut ``fullYear_roll`` to the first ``hours`` hours of p2020 (``hours / 4`` same-level
    rolls of 8 h / 4 h, the same solve, timeline and units)."""
    return [["solve", "dispatch_fullYear_roll", "period_timeset",
             b64({"index_type": "str", "index_name": "period", "data": [["p2020", "fullYear"]]}, "map")],
            ["solve", "dispatch_fullYear_roll", "realized_periods",
             b64({"value_type": "str", "data": ["p2020"]}, "array")],
            ["solve", "dispatch_fullYear_roll", "rolling_duration", b64(float(hours), "float")]]


#: Override values: ``dispatch_fullYear_roll`` in rolls of a day that look 12 h further, three for the 72 h of a period.
FULLYEAR_DAY_ROLLS = [["solve", "dispatch_fullYear_roll", "rolling_solve_jump", b64(24.0, "float")],
                      ["solve", "dispatch_fullYear_roll", "rolling_solve_horizon", b64(36.0, "float")]]


def fullyear_first_periods(n: int, solves: tuple[str, ...] = ("invest_24h", "storage_fullYear_6h",
                                                              "dispatch_fullYear_roll")) -> list:
    """Override values that cut the full-year *solves* of ``tests.json`` (nested: invest ⊃ storage ⊃ dispatch, or the
    dispatch alone) to the first *n* of their four periods p2020 … p2035 (72 h each)."""
    periods = ["p2020", "p2025", "p2030", "p2035"][:n]

    def per_period(value) -> list:
        return b64({"index_type": "str", "index_name": "period", "data": [[p, value] for p in periods]}, "map")

    of_solve = {"invest_24h": ("fullYear_24h", ("invest_periods", "realized_invest_periods")),
                "storage_fullYear_6h": ("fullYear_6h", ("plans_to_lower_solve_periods",)),
                "dispatch_fullYear_roll": ("fullYear", ("realized_periods",))}
    rows = []
    for solve in solves:
        timeset, lists = of_solve[solve]
        rows += [["solve", solve, "period_timeset", per_period(timeset)],
                 ["solve", solve, "years_represented", per_period(5.0)],
                 *(["solve", solve, name, b64({"value_type": "str", "index_name": "period", "data": periods}, "array")]
                   for name in lists)]
    return rows
