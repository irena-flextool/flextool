"""A model the builder writes is solved by the units, not by the slack, and it can span several periods.

The spec (``_SPEC``): two locations on one ``elec`` grid without connections, 24 hourly steps, a flat demand profile
of +1.0 scaled to 8 760 MWh a year at each node, natural gas at 10 CUR/MWh, an OCGT per node (efficiency 0.5,
invest_cost 1 CUR/kW, the builder's lifetime 20 a and discount rate 0.05).  By hand (docs: nodes.md ``inflow`` /
``annual_flow``, advanced_concepts.md "The discount rate"):

- demand: 8 760 MWh a year at each node = 1 MWh in each hour; the 24 hours are 1/365 of a year;
- fuel: 2 nodes x 8 760 MWh / 0.5 = 35 040 MWh a year x 10 CUR/MWh = 350 400 CUR a year;
- investment: 1 MW per node; annual payment per MW = 1 000 x 0.05 / (1 - 1.05^-20) x 1.05^-1 (paid at the start of
  the year) = 80.2426 / 1.05 = 76.4215 CUR, so 152.843 CUR a year for the two nodes;
- one period of one year: 350 400 + 152.84 = 350 552.84;
- two periods of 5 years (``social_discount_rate`` 0: each period weighs its years): fuel 350 400 x 10 = 3 504 000;
  the capacity built in p2025 (lifetime_method reinvest_choice, 20 years, beyond the 10-year horizon) pays its
  annual payment in each of the 10 years: 152.843 x 10 = 1 528.43; total 3 505 528.43.

Neither model has any node slack: the demand is a demand (a negative inflow) and the fuel node is a commodity node.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from spinedb_api import from_database

from flextool.input_writer import AddAlternative, AddToScenario, SetScenario, SetValue, write_input
from flextool.model_builder.build_model import ModelBuilder, build_model
from flextool.update_flextool.db_handle import open_database_mapping
from tests.db_utils import database_rows, new_db
from tests.engine._unit_db import unitsize, utf8

_SPEC = {
    "profile_lengths": 24,
    "node_locations": {"island": {"number": 2, "distribution": {"min": 50, "mode": 100, "max": 150}}},
    "profiles": {"flat": {"constant": 1.0}},
    "grids": {"elec": {"node_group": "island",
                       "demand": {"source": "flat", "distribution": {"min": 8760, "mode": 8760, "max": 8760}}}},
    "fuels": {"natgas": {"price": 10}},
    "technologies": {"natgas": {"elec": {"ocgt": {
        "conversion_method": "constant_efficiency", "efficiency": 0.5, "invest_cost": 1}}}},
}


def _params(spec: dict) -> dict[tuple[str, str, str], object]:
    result = ModelBuilder(spec, seed=1).build()
    return {(pv[0], pv[1] if isinstance(pv[1], str) else "__".join(pv[1]), pv[2]): pv[3]
            for pv in result["parameter_values"]}


def _slack_total(step) -> float:
    total = 0.0
    for var in ("vq_state_up", "vq_state_down"):
        try:
            frame = step.solution.value(var)
        except (KeyError, ValueError):
            continue
        total += float(frame["value"].abs().sum()) if frame.height else 0.0
    return total


@pytest.mark.solver
@pytest.mark.parametrize(("periods", "objective"), [
    (None, 350_552.84),
    ({"p2025": 5, "p2030": 5}, 3_505_528.43),
])
def test_built_model_solves_without_slack(tmp_path: Path, periods: dict | None, objective: float) -> None:
    from flextool.engine import run_chain_from_db

    spec = dict(_SPEC) if periods is None else {**_SPEC, "periods": periods}
    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    db_path = tmp_path / "built.sqlite"
    new_db(db_path)
    build_model(yaml_path, db_url=f"sqlite:///{db_path}", seed=1)

    steps = run_chain_from_db(f"sqlite:///{db_path}", "generated_scenario", work_folder=tmp_path / "work",
                              keep_solutions=True)
    assert len(steps) == 1, list(steps)
    step = next(iter(steps.values()))
    assert _slack_total(step) == pytest.approx(0.0, abs=1e-6)
    assert step.obj == pytest.approx(objective, abs=0.01)
    # 1 MW of OCGT at each node, built in the first period
    invest = utf8(step.solution.value("v_invest_p"))
    built = {(row["p"], row["d"]): row["value"] * unitsize(step, row["p"]) for row in invest.iter_rows(named=True)
             if abs(row["value"]) > 1e-9}
    assert len(built) == 2 and all(unit.startswith("ocgt_") and d == "p2025" for unit, d in built)
    assert list(built.values()) == pytest.approx([1.0, 1.0], rel=1e-9)


def test_demand_is_a_negative_inflow_whatever_the_profile_sign() -> None:
    """A profile of +0.8 and one of -0.8 both give an inflow of -0.8 in every step (scaled by annual_flow later)."""
    for constant in (0.8, -0.8):
        spec = {**_SPEC, "profiles": {"flat": {"constant": constant}}}
        params = _params(spec)
        inflows = [v for (c, _, p), v in params.items() if c == "node" and p == "inflow"]
        assert len(inflows) == 2
        for inflow in inflows:
            assert np.allclose(np.asarray(inflow.values, dtype=float), -0.8)


def test_a_demand_profile_of_both_signs_is_refused() -> None:
    spec = {**_SPEC, "profiles": {"flat": {"auto_correlate": {
        "pattern_length_average": 4, "distribution": {"min": -0.5, "mode": 0.0, "max": 0.5}}}}}
    with pytest.raises(ValueError, match="both positive and negative"):
        ModelBuilder(spec, seed=1).build()


def test_fuel_node_is_a_commodity_node() -> None:
    assert _params(_SPEC)[("node", "natgas_source", "node_type")] == "commodity"


def test_periods_from_the_spec() -> None:
    """``periods: {p2025: 5, p2030: 5}``: both periods use the timeset, both are invest and realized periods, and
    each represents 5 years; without the key one year of p2025."""
    params = _params({**_SPEC, "periods": {"p2025": 5, "p2030": 5}})
    solve = {p: v for (c, _, p), v in params.items() if c == "solve"}
    assert list(solve["period_timeset"].indexes) == ["p2025", "p2030"]
    assert list(solve["period_timeset"].values) == ["generated_timeset"] * 2
    assert list(solve["invest_periods"].values) == ["p2025", "p2030"]
    assert list(solve["realized_periods"].values) == ["p2025", "p2030"]
    assert list(solve["years_represented"].values) == [5.0, 5.0]
    default = {p: v for (c, _, p), v in _params(_SPEC).items() if c == "solve"}
    assert list(default["years_represented"].indexes) == ["p2025"]
    assert list(default["years_represented"].values) == [1.0]


def test_the_seed_decides_the_random_values(tmp_path: Path) -> None:
    """Two builds with one seed write the same model, and a build with another seed other series and demands."""
    spec = {**_SPEC, "profiles": {"flat": {"auto_correlate": {
        "pattern_length_average": 4, "distribution": {"min": 0.2, "mode": 0.5, "max": 1.0}}}}}
    spec["grids"] = {"elec": {**_SPEC["grids"]["elec"], "demand": {"source": "flat", "distribution": {"min": 5000, "mode": 8760, "max": 12000}}}}
    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    written = []
    for name, seed in (("first", 42), ("again", 42), ("other", 43)):
        build_model(yaml_path, output_path=tmp_path / f"{name}.json", seed=seed)
        written.append(json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))["parameter_values"])
    first, again, other = ({(cls, str(entity), name): value for cls, entity, name, value, *_ in rows} for rows in written)
    assert first == again
    assert {name for (_cls, _entity, name), value in first.items() if other.get((_cls, _entity, name)) != value} >= {"inflow", "annual_flow"}


@pytest.mark.parametrize("periods", [{}, {"p2025": 0}, {"p2025": "five"}, ["p2025"]])
def test_periods_must_name_positive_years(periods) -> None:
    with pytest.raises(ValueError, match="(?i)period"):
        ModelBuilder({**_SPEC, "periods": periods}, seed=1).build()


def test_a_second_build_into_the_same_database_replaces_the_values(tmp_path: Path) -> None:
    """Two periods with 24 steps, then one period with 12 steps into the same database: no period and no step of
    the first build stays in the values of the second, which are those of a build into a new database."""
    def build(url: str, **changes) -> dict[tuple, tuple]:
        yaml_path = tmp_path / "spec.yaml"
        yaml_path.write_text(yaml.safe_dump({**_SPEC, **changes}), encoding="utf-8")
        build_model(yaml_path, db_url=url, seed=1)
        with open_database_mapping(url) as db:
            return {(v["entity_class_name"], v["entity_byname"], v["parameter_definition_name"], v["alternative_name"]):
                    (v["value"], v["type"]) for v in db.find_parameter_values()}

    second = {"periods": {"p2030": 5}, "profile_lengths": 12}
    url = new_db(tmp_path / "twice.sqlite")
    build(url, periods={"p2025": 5, "p2030": 5})
    twice = build(url, **second)
    once = build(new_db(tmp_path / "once.sqlite"), **second)
    assert twice == once
    solve = {key[2]: from_database(*value) for key, value in twice.items() if key[0] == "solve"}
    assert list(solve["period_timeset"].indexes) == list(solve["years_represented"].indexes) == ["p2030"]
    assert list(solve["invest_periods"].values) == list(solve["realized_periods"].values) == ["p2030"]
    (steps,) = [from_database(*value) for key, value in twice.items() if key[2] == "timestep_duration"]
    assert len(steps.indexes) == 12


def test_a_second_build_leaves_what_a_user_added(tmp_path: Path) -> None:
    """An alternative on top of the generated scenario stays there with its value (until now the second build was refused), and
    the activity that the builder sets is set again.  A description that the user changed stays."""
    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.safe_dump(_SPEC), encoding="utf-8")
    path = tmp_path / "built.sqlite"
    url = new_db(path)
    build_model(yaml_path, db_url=url, seed=1)
    built = database_rows(path)
    write_input(url, [AddAlternative("mine"), AddToScenario("generated_scenario", "mine"),
                      SetValue("commodity", ("natgas",), "price", "mine", 12.0), AddAlternative("generated", "my notes"),
                      SetScenario("generated_scenario", ("generated", "mine"), "my scenario")], "a study")
    changed = database_rows(path)
    build_model(yaml_path, db_url=url, seed=1)
    again = database_rows(path)
    assert again == changed
    assert again["scenarios"] == {"generated_scenario": ("my scenario", ("generated", "mine"))}
    assert again["alternatives"]["generated"] == "my notes"
    assert again["values"].pop(("commodity", ("natgas",), "price", "mine")) == ("float", b"12.0")
    assert again["values"] == built["values"]


def test_the_values_of_the_json_file(tmp_path: Path) -> None:
    """The stored form of Spine, which imports the file: by hand, in base64."""
    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.safe_dump({**_SPEC, "periods": {"p2030": 5}}), encoding="utf-8")
    build_model(yaml_path, output_path=tmp_path / "model.json", seed=1)
    rows = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))["parameter_values"]
    stored = {(cls, name): (base64.b64decode(text).decode(), type_) for cls, _entity, name, (text, type_), _alternative in rows}
    assert stored["commodity", "price"] == ("10", "float")
    assert stored["solve", "solve_mode"] == ('"single_solve"', "str")
    assert stored["solve", "invest_periods"] == ('{"value_type": "str", "data": ["p2030"]}', "array")
    assert stored["solve", "years_represented"] == (
        '{"index_type": "str", "rank": 1, "data": [["p2030", 5.0]], "index_name": "period"}', "map")


def test_the_command_tells_what_does_not_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    spec = {**_SPEC, "technologies": {"natgas": {"elec": {"ocgt": {"conversion_method": "constant"}}}}}
    yaml_path = tmp_path / "spec.yaml"
    yaml_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    path = tmp_path / "built.sqlite"
    url = new_db(path)
    before = path.read_bytes()
    monkeypatch.setattr(sys, "argv", ["build_model", str(yaml_path), "--db", url])
    with pytest.raises(SystemExit) as ended:
        sys.modules[ModelBuilder.__module__].main()
    assert ended.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: built.sqlite was not changed: 2 of the changes do not fit it.")
    assert "'constant' is not in the list of conversion_method" in err
    assert path.read_bytes() == before
