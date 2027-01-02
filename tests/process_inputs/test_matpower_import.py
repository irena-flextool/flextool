"""MATPOWER (.m) → FlexTool importer on a hand-made two-bus case.

Bus 1 (reference), bus 2 with Pd 100 MW.  Generators:

* gen 1 at bus 1, Pmax 300, piecewise-linear cost (0, 0), (100, 800), (300, 3000): average slope
  3000 / 300 = 10 CUR/MWh;
* gen 2 at bus 2, Pmax 300, polynomial cost 50 P;
* gen 3 at bus 2, Pmax 50, Pmin 5, polynomial cost 60 P.

Branches, both 1-2: A with x 0.1, rateA 60; B with x 0.1, tap ratio 2, rateA 0 (MATPOWER: unlimited).

Hand derivation (MATPOWER's DC model, susceptance 1 / (x · ratio)): b_A = 10, b_B = 5, so f_A = 2 f_B and
gen 1 = f_A + f_B = 1.5 f_A <= 90 (A binds at 60).  Gen 3 >= 5.  Cheapest: gen 1 90, gen 3 5, gen 2 5:
900 + 300 + 250 = 1450 CUR/h, over the 8760 h FlexTool scales the one-hour timeline to: 12 702 000 CUR.
Each importer error gives another optimum: rateA 0 read as 0 MW (no flow on B, so no angle, so no flow on A):
gen 2 95 + gen 3 5 = 5050 CUR/h; the tap ignored (b_B = 10, gen 1 <= 120): 95 · 10 + 5 · 60 = 1250 CUR/h; Pmin
dropped: 900 + 10 · 50 = 1400 CUR/h; the piecewise cost read as price 0: 0 + 250 + 300 = 550 CUR/h; the
parallel branch: the import fails.
"""
from __future__ import annotations

import logging
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

from flextool.input_writer import InputWriteError
from flextool.process_inputs import workbook_import
from flextool.process_inputs.read_matpower import create_flextool_db_from_matpower, read_matpower
from flextool.update_flextool.db_handle import open_database_mapping

CASE = """function mpc = two_bus
mpc.version = '2';
mpc.baseMVA = 100;
%% bus_i type Pd Qd Gs Bs area Vm Va baseKV zone Vmax Vmin
mpc.bus = [
	1	3	0	0	0	0	1	1	0	135	1	1.05	0.95;
	2	1	100	0	0	0	1	1	0	135	1	1.05	0.95;
];
%% bus Pg Qg Qmax Qmin Vg mBase status Pmax Pmin
mpc.gen = [
	1	0	0	0	0	1	100	1	300	0;
	2	0	0	0	0	1	100	1	300	0;
	2	0	0	0	0	1	100	1	50	5;
];
%% type startup shutdown n ...
mpc.gencost = [
	1	0	0	3	0	0	100	800	300	3000;
	2	0	0	3	0	50	0	0	0	0;
	2	0	0	3	0	60	0	0	0	0;
];
%% fbus tbus r x b rateA rateB rateC ratio angle status angmin angmax
mpc.branch = [
	1	2	0	0.1	0	60	60	60	0	0	1	-360	360;
	1	2	0	0.1	0	0	0	0	2	0	1	-360	360;
];
"""


def _case_file(folder: Path, text: str = CASE) -> Path:
    path = folder / "two_bus.m"
    path.write_text(text, encoding="utf-8")
    return path


def _values(url: str, cls: str, param: str) -> dict[tuple[str, ...], object]:
    with open_database_mapping(url) as db:
        return {tuple(pv["entity_byname"]): pv["parsed_value"]
                for pv in db.get_items("parameter_value", entity_class_name=cls, parameter_definition_name=param)}


@pytest.fixture(scope="module")
def imported(tmp_path_factory: pytest.TempPathFactory) -> str:
    folder = tmp_path_factory.mktemp("matpower")
    return create_flextool_db_from_matpower(read_matpower(_case_file(folder)), str(folder / "two_bus.sqlite"))


def test_branches_capacity_reactance_and_names(imported: str) -> None:
    """Parallel branches get their own names; rateA 0 gets the total of Pmax and demand (300 + 300 + 50 + 100 =
    750 MW); the tap ratio multiplies the reactance (0.1 · 2)."""
    assert _values(imported, "connection", "existing") == {("line_1_2",): 60.0, ("line_1_2_2",): 750.0}
    assert _values(imported, "connection", "reactance") == {
        ("line_1_2",): pytest.approx(0.1), ("line_1_2_2",): pytest.approx(0.2)}


def test_generator_price_and_pmin(imported: str) -> None:
    """The piecewise-linear cost of gen 1 is its average slope (10); gen 3's Pmin 5 of Pmax 50 is a 0.1 floor on
    its output; the importer writes no model.version value (the data version is the definition default)."""
    assert _values(imported, "commodity", "price") == {
        ("fuel_gen1",): pytest.approx(10.0), ("fuel_gen2",): 50.0, ("fuel_gen3",): 60.0}
    assert _values(imported, "profile", "profile") == {("gen_3_pmin",): pytest.approx(0.1)}
    assert _values(imported, "unit__node__profile", "profile_method") == {
        ("gen_3", "bus_2", "gen_3_pmin"): "lower_limit"}
    assert _values(imported, "model", "version") == {}


@pytest.mark.solver
def test_two_bus_case_solves_to_the_hand_value(
    imported: str, test_solver_config_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from flextool.engine import run_chain_from_db

    monkeypatch.chdir(tmp_path)
    steps = run_chain_from_db(imported, "dc_opf_test", work_folder=tmp_path,
                              solver_config_dir=test_solver_config_dir, keep_solutions=True)
    (step,) = steps.values()
    assert step.solution.optimal
    assert step.solution.obj == pytest.approx(1450.0 * 8760, rel=1e-9)


def test_the_short_term_limit_is_the_rating_after_an_outage(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """rateB 75 over rateA 60 is a ratio of 1.25.  A rateB below rateA is not imported, with a warning; equal, 0 or beside a rateA of
    0 it says nothing."""
    text = CASE.replace("60	60	60", "60	75	90").replace("0	0	0	2", "0	80	0	2")
    url = create_flextool_db_from_matpower(read_matpower(_case_file(tmp_path, text)), str(tmp_path / "rate_b.sqlite"))
    assert _values(url, "connection", "post_outage_rating_ratio") == {("line_1_2",): pytest.approx(1.25)}
    assert "rateB" not in caplog.text
    low = _case_file(tmp_path, CASE.replace("60	60	60", "60	50	60"))
    with caplog.at_level(logging.WARNING):
        url = create_flextool_db_from_matpower(read_matpower(low), str(tmp_path / "low.sqlite"))
    assert _values(url, "connection", "post_outage_rating_ratio") == {}
    assert "The rateB of line_1_2 is below its rateA" in caplog.text


def test_phase_shift_is_reported(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """FlexTool has no phase shifter: a branch with a shift angle is imported without it, with a warning."""
    shifted = CASE.replace("1	2	0	0.1	0	60	60	60	0	0	1", "1	2	0	0.1	0	60	60	60	0	5	1")
    with caplog.at_level(logging.WARNING, logger="flextool.process_inputs.read_matpower"):
        create_flextool_db_from_matpower(read_matpower(_case_file(tmp_path, shifted)), str(tmp_path / "s.sqlite"))
    assert "phase shift of line_1_2 (5 degrees)" in caplog.text


def test_failed_import_leaves_the_target_as_it_was(tmp_path: Path) -> None:
    """A database refusing part of the case stops the import; the target keeps its content and no staging file is
    left.  The refusal is provoked by a branch to a bus the case does not have (bus 9)."""
    from flextool.process_inputs.read_matpower import MatpowerBranch

    target = tmp_path / "two_bus.sqlite"
    connection = sqlite3.connect(target)
    try:
        connection.execute("CREATE TABLE kept (x)")
        connection.commit()
    finally:
        connection.close()
    before = target.read_bytes()
    case = read_matpower(_case_file(tmp_path))
    case.branches.append(MatpowerBranch(1, 9, 0.0, 0.1, 60.0, 0.0, 1))
    with pytest.raises(InputWriteError) as refused:
        create_flextool_db_from_matpower(case, str(target))
    head, *problems = str(refused.value).splitlines()
    assert head.startswith("two_bus.sqlite was not changed: ") and "bus_<n> is bus n of the case file" in head
    (problem,) = problems
    assert "'line_1_9, bus_1, bus_9': there is no node 'bus_9'" in problem
    assert target.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["two_bus.m", "two_bus.sqlite"]

    missing = tmp_path / "new.sqlite"
    with pytest.raises(InputWriteError):
        create_flextool_db_from_matpower(case, str(missing))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["two_bus.m", "two_bus.sqlite"]


@pytest.mark.parametrize(("old", "new", "said"), [
    ("];\n%% bus Pg", "\t2\t1\t70\t0\t0\t0\t1\t1\t0\t135\t1\t1.05\t0.95;\n];\n%% bus Pg", "more than one row of mpc.bus has the number 2"),
    ("2\t0\t0\t0\t0\t1\t100\t1\t50", "7\t0\t0\t0\t0\t1\t100\t1\t50", "'gen_3, bus_7': there is no node 'bus_7'"),
])
def test_the_command_tells_a_fault_of_the_case_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], old: str, new: str, said: str,
) -> None:
    """A message that names the bus, the line or the generator and the target, no traceback, and no file."""
    from flextool.cli import cmd_read_matpower

    assert old in CASE
    target = tmp_path / "new.sqlite"
    monkeypatch.setattr(sys, "argv", ["flextool-read-matpower", str(_case_file(tmp_path, CASE.replace(old, new))), str(target)])
    with pytest.raises(SystemExit) as ended:
        cmd_read_matpower.main()
    assert ended.value.code == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: new.sqlite was not changed: ") and said in err
    assert [p.name for p in tmp_path.iterdir()] == ["two_bus.m"]


_G3 = "2\t0\t0\t0\t0\t1\t100\t1\t50\t5"
_B1 = "1\t2\t0\t0.1\t0\t60\t60\t60\t0"


@pytest.mark.parametrize(("old", "new", "said"), [
    (_B1, _B1.replace("0.1", "NaN"), "row 1 of mpc.branch (bus 1 to bus 2): x is nan"),
    (_B1, "1\t2\t0\t0.1\t0\t60\tNaN\t60\t0", "row 1 of mpc.branch (bus 1 to bus 2): rateB is nan"),
    (_G3, _G3[:-1] + "NaN", "row 3 of mpc.gen (gen_3 at bus 2): Pmin is nan"),
    (_G3, _G3.replace("50\t5", "Inf\t5"), "row 3 of mpc.gen (gen_3 at bus 2): Pmax is inf"),
    (_G3, _G3.replace("100\t1\t50", "100\tNaN\t50"), "row 3 of mpc.gen: status is nan"),
    (_G3, "2\t0\t0\t0\t0\t1\t100\t1", "row 3 of mpc.gen has 8 columns, and at least 10 are needed"),
    (_G3, _G3[:-1] + "5x", "row 3 of mpc.gen: '5x' is no number"),
    ("2\t1\t100", "2.5\t1\t100", "row 2 of mpc.bus: bus_i is 2.5, which is no whole number"),
    ("2\t0\t0\t3\t0\t50\t0\t0\t0\t0", "2\t0\t0\t3\t0\t50", "row 2 of mpc.gencost has 6 columns, and its n = 3 needs 7"),
    ("3\t0\t50", "3\t0\tNaN", "row 2 of mpc.gencost (gen_2): column 6 is nan"),
])
def test_a_row_that_cannot_be_read_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], old: str, new: str, said: str,
) -> None:
    """The matrix, the row and, where it is known, the column and the element; the target is not made."""
    from flextool.cli import cmd_read_matpower

    assert CASE.count(old) == 1
    monkeypatch.setattr(sys, "argv", ["flextool-read-matpower", str(_case_file(tmp_path, CASE.replace(old, new))), str(tmp_path / "new.sqlite")])
    with pytest.raises(SystemExit) as ended:
        cmd_read_matpower.main()
    assert ended.value.code == 1
    err = capsys.readouterr().err
    assert said in err and err.endswith("new.sqlite was not changed.\n")
    assert [p.name for p in tmp_path.iterdir()] == ["two_bus.m"]


def test_commas_are_spaces_and_what_is_out_of_service_may_lack_its_limits(tmp_path: Path) -> None:
    case = read_matpower(_case_file(tmp_path))
    text = CASE.replace("\t1\t100\t0\t0\t0\t1\t1\t0\t135", ", 1, 100,0 ,0\t0\t1\t1\t0\t135")
    assert text != CASE
    assert read_matpower(_case_file(tmp_path, text)) == case
    off = read_matpower(_case_file(tmp_path, CASE.replace(_G3, "2\t0\t0\t0\t0\t1\t100\t0\tNaN\tNaN")))
    assert [gen.status for gen in off.generators] == [1, 1, 0]


def test_a_target_that_a_program_has_open_gets_the_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows refuses to move a file over one that is open: the case is written into it then.  While the program is writing, the
    target stays as it was, and the message says what to do."""
    def refused(*_paths) -> None:
        raise PermissionError(13, "The process cannot access the file")

    case = read_matpower(_case_file(tmp_path))
    target = tmp_path / "in.sqlite"
    with closing(sqlite3.connect(target)) as new, new:
        new.execute("create table kept (x)")
    before = target.read_bytes()
    monkeypatch.setattr(workbook_import.os, "replace", refused)
    monkeypatch.setattr(workbook_import, "_BUSY_TIMEOUT_S", 0.1)
    # The program begins to write only once the new database is complete.
    put = workbook_import._put_in_place
    with closing(sqlite3.connect(target, isolation_level=None)) as program:
        def while_writing(work: Path, there: Path) -> None:
            program.execute("begin immediate")
            try:
                put(work, there)
            finally:
                program.execute("rollback")

        monkeypatch.setattr(workbook_import, "_put_in_place", while_writing)
        with pytest.raises(RuntimeError, match=r"in\.sqlite could not be replaced .*close the programs.*not changed"):
            create_flextool_db_from_matpower(case, str(target))
        assert target.read_bytes() == before
        monkeypatch.setattr(workbook_import, "_put_in_place", put)
        url = create_flextool_db_from_matpower(case, str(target))
        assert program.execute("select name from scenario").fetchall() == [("dc_opf_test",)]
    assert _values(url, "connection", "existing") == {("line_1_2",): 60.0, ("line_1_2_2",): 750.0}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.sqlite", "two_bus.m"]


def test_alternative_name_of_choice(tmp_path: Path) -> None:
    """``--alternative-name`` other than the template's ``base``: the alternative is created and the scenario uses
    it (before, every value of the case was refused)."""
    url = create_flextool_db_from_matpower(read_matpower(_case_file(tmp_path)), str(tmp_path / "a.sqlite"),
                                           alternative_name="study")
    with open_database_mapping(url) as db:
        ranks = [(sa["alternative_name"], sa["rank"])
                 for sa in db.get_items("scenario_alternative", scenario_name="dc_opf_test")]
        alternatives = {pv["alternative_name"] for pv in db.get_items("parameter_value", entity_class_name="connection")}
    assert ranks == [("study", 1)]
    assert alternatives == {"study"}
