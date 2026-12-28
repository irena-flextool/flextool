"""The one file of a run's raw results (``flextool/process_outputs/roll_store.py``): what is read back over the solves, a file
that is cut off, two runs in one folder, and the per-roll files.  The expected values are written by hand."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from flextool.lean_parquet import read_lean_parquet
from flextool.process_outputs import roll_store
from flextool.process_outputs.persist_realized_slice import over_all_solves
from flextool.process_outputs.roll_store import STORE_FILE, RollStore, RollStoreError, StoredRolls

#: Two names that a parser of text would stumble over.
A, B = "A, 'old'", 'B"'


def _rows(solve: str, *times: str) -> pd.MultiIndex:
    return pd.MultiIndex.from_tuples([(solve, "p", t) for t in times], names=["solve", "period", "time"])


def _frame(rows: pd.MultiIndex, columns: dict) -> pd.DataFrame:
    return pd.DataFrame(columns, index=rows, columns=pd.Index(list(columns), name="process"), dtype=float)


def _two_rolls(folder, *, files: bool = False) -> RollStore:
    """Roll r1 realizes (p, t1), (p, t2) and has the column A = 2, 0; roll r2 realizes (p, t3) and has A = 5, B = 7."""
    store = RollStore(folder, files=files)
    for solve, times, columns in (("r1", ("t1", "t2"), {A: [2.0, 0.0]}), ("r2", ("t3",), {A: [5.0], B: [7.0]})):
        block, rows = store.begin(solve), _rows(solve, *times)
        block.variable("v_x", _frame(rows, columns))
        block.variable("v_price", _frame(rows, columns))
        block.slice("cost", _frame(rows, columns))
        block.slice("empty_columns", _frame(rows, {}))
        block.slice("hours", pd.Series([1.0] * len(rows), index=rows, name="value"))
        block.slice("dt", rows)
        block.report("fees", pl.DataFrame({"solve": [solve], "entity": [None], "tier": [len(times)], "cost": [None],
                                           "kept": [True]},
                                          schema={"solve": pl.String, "entity": pl.String, "tier": pl.Int32,
                                                  "cost": pl.Float64, "kept": pl.Boolean}))
        store.append(block)
    return store


@pytest.fixture(autouse=True)
def _as_an_ordinary_run(monkeypatch) -> None:
    monkeypatch.setattr(roll_store, "FILES_IN_EVERY_RUN", False)


def test_a_column_that_a_roll_lacks_is_zero_in_a_variable_and_empty_in_a_parameter(tmp_path) -> None:
    _two_rolls(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [STORE_FILE]
    rolls = StoredRolls(tmp_path)
    assert rolls.solves == ["r1", "r2"]
    rows = [("r1", "p", "t1"), ("r1", "p", "t2"), ("r2", "p", "t3")]
    variable, parameter = rolls.table("v_x"), rolls.table("cost")
    for table in (variable, parameter):
        assert list(table.index) == rows and list(table.index.names) == ["solve", "period", "time"]
        assert list(table.columns) == [A, B] and table.columns.name == "process"
        assert table[A].to_list() == [2.0, 0.0, 5.0]
    assert variable[B].to_list() == [0.0, 0.0, 7.0]
    assert [math.isnan(x) for x in parameter[B]] == [True, True, False] and parameter[B].iloc[2] == 7.0
    price = rolls.table("v_price", empty_cells=True)        # a price that a roll lacks is not 0
    assert math.isnan(price[B].iloc[0])
    assert rolls.table("empty_columns").shape == (3, 0)
    assert rolls.table("hours").to_list() == [1.0, 1.0, 1.0]
    assert list(rolls.table("dt")) == rows
    assert rolls.table("v_other") is None


def test_a_roll_without_a_row_adds_no_column_of_a_parameter(tmp_path) -> None:
    """A dispatch roll has the investment tables with all entities and no row: they are no columns of the whole."""
    store = RollStore(tmp_path)
    for solve, times, columns in (("r1", (), {B: []}), ("r2", ("t1",), {A: [3.0]})):
        block = store.begin(solve)
        block.slice("cost", _frame(_rows(solve, *times), columns))
        block.variable("v_x", _frame(_rows(solve, *times), columns))
        store.append(block)
    rolls = StoredRolls(tmp_path)
    assert list(rolls.table("cost").columns) == [A]
    assert list(rolls.table("v_x").columns) == [B, A]


def test_several_column_levels_and_whole_numbers_as_names(tmp_path) -> None:
    """The tiers of a price ladder are whole numbers: they come back as such, not as text."""
    columns = pd.MultiIndex.from_tuples([("gas", 1), ("gas", 2)], names=["commodity", "tier"])
    store = RollStore(tmp_path)
    block = store.begin("s")
    block.slice("ladder_price", pd.DataFrame([[20.0, 30.0]], index=_rows("s", "t1"), columns=columns))
    store.append(block)
    table = StoredRolls(tmp_path).table("ladder_price")
    assert list(table.columns) == [("gas", 1), ("gas", 2)] and list(table.columns.names) == ["commodity", "tier"]
    assert table.iloc[0].to_list() == [20.0, 30.0]


def test_the_reports_come_back_solve_by_solve_with_their_types(tmp_path) -> None:
    _two_rolls(tmp_path)
    first, second = StoredRolls(tmp_path).reports("fees")
    assert first.rows() == [("r1", None, 2, None, True)] and second.rows() == [("r2", None, 1, None, True)]
    assert first.schema == {"solve": pl.String, "entity": pl.String, "tier": pl.Int32, "cost": pl.Float64,
                            "kept": pl.Boolean}
    assert StoredRolls(tmp_path).reports("other") == []


def test_a_table_written_again_for_a_solve_takes_the_place_of_the_first(tmp_path) -> None:
    store = _two_rolls(tmp_path)
    block = store.begin("r1")
    block.variable("v_x", _frame(_rows("r1", "t1"), {A: [9.0]}))
    store.append(block)
    rolls = StoredRolls(tmp_path)
    assert rolls.solves == ["r1", "r2"]
    assert rolls.table("v_x")[A].to_dict() == {("r1", "p", "t1"): 9.0, ("r2", "p", "t3"): 5.0}


def test_the_set_and_parameters_of_all_solves_take_the_place_of_the_last_ones(tmp_path) -> None:
    _two_rolls(tmp_path)
    last_rows = _rows("r2", "t3", "t4")                     # with the look-ahead step t4
    last = SimpleNamespace(cost=_frame(last_rows, {A: [5.0, 6.0]}), dt=last_rows, not_written=last_rows,
                           node=pd.Index(["n"], name="node"),
                           hours=pd.Series([1.0, 1.0], index=last_rows, name="value"))
    out = over_all_solves(last, StoredRolls(tmp_path))
    assert out.cost[A].to_list() == [2.0, 0.0, 5.0]
    assert out.dt.get_level_values("time").to_list() == ["t1", "t2", "t3"]
    assert out.hours.name == "value" and len(out.hours) == 3
    assert out.node is last.node and out.not_written is last_rows


def test_a_file_that_is_cut_off_names_the_block_and_the_way_to_look_inside(tmp_path) -> None:
    """The run was killed while it wrote roll 2: roll 1 is whole."""
    _two_rolls(tmp_path)
    path = tmp_path / STORE_FILE
    data = path.read_bytes()
    path.write_bytes(data[:-20])
    with pytest.raises(RollStoreError, match=r"block 2 is not complete .* the 1 before it are.*--csv-dump"):
        StoredRolls(tmp_path)
    blocks = roll_store._blocks(path)
    assert next(blocks)[0]["solve"] == "r1"


def test_two_runs_in_one_folder_are_refused(tmp_path) -> None:
    _two_rolls(tmp_path)
    _two_rolls(tmp_path)
    with pytest.raises(RollStoreError, match="the results of two runs"):
        StoredRolls(tmp_path)


def test_a_write_that_another_program_blocks_is_tried_again_from_the_same_place(tmp_path, monkeypatch) -> None:
    """Windows: a virus scanner holds the file.  The first try writes a part and fails; the second gives a whole file."""
    store = _two_rolls(tmp_path)
    real, tries = roll_store.retry_sharing, []

    def blocked_once(write):
        with (tmp_path / STORE_FILE).open("ab") as file:
            file.write(b"half a block")
        tries.append(1)
        return real(write)

    monkeypatch.setattr(roll_store, "retry_sharing", blocked_once)
    block = store.begin("r3")
    block.variable("v_x", _frame(_rows("r3", "t4"), {A: [8.0]}))
    store.append(block)
    assert tries == [1]
    assert StoredRolls(tmp_path).table("v_x")[A].to_list() == [2.0, 0.0, 5.0, 8.0]


def test_the_per_roll_files_show_what_the_store_holds(tmp_path) -> None:
    """``--csv-dump``: a file per table and roll, readable by pandas, and the order of the solves."""
    _two_rolls(tmp_path, files=True)
    assert {p.name for p in tmp_path.iterdir()} == {STORE_FILE, "_solve_order.txt"} | {
        f"{table}__{roll}.parquet" for roll in ("r1", "r2")
        for table in ("v_x", "v_price", "cost", "empty_columns", "hours", "dt", "fees")}
    assert (tmp_path / "_solve_order.txt").read_text(encoding="utf-8").split() == ["r1", "r2"]
    second = read_lean_parquet(tmp_path / "v_x__r2.parquet")
    assert second.loc[("r2", "p", "t3")].to_dict() == {A: 5.0, B: 7.0}
    assert pl.read_parquet(tmp_path / "fees__r1.parquet")["tier"].to_list() == [2]


@pytest.mark.parametrize("name", [1.5, ("a",)])
def test_a_name_that_is_neither_text_nor_a_whole_number_is_an_error(name) -> None:
    block = RollStore("unused").begin("s")
    with pytest.raises(TypeError, match="cost, columns"):
        block.slice("cost", pd.DataFrame([[1.0]], index=_rows("s", "t1"), columns=pd.Index([name], tupleize_cols=False)))
