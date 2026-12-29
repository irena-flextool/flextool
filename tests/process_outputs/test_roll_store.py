"""The one file of a run's raw results (``flextool/process_outputs/roll_store.py``): what is read back over the solves, a file
that is cut off, two runs in one folder, and the per-roll files.  The expected values are written by hand."""
from __future__ import annotations

import errno
import math
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from tests._support.result_frames import Frames, Rolls, given_all, read_lean_parquet
from tests._support.result_frames import table as result_table
from flextool.process_outputs import roll_store
from flextool.process_outputs._solve_tables import Cells, SolveTable
from flextool.process_outputs.persist_realized_slice import over_all_solves
from flextool.process_outputs.roll_store import STORE_FILE, RollStore, RollStoreError, StoredRolls

#: Two names that a parser of text would stumble over.
A, B = "A, 'old'", 'B"'


def _rows(solve: str, *times: str) -> pd.MultiIndex:
    return pd.MultiIndex.from_tuples([(solve, "p", t) for t in times], names=["solve", "period", "time"])


def _variable(block, name: str, written: pd.DataFrame) -> None:
    block.variable(name, result_table(written))


def _frame(rows: pd.MultiIndex, columns: dict) -> pd.DataFrame:
    return pd.DataFrame(columns, index=rows, columns=pd.Index(list(columns), name="process"), dtype=float)


def _slice(block, name: str, written) -> None:
    """The realized part of a parameter or set, from the pandas object that is read back."""
    if isinstance(written, pd.Index):
        block.set(name, pl.DataFrame({level: written.get_level_values(level).tolist() for level in written.names[1:]}))
        return
    rows = tuple((level, level) for level in written.index.names[1:])
    series = isinstance(written, pd.Series)
    keys = [("value",)] if series else [key if isinstance(key, tuple) else (key,) for key in written.columns]
    columns = () if series else tuple((str(i), level) for i, level in enumerate(written.columns.names))
    kinds = ["int" if all(isinstance(label, int) for label in level) else "str" for level in zip(*keys)]
    cells = Cells([written.index.get_level_values(level).tolist() for level, _ in rows], [tuple(map(str, key)) for key in keys], kinds,
                  written.to_numpy(dtype=float).T.reshape(len(keys), len(written)))
    block.parameter(SolveTable(name, None, rows, columns), cells)


def _two_rolls(folder, *, files: bool = False) -> RollStore:
    """Roll r1 realizes (p, t1), (p, t2) and has the column A = 2, 0; roll r2 realizes (p, t3) and has A = 5, B = 7."""
    store = RollStore(folder, files=files)
    for solve, times, columns in (("r1", ("t1", "t2"), {A: [2.0, 0.0]}), ("r2", ("t3",), {A: [5.0], B: [7.0]})):
        block, rows = store.begin(solve), _rows(solve, *times)
        _variable(block, "v_x", _frame(rows, columns))
        _variable(block, "v_price", _frame(rows, columns))
        _slice(block, "cost", _frame(rows, columns))
        _slice(block, "empty_columns", _frame(rows, {}))
        _slice(block, "hours", pd.Series([1.0] * len(rows), index=rows, name="value"))
        _slice(block, "dt", rows)
        block.report("fees", pl.DataFrame({"solve": [solve], "entity": [None], "tier": [len(times)], "cost": [None],
                                           "kept": [True]},
                                          schema={"solve": pl.String, "entity": pl.String, "tier": pl.Int32,
                                                  "cost": pl.Float64, "kept": pl.Boolean}))
        store.finish(block)
    return store


@pytest.fixture(autouse=True)
def _as_an_ordinary_run(monkeypatch) -> None:
    monkeypatch.setattr(roll_store, "FILES_IN_EVERY_RUN", False)


def test_a_column_that_a_roll_lacks_is_zero_in_a_variable_and_empty_in_a_parameter(tmp_path) -> None:
    _two_rolls(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [STORE_FILE]
    rolls = Rolls(tmp_path)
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


def test_a_missing_label_of_a_set_is_an_empty_text(tmp_path) -> None:
    """The first step of a solve has no step before it."""
    store = RollStore(tmp_path)
    block = store.begin("r1")
    block.set("dtt", pl.DataFrame({"period": ["p", "p"], "time": ["t1", "t2"], "t_previous": [None, "t1"]}))
    store.finish(block)
    assert StoredRolls(tmp_path).table("dtt").rows.rows() == [("r1", "p", "t1", ""), ("r1", "p", "t2", "t1")]


def test_the_per_roll_file_of_a_set_numbers_its_rows_and_has_no_text_for_a_missing_label(tmp_path) -> None:
    """As FlexTool 4.8.3 wrote it: the number of the row, a whole number, and null for the step before the first."""
    store = RollStore(tmp_path, files=True)
    block = store.begin("r1")
    block.set("dtt", pl.DataFrame({"period": ["p", "p"], "time": ["t1", "t2"], "t_previous": [None, "t1"]}))
    store.finish(block)
    written = pl.read_parquet(tmp_path / "dtt__r1.parquet")
    assert written.schema == {"__set_marker__": pl.Int64, **dict.fromkeys(["solve", "period", "time", "t_previous"], pl.String)}
    assert written.rows() == [(0, "r1", "p", "t1", None), (1, "r1", "p", "t2", "t1")]
    assert read_lean_parquet(tmp_path / "dtt__r1.parquet").index.names == ["solve", "period", "time", "t_previous"]


def test_the_file_has_the_version_of_its_writer_and_that_of_4_8_3_is_read(tmp_path, monkeypatch) -> None:
    """4.8.3 reads only files that begin with FTR1, so it says of a new one that it is of another version; this one reads both, and no third."""
    _two_rolls(tmp_path / "new")
    assert (tmp_path / "new" / STORE_FILE).read_bytes()[:4] == b"FTR2"
    for mark in (b"FTR1", b"FTR9"):
        monkeypatch.setattr(roll_store, "_MARK", mark)
        _two_rolls(tmp_path / mark.decode())
    monkeypatch.undo()
    assert (tmp_path / "FTR1" / STORE_FILE).read_bytes()[:4] == b"FTR1" and Rolls(tmp_path / "FTR1").table("hours").to_list() == [1.0] * 3
    with pytest.raises(RollStoreError, match="of another FlexTool version"):
        StoredRolls(tmp_path / "FTR9")


def test_a_full_disk_is_named_with_the_file(tmp_path, monkeypatch) -> None:
    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    store = RollStore(tmp_path)
    monkeypatch.setattr(roll_store, "retry_sharing", full)
    with pytest.raises(OSError, match="The disk is full.*rolls.arrows") as raised:
        store.finish(store.begin("r1"))
    assert raised.value.errno == errno.ENOSPC


def test_a_roll_without_a_row_adds_no_column_of_a_parameter(tmp_path) -> None:
    """A dispatch roll has the investment tables with all entities and no row: they are no columns of the whole."""
    store = RollStore(tmp_path)
    for solve, times, columns in (("r1", (), {B: []}), ("r2", ("t1",), {A: [3.0]})):
        block = store.begin(solve)
        _slice(block, "cost", _frame(_rows(solve, *times), columns))
        _variable(block, "v_x", _frame(_rows(solve, *times), columns))
        store.finish(block)
    rolls = Rolls(tmp_path)
    assert list(rolls.table("cost").columns) == [A]
    assert list(rolls.table("v_x").columns) == [B, A]


def test_several_column_levels_and_whole_numbers_as_names(tmp_path) -> None:
    """The tiers of a price ladder are whole numbers: they come back as such, not as text."""
    columns = pd.MultiIndex.from_tuples([("gas", 1), ("gas", 2)], names=["commodity", "tier"])
    store = RollStore(tmp_path)
    block = store.begin("s")
    _slice(block, "ladder_price", pd.DataFrame([[20.0, 30.0]], index=_rows("s", "t1"), columns=columns))
    store.finish(block)
    table = Rolls(tmp_path).table("ladder_price")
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
    _variable(block, "v_x", _frame(_rows("r1", "t1"), {A: [9.0]}))
    store.finish(block)
    rolls = Rolls(tmp_path)
    assert rolls.solves == ["r1", "r2"]
    assert rolls.table("v_x")[A].to_dict() == {("r1", "p", "t1"): 9.0, ("r2", "p", "t3"): 5.0}


def test_the_set_and_parameters_of_all_solves_take_the_place_of_the_last_ones(tmp_path) -> None:
    _two_rolls(tmp_path)
    last_rows = _rows("r2", "t3", "t4")                     # with the look-ahead step t4
    last = SimpleNamespace(cost=_frame(last_rows, {A: [5.0, 6.0]}), dt=last_rows, not_written=last_rows,
                           node=pd.Index(["n"], name="node"),
                           hours=pd.Series([1.0, 1.0], index=last_rows, name="value"))
    last = given_all(last)
    found = over_all_solves(last, StoredRolls(tmp_path))
    out = Frames(found)
    assert out.cost[A].to_list() == [2.0, 0.0, 5.0]
    assert out.dt.get_level_values("time").to_list() == ["t1", "t2", "t3"]
    assert found.hours.is_total and len(out.hours) == 3
    assert found.node is last.node and found.not_written is last.not_written


def test_a_file_that_is_cut_off_names_the_block_and_the_way_to_look_inside(tmp_path) -> None:
    """The run was killed while it wrote roll 2: roll 1 is whole."""
    _two_rolls(tmp_path)
    path = tmp_path / STORE_FILE
    path.write_bytes(path.read_bytes()[:-20])
    with pytest.raises(RollStoreError, match=r"block 2 is not complete .*Complete blocks before it: 1\..*--csv-dump"):
        StoredRolls(tmp_path)


def test_a_changed_bit_anywhere_is_noticed_before_the_data_are_decoded(tmp_path) -> None:
    _two_rolls(tmp_path)
    path = tmp_path / STORE_FILE
    data = path.read_bytes()
    for place in range(0, len(data), 97):
        path.write_bytes(data[:place] + bytes([data[place] ^ 4]) + data[place + 1:])
        with pytest.raises(RollStoreError, match="damaged|not complete"):
            StoredRolls(tmp_path)


def _ends(folder) -> list[int]:
    """Where the blocks of the file end."""
    path = folder / STORE_FILE
    with path.open("rb") as file:
        return [place + length for kind, _, _, (place, length) in roll_store._parts(file, path, path.stat().st_size)
                if kind == roll_store.END]


def test_a_missing_roll_is_an_error(tmp_path) -> None:
    """Roll 1 cut out of the file is seen by the numbers.  A last roll that is not there is seen by the store that wrote
    the file."""
    store = _two_rolls(tmp_path)
    path = tmp_path / STORE_FILE
    data, (end, _) = path.read_bytes(), _ends(tmp_path)
    assert StoredRolls(tmp_path, written_by=store).solves == ["r1", "r2"]
    path.write_bytes(data[end:])
    with pytest.raises(RollStoreError, match="block 1 is missing .*'r2'"):
        StoredRolls(tmp_path)
    path.write_bytes(data[:end])
    assert StoredRolls(tmp_path).solves == ["r1"]
    with pytest.raises(RollStoreError, match=r"1 blocks, 2 were written"):
        StoredRolls(tmp_path, written_by=store)


def test_a_second_run_in_the_folder_stops_the_first_and_is_never_read_as_it(tmp_path) -> None:
    """Run B clears the folder of run A, which is at its third roll.  A stops at its next write; if A had written its last
    roll, its output stage finds the results of B and stops."""
    first = _two_rolls(tmp_path)
    (tmp_path / STORE_FILE).unlink()
    block = first.begin("r3")
    _slice(block, "dt", _rows("r3", "t4"))
    with pytest.raises(RollStoreError, match="changed or deleted while this run writes"):
        first.finish(block)
    second = _two_rolls(tmp_path)
    assert StoredRolls(tmp_path, written_by=second).solves == ["r1", "r2"]
    with pytest.raises(RollStoreError, match="does not hold the results of this run"):
        StoredRolls(tmp_path, written_by=first)


def test_the_results_of_two_runs_in_one_file_are_refused(tmp_path) -> None:
    _two_rolls(tmp_path / "a")
    _two_rolls(tmp_path / "b")
    both = (tmp_path / "a" / STORE_FILE).read_bytes() + (tmp_path / "b" / STORE_FILE).read_bytes()
    (tmp_path / "a" / STORE_FILE).write_bytes(both)
    with pytest.raises(RollStoreError, match="the results of two runs"):
        StoredRolls(tmp_path / "a")


def test_a_write_that_is_tried_again_replaces_what_the_first_try_left(tmp_path, monkeypatch) -> None:
    """Windows: a virus scanner holds the file.  The first try may have written all or a part of the block."""
    real = roll_store.retry_sharing
    monkeypatch.setattr(roll_store, "retry_sharing", lambda op: (op(), real(op))[1])
    _two_rolls(tmp_path)
    assert Rolls(tmp_path).table("v_x")[A].to_list() == [2.0, 0.0, 5.0]


def test_a_large_table_goes_to_the_file_in_small_batches(tmp_path, monkeypatch) -> None:
    """5 columns x 4 rows with at most 8 values a batch: 2 + 2 + 1 columns.  The cells of column c are 10 c + row.  A small
    table before it shares its batch; a column of 12 rows is a batch of its own."""
    monkeypatch.setattr(roll_store, "BATCH_VALUES", 8)
    sizes, real = [], roll_store._stream
    monkeypatch.setattr(roll_store, "_stream", lambda columns: (sizes.append(columns[5].list.len().sum()), real(columns))[1])
    store = RollStore(tmp_path)
    for solve, times in (("r1", ("t1", "t2", "t3", "t4")), ("r2", ("t5", "t6", "t7", "t8"))):
        block, rows = store.begin(solve), _rows(solve, *times)
        _variable(block, "small", _frame(rows, {A: [1.0] * 4}))
        _variable(block, "v_x", _frame(rows, {f"c{c}": [10.0 * c + r for r in range(4)] for c in range(5)}))
        store.finish(block)
    block = store.begin("r3")
    _variable(block, "v_long", _frame(_rows("r3", *(f"u{i}" for i in range(12))), {A: range(12), B: range(12)}))
    store.finish(block)
    assert max(sizes) == 12 and sorted(set(sizes[:-2])) == [8] and sizes[-2:] == [12, 12]
    rolls = Rolls(tmp_path)
    table = rolls.table("v_x")
    assert list(table.columns) == ["c0", "c1", "c2", "c3", "c4"]
    assert table["c3"].to_list() == [30.0, 31.0, 32.0, 33.0] * 2
    assert rolls.table("small")[A].to_list() == [1.0] * 8
    assert rolls.table("v_long")[B].to_list() == list(range(12))


def test_many_small_tables_share_a_part(tmp_path) -> None:
    """30 tables over two steps, each third without a column: the cells of column c of table i are 100 i + 10 c + step."""
    store = RollStore(tmp_path)
    block, rows = store.begin("r1"), _rows("r1", "t0", "t1")
    for i in range(30):
        _variable(block, f"v{i}", _frame(rows, {f"c{c}": [100.0 * i + 10 * c, 100.0 * i + 10 * c + 1] for c in range(i % 3)}))
    store.finish(block)
    rolls = Rolls(tmp_path)
    for i in range(30):
        found = rolls.table(f"v{i}")
        assert found.shape == (2, i % 3)
        assert all(found[f"c{c}"].to_list() == [100.0 * i + 10 * c, 100.0 * i + 10 * c + 1] for c in range(i % 3))


def test_the_names_of_the_columns_are_kept_once_for_all_solves(tmp_path) -> None:
    store = RollStore(tmp_path)
    for solve in ("r1", "r2", "r3"):
        block = store.begin(solve)
        _variable(block, "v_x", _frame(_rows(solve, "t1"), {A: [1.0], B: [2.0]}))
        store.finish(block)
    parts = StoredRolls(tmp_path)._tables["v_x"].values()
    assert len({id(part.pieces[0][2]) for part in parts}) == 1


_MULTI = pd.MultiIndex.from_tuples([("u", "n")], names=["process", "node"])


@pytest.mark.parametrize("first, second, what", [
    (pd.DataFrame([[1.0]], _rows("r1", "t1").droplevel("time"), ["a"]), pd.DataFrame([[1.0]], _rows("r2", "t1"), ["a"]),
     "row levels"),
    (pd.DataFrame([[1.0]], _rows("r1", "t1").reorder_levels(["solve", "time", "period"]), ["a"]),
     pd.DataFrame([[1.0]], _rows("r2", "t1"), ["a"]), "row levels"),
    (pd.DataFrame([[1.0]], _rows("r1", "t1"), ["a"]), pd.DataFrame([[1.0]], _rows("r2", "t1"), _MULTI), "columns"),
    (pd.DataFrame([[1.0]], _rows("r1", "t1"), _MULTI), pd.DataFrame([[1.0]], _rows("r2", "t1"),
                                                                     _MULTI.reorder_levels(["node", "process"])),
     "column levels"),
    (pd.DataFrame([[1.0]], _rows("r1", "t1"), ["1"]), pd.DataFrame([[1.0]], _rows("r2", "t1"), [1]), "types of names"),
    (pd.Series([1.0], _rows("r1", "t1")), pd.DataFrame([[1.0]], _rows("r2", "t1"), ["a"]), "kinds"),
])
def test_a_table_that_differs_between_the_solves_is_an_error(tmp_path, first, second, what) -> None:
    store = RollStore(tmp_path)
    for solve, table in (("r1", first), ("r2", second)):
        block = store.begin(solve)
        _slice(block, "cost", table)
        store.finish(block)
    with pytest.raises(RollStoreError, match=f"the table 'cost' with different {what}"):
        Rolls(tmp_path).table("cost")


@pytest.mark.parametrize("empty", [pd.DataFrame(index=_rows("r1", "t1")), pd.DataFrame(index=_rows("r1"))])
def test_an_empty_table_does_not_set_the_form(tmp_path, empty) -> None:
    store = RollStore(tmp_path)
    for solve, table in (("r1", empty), ("r2", pd.DataFrame([[4.0]], _rows("r2", "t1"), _MULTI))):
        block = store.begin(solve)
        _slice(block, "cost", table)
        store.finish(block)
    table = Rolls(tmp_path).table("cost")
    assert table.columns.equals(_MULTI) and list(table.columns.names) == ["process", "node"]
    assert table.iloc[-1].to_list() == [4.0] and len(table) == 1 + len(empty)


def test_a_column_that_is_there_twice_is_an_error(tmp_path) -> None:
    block = RollStore(tmp_path).begin("r1")
    with pytest.raises(ValueError, match="the table 'cost' has the columns .'a'. more than once"):
        _slice(block, "cost", pd.DataFrame([[1.0, 2.0]], _rows("r1", "t1"), ["a", "a"]))


def test_a_report_keeps_large_whole_numbers_and_small_types(tmp_path) -> None:
    schema = {"id": pl.Int64, "f": pl.Float32, "u": pl.UInt64, "i": pl.Int8}
    store = RollStore(tmp_path)
    block = store.begin("r1")
    block.report("rep", pl.DataFrame({"id": [2**53 + 1], "f": [0.5], "u": [2**64 - 1], "i": [-3]}, schema=schema))
    store.finish(block)
    (back,) = StoredRolls(tmp_path).reports("rep")
    assert back.rows() == [(2**53 + 1, 0.5, 2**64 - 1, -3)] and back.schema == schema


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
