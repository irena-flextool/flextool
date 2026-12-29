"""Reading lean parquets without pandas: the footer layout, the wide read of chosen columns and the long view.

Every table is written here by ``write_lean_parquet`` (as the engine writes its results) or by
``DataFrame.to_parquet`` (an older file); the expected layouts and values are the frames the test wrote.
"""
from __future__ import annotations

import contextlib
import errno
import os
import re
import sys
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import pytest

from flextool import lean_parquet
from flextool.lean_parquet import lean_parquet_layout, read_lean_parquet_wide, to_long
from tests._support.result_frames import frame as read_frame
from tests._support.result_frames import read_lean_parquet, table, write_lean_parquet
from flextool.result_table import ResultTable


def _result_frame() -> pd.DataFrame:
    """A result table as write_outputs writes it: rows (period, time), columns (scenario, unit, node)."""
    index = pd.MultiIndex.from_tuples([("p2020", "t01"), ("p2020", "t02"), ("p2025", "t01")],
                                      names=["period", "time"])
    columns = pd.MultiIndex.from_tuples([("coal", "plant_a", "west"), ("coal", "o'neil", "east")],
                                        names=["scenario", "unit", "node"])
    return pd.DataFrame([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]], index=index, columns=columns)


def test_layout_of_a_result_table(tmp_path: Path) -> None:
    path = tmp_path / "unit_outputNode_dt_ee.parquet"
    write_lean_parquet(_result_frame(), path, column_metadata={"west": {"unit": "MW"}})
    layout = lean_parquet_layout(path)
    assert layout.lean and layout.num_rows == 3
    assert (layout.idx, layout.index_physical) == (("period", "time"), ("period", "time"))
    assert layout.col == ("scenario", "unit", "node")
    # A name with a quote survives arrow's tuple text.
    assert layout.columns == (("coal", "plant_a", "west"), ("coal", "o'neil", "east"))
    assert layout.physical == ("('coal', 'plant_a', 'west')", '(\'coal\', "o\'neil", \'east\')')
    assert layout.column_meta == {"west": {"unit": "MW"}}
    assert layout.level_values("unit") == ["plant_a", "o'neil"]
    assert layout.select({"node": lambda v: v == "east"}) == [layout.physical[1]]


def test_wide_read_keeps_only_the_chosen_columns_and_long_view_matches_pandas(tmp_path: Path) -> None:
    path = tmp_path / "t.parquet"
    frame = _result_frame()
    write_lean_parquet(frame, path)
    layout = lean_parquet_layout(path)
    wide = read_lean_parquet_wide(path, keep=[layout.physical[1]], layout=layout)
    assert wide.columns == ["period", "time", layout.physical[1]]
    assert wide[layout.physical[1]].to_list() == [10.0, 20.0, 30.0]
    long = to_long(read_lean_parquet_wide(path), layout)
    assert long.columns == ["period", "time", "scenario", "unit", "node", "value"]
    expected = (frame.stack(level=[0, 1, 2], future_stack=True).rename("value").reset_index()
                .sort_values(["period", "time", "unit"]).reset_index(drop=True))
    got = long.sort(["period", "time", "unit"]).to_pandas()
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


def test_long_view_of_a_reduced_frame(tmp_path: Path) -> None:
    """A frame reduced on the wide side (a mean per period) keeps its column keys in the long view."""
    path = tmp_path / "t.parquet"
    write_lean_parquet(_result_frame(), path)
    layout = lean_parquet_layout(path)
    wide = read_lean_parquet_wide(path, layout=layout)
    reduced = wide.group_by("period", maintain_order=True).agg(pl.col(list(layout.physical)).mean())
    long = to_long(reduced, layout)
    # p2020: plant_a (1 + 2) / 2 = 1.5, o'neil (10 + 20) / 2 = 15; p2025: 3 and 30.
    assert long.sort(["period", "unit"]).rows() == [
        ("p2020", "coal", "o'neil", "east", 15.0), ("p2020", "coal", "plant_a", "west", 1.5),
        ("p2025", "coal", "o'neil", "east", 30.0), ("p2025", "coal", "plant_a", "west", 3.0)]


def test_one_column_level_flat_tables_and_unnamed_levels(tmp_path: Path) -> None:
    single = pd.DataFrame({"coal": [5.0, 6.0]}, index=pd.Index(["investment", "fuel"], name="category"))
    single.columns.name = "scenario"
    write_lean_parquet(single, tmp_path / "single.parquet")
    layout = lean_parquet_layout(tmp_path / "single.parquet")
    assert (layout.idx, layout.col, layout.columns, layout.physical) == (
        ("category",), ("scenario",), (("coal",),), ("coal",))
    assert to_long(read_lean_parquet_wide(tmp_path / "single.parquet"), layout).rows() == [
        ("investment", "coal", 5.0), ("fuel", "coal", 6.0)]

    flat = pd.DataFrame({"scenario": ["coal", "coal"], "group": ["g1", "g2"], "node": ["west", "east"]})
    write_lean_parquet(flat, tmp_path / "group_node.parquet")
    layout = lean_parquet_layout(tmp_path / "group_node.parquet")
    assert (layout.idx, layout.col, layout.columns) == (("scenario", "group", "node"), (), ())
    assert read_lean_parquet_wide(tmp_path / "group_node.parquet").rows() == [
        ("coal", "g1", "west"), ("coal", "g2", "east")]

    unnamed = pd.DataFrame({"a": [1.0]}, index=pd.MultiIndex.from_tuples([("p1", "t1")], names=["period", None]))
    write_lean_parquet(unnamed, tmp_path / "unnamed.parquet")
    layout = lean_parquet_layout(tmp_path / "unnamed.parquet")
    assert (layout.idx, layout.index_physical, layout.col) == (
        ("period", "level_1"), ("period", "__index_level_1__"), ("column",))
    assert read_lean_parquet_wide(tmp_path / "unnamed.parquet").columns == ["period", "level_1", "a"]


def test_a_file_written_by_pandas(tmp_path: Path) -> None:
    path = tmp_path / "old.parquet"
    _result_frame().to_parquet(path)
    layout = lean_parquet_layout(path)
    assert not layout.lean
    assert (layout.idx, layout.col) == (("period", "time"), ("scenario", "unit", "node"))
    assert layout.columns == (("coal", "plant_a", "west"), ("coal", "o'neil", "east"))
    assert read_lean_parquet_wide(path, layout=layout)[layout.physical[0]].to_list() == [1.0, 2.0, 3.0]


def test_large_files_are_read_from_the_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also in a folder whose name polars could take for a pattern or for a partition."""
    path = tmp_path / "S[12]_x=1" / "t.parquet"
    path.parent.mkdir()
    write_lean_parquet(_result_frame(), path)
    monkeypatch.setattr(lean_parquet, "IN_MEMORY_MAX_BYTES", 0)
    assert lean_parquet._source(path) == path
    layout = lean_parquet_layout(path)
    assert read_lean_parquet_wide(path, layout=layout).columns == ["period", "time", *layout.physical]
    assert layout.num_rows == lean_parquet.read_lean_parquet(path).rows.height == 3


def test_a_partly_written_file_raises_an_error_of_polars(tmp_path: Path) -> None:
    path = tmp_path / "t.parquet"
    write_lean_parquet(_result_frame(), path)
    path.write_bytes(path.read_bytes()[:100])
    for read in (lean_parquet_layout, lean_parquet.read_lean_parquet, lean_parquet.read_lean_parquet_write_id):
        with pytest.raises(pl.exceptions.PolarsError):
            read(path)


def test_a_one_level_multiindex_column_axis_keys_by_value(tmp_path: Path) -> None:
    """Arrow names a 1-tuple column "('s1',)"; its key is ("s1",), not the tuple text (before: "('s1',)")."""
    frame = pd.DataFrame([[1.0, 2.0]], index=pd.Index(["p2020"], name="period"),
                         columns=pd.MultiIndex.from_tuples([("s1",), ("s2",)], names=["scenario"]))
    for name, write in (("lean", lambda path: write_lean_parquet(frame, path)), ("pandas", frame.to_parquet)):
        path = tmp_path / f"{name}.parquet"
        write(path)
        layout = lean_parquet_layout(path)
        assert layout.columns == (("s1",), ("s2",)), name
        assert to_long(read_lean_parquet_wide(path, layout=layout), layout)["scenario"].to_list() == ["s1", "s2"]
    plain = frame.copy()
    plain.columns = pd.Index(["s1", "s2"], name="scenario")
    write_lean_parquet(plain, tmp_path / "plain.parquet")
    assert lean_parquet_layout(tmp_path / "plain.parquet").columns == (("s1",), ("s2",))


def test_to_long_keeps_numbers_and_refuses_mixed_kinds(tmp_path: Path) -> None:
    layout = lean_parquet.LeanLayout(("period",), ("period",), ("x",), (("a",), ("b",)), ("a", "b"), None, 1, True)
    mixed = pl.DataFrame({"period": ["p2020"], "a": [1.0], "b": ["x"]})
    with pytest.raises(ValueError, match=r"mix numbers and text \(numbers: a; text: b\)"):
        to_long(mixed, layout)                     # before: value ["1.0", "x"] as text
    numbers = pl.DataFrame({"period": ["p2020"], "a": [1.0], "b": [2]})
    long = to_long(numbers, layout)
    assert long.schema["value"] == pl.Float64 and long["value"].to_list() == [1.0, 2.0]
    text = pl.DataFrame({"period": ["p2020"], "a": ["x"], "b": [None]})
    assert to_long(text, layout)["value"].to_list() == ["x", None]
    flags = pl.DataFrame({"period": ["p2020"], "a": [True], "b": [False]})
    assert to_long(flags, layout)["value"].to_list() == [True, False]


def test_to_long_refuses_a_level_that_is_a_row_and_a_column_level() -> None:
    layout = lean_parquet.LeanLayout(("node",), ("node",), ("node",), (("west",),), ("west",), None, 1, True)
    wide = pl.DataFrame({"node": ["east"], "west": [1.0]})
    with pytest.raises(ValueError, match="'node' is both a row level and a column level"):
        to_long(wide, layout)                      # before: polars DuplicateError


def test_solve_labels_round_trip_in_the_footer(tmp_path):
    """#210: the investment tables keep their {period: solve} labels in the footer for a parquet replay."""
    from flextool.lean_parquet import read_lean_parquet_solve_labels

    df = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.Index(["p1", "p2"], name="period"))
    write_lean_parquet(df, tmp_path / "a.parquet", solve_labels={"p1": "invest_a", "p2": "invest_b"})
    write_lean_parquet(df, tmp_path / "b.parquet")
    assert read_lean_parquet_solve_labels(tmp_path / "a.parquet") == {"p1": "invest_a", "p2": "invest_b"}
    assert read_lean_parquet_solve_labels(tmp_path / "b.parquet") == {}


def test_a_file_of_4_8_3_and_one_of_today_hold_the_same_table(tmp_path: Path) -> None:
    """Results format 2 (``write_lean_parquet``: pyarrow, FlexTool's notes also in the Arrow schema) and 3 (``write_result_table``:
    in the file's metadata only) read alike.  FlexTool 4.8.3 looks in the Arrow schema, so it does not find the levels of a
    format 3 file: the reason for its own number."""
    frame = _result_frame()
    frame.iloc[1, 0] = float("nan")
    notes = {"column_metadata": {"west": {"unit": "MW"}}, "solve_labels": {"p2020": "invest"}, "row_units": {"west": {"a": "m3"}}}
    old, new = tmp_path / "old" / "t.parquet", tmp_path / "new" / "t.parquet"
    old.parent.mkdir(), new.parent.mkdir()
    write_lean_parquet(frame, old, **notes)
    rows = pl.DataFrame({"period": ["p2020", "p2020", "p2025"], "time": ["t01", "t02", "t01"]})
    columns = pl.DataFrame({"scenario": ["coal", "coal"], "unit": ["plant_a", "o'neil"], "node": ["west", "east"]})
    table = ResultTable(rows, columns, pl.DataFrame({"a": [1.0, None, 3.0], "b": [10.0, 20.0, 30.0]}))
    lean_parquet.write_result_table(table, new, **notes)
    for path in (old, new):
        back = lean_parquet.read_lean_parquet(path)
        assert back.rows.equals(rows) and back.columns.equals(columns) and back.values.equals(table.values), path
        assert lean_parquet.read_lean_parquet_column_meta(path) == notes["column_metadata"]
        assert lean_parquet.read_lean_parquet_solve_labels(path) == notes["solve_labels"]
        assert lean_parquet.read_lean_parquet_row_units(path) == notes["row_units"]
    pd.testing.assert_frame_equal(read_lean_parquet(new), read_lean_parquet(old))
    assert b"flextool" in pq.read_schema(old).metadata
    assert b"flextool" not in (pq.read_schema(new).metadata or {})


def _documented_kinds() -> dict[str, pd.DataFrame]:
    """A table of each kind that a run writes: several column levels, one, no column, no row, one row level, a set of names, and a scenario
    with the name of a row level."""
    several = _result_frame()
    one = pd.DataFrame({"S1": [1.0, 2.0]}, index=pd.Index(["starts", "co2"], name="category")).rename_axis("scenario", axis=1)
    members = pd.DataFrame(index=pd.MultiIndex.from_tuples([("g", "n1"), ("g", "n2")], names=["group", "node"]))
    return {"several": several, "one": one, "no_columns": several.iloc[:, :0], "no_rows": several.iloc[:0], "members": members,
            "same_name": one.rename(columns={"S1": "category"})}


@pytest.mark.parametrize("kind", list(_documented_kinds()))
def test_the_recipe_of_the_documentation_gives_the_dataframe(tmp_path: Path, kind: str) -> None:
    """The code of ``docs/results.md`` that makes a pandas table of a result file, for a script of a user."""
    expected = _documented_kinds()[kind]
    lean_parquet.write_result_table(table(expected.index if kind == "members" else expected), tmp_path / "unit_outputNode_dt_ee.parquet")
    text = (Path(__file__).parents[1] / "docs" / "results.md").read_text(encoding="utf-8")
    recipes = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(recipes) == 2
    for recipe in recipes[:1] if kind == "members" else recipes:
        found: dict = {}
        exec(recipe.replace("output_parquet/my_scenario", tmp_path.as_posix()), found)
        df = found["df"]
        assert [tuple(x) if isinstance(x, tuple) else (x,) for x in df.index] == [x if isinstance(x, tuple) else (x,) for x in expected.index]
        assert [x if isinstance(x, tuple) else (x,) for x in df.columns] == [x if isinstance(x, tuple) else (x,) for x in expected.columns]
        assert list(df.index.names) == list(expected.index.names)
        assert kind == "members" or list(df.columns.names) == list(expected.columns.names)
        assert df.shape == expected.shape and (df.to_numpy() == expected.to_numpy()).all()


@pytest.mark.parametrize("name", ["category", "__index_level_0__", "value", "scenario"])
def test_a_scenario_can_have_the_name_of_a_level(tmp_path: Path, name: str) -> None:
    """A table with one column level has the scenario's name as its column, here beside the row level ``category``.  The values keep
    the name and the row level gets pandas' ``__index_level_0__``, as in the files of 4.8.3 (``write_lean_parquet``)."""
    frame = pd.DataFrame({name: [1.0, 2.0]}, index=pd.Index(["starts", "co2"], name="category")).rename_axis("scenario", axis=1)
    path, old = tmp_path / "new.parquet", tmp_path / "old.parquet"
    lean_parquet.write_result_table(table(frame), path)
    if name != "__index_level_0__":                 # 4.8.3 wrote both columns under this name
        write_lean_parquet(frame, old)
        pd.testing.assert_frame_equal(pd.read_parquet(path), pd.read_parquet(old))
    for file in filter(Path.exists, (path, old)):
        back = lean_parquet.read_lean_parquet(file)
        assert (back.rows.rows(), back.rows.columns) == ([("starts",), ("co2",)], ["category"])
        assert (back.columns.rows(), back.columns.columns) == ([(name,)], ["scenario"]) and back.values["c0"].to_list() == [1.0, 2.0]
        layout = lean_parquet_layout(file)
        wide = read_lean_parquet_wide(file, layout=layout)
        assert wide["category"].to_list() == ["starts", "co2"] and wide[layout.physical[0]].to_list() == [1.0, 2.0]
        assert lean_parquet.scan_lean_parquet_wide(file, layout=layout).collect().equals(wide)
        long = to_long(wide, layout)
        assert long.rows() == [("starts", name, 1.0), ("co2", name, 2.0)] and long.columns == ["category", "scenario", "value"]


def test_an_entity_can_have_the_name_of_a_level(tmp_path: Path) -> None:
    """The files of ``--csv-dump`` have the bare names of the entities: here nodes called ``time`` and ``period``."""
    steps = pd.MultiIndex.from_tuples([("p1", "t1"), ("p1", "t2")], names=["period", "time"])
    frame = pd.DataFrame({"time": [1.0, 2.0], "n": [3.0, 4.0], "period": [5.0, 6.0]}, index=steps).rename_axis("node", axis=1)
    lean_parquet.write_result_table(table(frame), tmp_path / "t.parquet")
    pd.testing.assert_frame_equal(read_frame(lean_parquet.read_lean_parquet(tmp_path / "t.parquet")), frame)


def test_a_damaged_file_never_raises_a_panic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """polars panics on some damage, and ``PanicException`` is no ``Exception``, so no handler of a caller would see it."""
    path = tmp_path / "t.parquet"
    lean_parquet.write_result_table(table(_result_frame()), path)
    whole = path.read_bytes()
    for at in range(4, len(whole), 7):                                 # one byte wrong at a time
        path.write_bytes(whole[:at] + bytes([whole[at] ^ 0xFF]) + whole[at + 1:])
        for read in (lean_parquet.read_lean_parquet, lean_parquet_layout, lean_parquet.read_lean_parquet_write_id, read_lean_parquet_wide):
            with contextlib.suppress(Exception):
                read(path)
    path.write_bytes(whole)

    def panic(*_args, **_kwargs):
        raise pl.exceptions.PanicException("index out of bounds")

    monkeypatch.setattr(pl, "read_parquet", panic)
    with pytest.raises(pl.exceptions.PolarsError, match="t.parquet is damaged: index out of bounds"):
        lean_parquet.read_lean_parquet(path)


def test_a_set_written_by_pandas_is_a_set(tmp_path: Path) -> None:
    """A frame of labels without an index has no values."""
    path = tmp_path / "group_node.parquet"
    pd.DataFrame({"group": ["g1", "g2"], "node": ["west", "east"]}).to_parquet(path)
    table = lean_parquet.read_lean_parquet(path)
    assert table.is_set and table.rows.rows() == [("g1", "west"), ("g2", "east")] and table.rows.columns == ["group", "node"]


@pytest.mark.parametrize("message, full", [
    (f"parquet: File out of specification: underlying IO error: no room (os error {112 if os.name == 'nt' else 28})", True),
    ("parquet: File out of specification: a page is damaged", False)])
def test_a_full_disk_is_said_with_the_name_of_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str, full: bool) -> None:
    """polars says of a full disk that the file is "out of specification"; another error stays as it is."""
    def fails(*_, **__):
        raise pl.exceptions.ComputeError(message)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", fails)
    result = table(pd.DataFrame({"a": [1.0]}, index=pd.Index(["p1"], name="period")))
    with pytest.raises(OSError if full else pl.exceptions.ComputeError, match="The disk is full.*costs.parquet" if full else "damaged") as raised:
        lean_parquet.write_result_table(result, tmp_path / "costs.parquet")
    assert not full or raised.value.errno == errno.ENOSPC


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux has a file that is always full")
def test_what_each_writer_says_of_a_full_disk_is_known() -> None:
    from flextool.process_outputs._csv_tables import write_table_csv
    from flextool.process_outputs._excel_writer import write_excel_with_metadata

    result = table(pd.DataFrame({"a": [1.0]}, index=pd.Index(["p1"], name="period")))
    for write in (lambda: lean_parquet.write_result_table(result, "/dev/full"), lambda: write_table_csv(result, "/dev/full"),
                  lambda: write_excel_with_metadata("/dev/full", [("a", "unit_capacity_ed_p", result)])):
        with pytest.raises(OSError, match="The disk is full.*/dev/full"):
            write()


def test_a_full_disk_in_the_words_of_the_excel_writer() -> None:
    from xlsxwriter.exceptions import FileCreateError

    with pytest.raises(OSError, match="The disk is full.*book.xlsx"), lean_parquet.full_disk_names("book.xlsx"):
        raise FileCreateError(OSError(errno.ENOSPC, "No space left on device"))
    with pytest.raises(FileCreateError, match="denied"), lean_parquet.full_disk_names("book.xlsx"):
        raise FileCreateError(OSError(errno.EACCES, "denied"))
