"""The switch for the result files of a run (``tests/_support/result_files.py``): what is written, and what a test that
did not ask for the files gets."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests._support import result_files
from tests.engine._unit_db import PLANT_CHAIN, RunCache


def _written(folder) -> set[str]:
    """The tables in ``output_raw``, also behind a folder that refuses to be read for them."""
    raw = getattr(folder, "_folder", folder) / "output_raw"
    return {path.name.split("__")[0] for path in raw.glob("*.parquet")}


#: One table of each writer: the variables, the parameter slices, the set slices.
_TABLES = {"v_flow", "entity_all_capacity", "dtt"}


def test_the_files_are_written_when_the_test_asks_for_them(tmp_path_factory, monkeypatch) -> None:
    monkeypatch.delenv(result_files.ENV, raising=False)
    runs = RunCache()

    def get(**results):
        return runs.get(tmp_path_factory, alt="files", values=[], base_chain=PLANT_CHAIN, **results)

    steps, folder, _ = get()
    assert not _written(folder) & _TABLES
    assert (folder / "solve_data").is_dir()
    for read in (lambda: folder / "output_raw", lambda: folder / Path("output_raw", "v_flow.parquet"),
                 lambda: folder / "..", lambda: Path(folder),
                 lambda: f"{folder}", lambda: folder.glob("*"), lambda: folder.joinpath("output_raw")):
        with pytest.raises(result_files.ResultFilesNotAskedFor, match=r"RunCache\.get\(\.\.\., results=True\)"):
            read()

    with_files, folder, _ = get(results=True)
    assert with_files is not steps and _TABLES <= _written(folder)
    # It serves a test that does not read them too, who gets no way to them: the order of the tests does not matter.
    again, folder, _ = get()
    assert again is with_files
    with pytest.raises(result_files.ResultFilesNotAskedFor):
        folder / "output_raw"


def test_all_writes_the_files_of_every_run_and_still_refuses(tmp_path_factory, monkeypatch) -> None:
    monkeypatch.setenv(result_files.ENV, "all")
    _, folder, _ = RunCache().get(tmp_path_factory, alt="files_all", values=[], base_chain=PLANT_CHAIN)
    assert _TABLES <= _written(folder)
    with pytest.raises(result_files.ResultFilesNotAskedFor):
        folder / "output_raw"


def test_another_value_of_the_switch_is_an_error(monkeypatch) -> None:
    monkeypatch.setenv(result_files.ENV, "none")
    with pytest.raises(ValueError, match="FLEXTOOL_TEST_RESULT_FILES='none'"), result_files.result_files(False):
        pass
