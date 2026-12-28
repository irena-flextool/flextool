"""Which runs of the tests write their result files.

A run writes its results to the ``output_raw/`` of its work folder, in the tests also as about 115 files per solve
(``roll_store.FILES_IN_EVERY_RUN``, set by ``tests/conftest.py``), up to a fifth of its time, and most tests
read the solution in memory instead.  So the shared ways to run a model (``tests.engine._unit_db.run`` and
``RunCache.get``, the fixtures ``scenario_run`` and ``scenario_workdir``) leave out the three writers that make nearly
all of them (the variables, the parameter slices, the set slices), unless the test says ``results=True``.

A test that did not say so gets its work folder as a :class:`FolderWithoutResults`, which raises when the result files
are asked for: no read finds an empty folder and passes.

``FLEXTOOL_TEST_RESULT_FILES=all`` (the scheduled CI runs) writes them in every run, to see that the writers take every
model of the tests.  The folder still raises then, so that a test behaves alike by day and by night.
"""
from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path, PurePath
from typing import NoReturn

import pytest

ENV = "FLEXTOOL_TEST_RESULT_FILES"
WHERE_READ, ALL = "where_read", "all"


@contextlib.contextmanager
def result_files(results: bool) -> Iterator[None]:
    """The runs inside write their result files when *results* is true, or the environment asks for all."""
    mode = os.environ.get(ENV) or WHERE_READ
    if mode not in (WHERE_READ, ALL):
        raise ValueError(f"{ENV}={mode!r}: {WHERE_READ!r} or {ALL!r}")
    if results or mode == ALL:
        yield
        return
    from flextool.process_outputs import persist_realized_slice, read_highs_solution

    # The engine imports the three when it writes, so it finds these; a writer of another name is an error here.
    with pytest.MonkeyPatch.context() as patch:
        for module, writer in ((read_highs_solution, "write_all_variables"),
                               (persist_realized_slice, "write_all_params_realized_slice"),
                               (persist_realized_slice, "write_all_sets_realized_slice")):
            patch.setattr(module, writer, lambda *args, **kwargs: None)
        yield


@contextlib.contextmanager
def raw_files(folder: Path, solve: str) -> Iterator[object]:
    """The block for a result writer that a test calls itself; its tables are then in *folder* as
    ``<table>__<solve>.parquet`` (``tests/conftest.py`` has these files written in every run)."""
    from flextool.process_outputs.roll_store import RollStore

    store = RollStore(folder)
    block = store.begin(solve)
    yield block
    store.append(block)


class ResultFilesNotAskedFor(AssertionError):
    """A test reads the result files of a run that it did not ask to write them."""


class FolderWithoutResults:
    """The work folder of a run that was not asked for its result files.  Its other files are read as in a folder
    (``folder / "solve_data" / name``); ``output_raw``, and the folder as a whole (its path, a listing), raise."""

    def __init__(self, folder: Path, switch: str) -> None:
        self._folder, self._switch = folder, switch

    def __truediv__(self, part: str | PurePath) -> Path:
        parts = PurePath(part).parts
        if not parts or parts[0] == "output_raw" or ".." in parts or PurePath(part).is_absolute():
            self._refuse()
        return self._folder / part

    def __fspath__(self) -> str:
        self._refuse()

    def __str__(self) -> str:
        self._refuse()

    def __getattr__(self, name: str) -> NoReturn:
        if name.startswith("__"):       # a protocol that a folder does not have either (copy, pickle, ...)
            raise AttributeError(name)
        self._refuse()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self._folder}>"

    def _refuse(self) -> NoReturn:
        raise ResultFilesNotAskedFor(
            f"This run wrote no result files, since the test did not ask for them: {self._switch} writes them "
            f"(tests/_support/result_files.py).  Work folder: {self._folder}")
