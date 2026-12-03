"""``flextool-assistant`` reads a project as the FlexTool window of the same build does.

On a test build (``project_paths.TEST_BUILD_TAG`` set) the command switches the side-by-side mode on itself, so the
terminal chat, ``--call`` and ``--mcp`` see the test build's input copies and result folders, as the window does; on
a normal build (tag empty) every name is the released one.  The project holds an input database ``a.sqlite`` and one
result folder per build, each with a result file: ``output_parquet/old_1`` (the released build's) and
``output_parquet.v85test/new_1``.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from flextool import project_paths


@pytest.fixture
def project(tmp_path: Path, schema_db_url: str) -> Path:
    project = tmp_path / "P"
    (project / "input_sources").mkdir(parents=True)
    shutil.copy2(schema_db_url.removeprefix("sqlite:///"), project / "input_sources" / "a.sqlite")
    for folder in (project / "output_parquet" / "old_1", project / "output_parquet.v85test" / "new_1"):
        folder.mkdir(parents=True)
        (folder / "unit_flow_dt.parquet").write_bytes(b"")  # a folder with result files is a run
    return project


def _call(project: Path, tool: str, capsys: pytest.CaptureFixture) -> dict:
    from flextool.assistant import cli

    assert cli.main(["--project-path", str(project), "--call", tool]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("tag, source, run", [("v85test", "a.v85test.sqlite", "new_1"), ("", "a.sqlite", "old_1")])
def test_assistant_uses_the_names_of_its_build(project: Path, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture, tag: str, source: str,
                                               run: str) -> None:
    from flextool.assistant import store

    monkeypatch.setattr(store, "purge_at_start", lambda: None)
    monkeypatch.setattr(project_paths, "TEST_BUILD_TAG", tag)
    monkeypatch.delenv(project_paths.ENV_VAR, raising=False)  # a terminal started by hand: no switch inherited

    sources = json.dumps(_call(project, "list_sources", capsys))
    assert source in sources
    assert ("a.v85test.sqlite" in sources) == bool(tag)
    runs = json.dumps(_call(project, "list_runs", capsys))
    assert run in runs and ({"new_1", "old_1"} - {run}).pop() not in runs
