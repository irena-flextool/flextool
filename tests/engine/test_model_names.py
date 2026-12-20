"""Names the model cannot carry stop the run when it reads its input (``input_derivation._validators._names``,
``flextool.safe_names``), all of them in one message:

* an entity name with a comma, or starting or ending with ``'``: the results are read back from the solver's names
  ``v[k1,k2,...]`` by splitting at commas and stripping quotes, so the entity would lose (or rename) its results;
* a solve name that cannot be part of a file name (``/``, ``< > : " | ? *``, ...; on any system) or that ends with
  ``_roll_<n>``, the names FlexTool gives the rolls of a rolling solve;
* a period name with a comma or an edge ``'`` (a period is an index too), a character a file name cannot hold or an
  ending ``_roll_<n>`` (a nested solve of one period of its parent is named ``<solve>_<period>``), and a time step
  name with a comma or an edge ``'`` (time steps do not reach file names: rolls are numbered);
* a ``rename`` display name of the output settings that cannot be a CSV file name and an Excel sheet name.

Database: ``tests/fixtures/tests.json`` with the chain ``init, west, coal`` (solve ``y2020_2day_dispatch``).
"""
from __future__ import annotations

import pytest

from flextool.engine.input._solve_state import FlexToolConfigError
from tests.engine._unit_db import b64, make_db, run

CHAIN = ["init", "west", "coal"]


def test_entity_and_solve_names_the_model_cannot_carry_are_one_error(tmp_path_factory) -> None:
    entities = [["unit", "coal,plant", None], ["node", "'quoted", None], ["solve", "y2020_roll_3", None],
                ["solve", "a:b", None]]
    url, scen = make_db(tmp_path_factory, alt="bad_names", values=[], base_chain=CHAIN, entities=entities)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    msg = str(err.value)
    assert "unit 'coal,plant' holds a comma" in msg, msg
    assert "node \"'quoted\" starts or ends with a single quote" in msg, msg
    assert "solve 'y2020_roll_3' ends with '_roll_<number>'" in msg, msg
    assert "solve 'a:b' holds a character Windows does not allow" in msg, msg


def test_period_and_time_step_names_the_model_cannot_carry_are_one_error(tmp_path_factory) -> None:
    """A spare solve lists the periods ``p,1``, ``'p2``, ``p/3``, ``p:4`` and ``p_roll_5``, a spare timeline the
    steps ``t,1``, ``t2'`` and ``2020-01-01T00:00`` (a colon is fine in a time step): one error names the five
    periods and the two steps with their reasons, and not the good step."""
    periods = ["p,1", "'p2", "p/3", "p:4", "p_roll_5"]
    entities = [["solve", "spare_solve", None], ["timeline", "spare_timeline", None]]
    values = [["solve", "spare_solve", "realized_periods", b64({"value_type": "str", "data": periods}, "array")],
              ["timeline", "spare_timeline", "timestep_duration",
               b64({"index_type": "str", "index_name": "time",
                    "data": [["t,1", 1.0], ["t2'", 1.0], ["2020-01-01T00:00", 1.0]]}, "map")]]
    url, scen = make_db(tmp_path_factory, alt="bad_time_names", values=values, base_chain=CHAIN, entities=entities)
    with pytest.raises(FlexToolConfigError) as err:
        run(tmp_path_factory, url, scen)
    msg = str(err.value)
    assert "period 'p,1' holds a comma" in msg, msg
    assert "period \"'p2\" starts or ends with a single quote" in msg, msg
    assert "period 'p/3' holds '/'" in msg, msg
    assert "period 'p:4' holds a character Windows does not allow" in msg, msg
    assert "period 'p_roll_5' ends with '_roll_<number>'" in msg, msg
    assert "time step 't,1' holds a comma" in msg, msg
    assert "time step \"t2'\" starts or ends with a single quote" in msg, msg
    assert "2020-01-01T00:00" not in msg, msg


def test_ordinary_names_with_punctuation_run(tmp_path_factory) -> None:
    # '/', ':' and spaces in entity names do not reach any file name; a solve not ending in _roll_<n> is fine.
    entities = [["unit", "spare unit/2: b", None], ["solve", "y2020_roll", None]]
    url, scen = make_db(tmp_path_factory, alt="ok_names", values=[], base_chain=CHAIN, entities=entities)
    assert run(tmp_path_factory, url, scen)


def test_rename_display_names_that_cannot_be_files_or_sheets(tmp_path) -> None:
    from flextool.process_outputs._output_settings import check_rename_names

    check_rename_names({"node_balance": ["Node balance, MWh", True], "unit_flow": "flows"})
    with pytest.raises(FlexToolConfigError) as err:
        check_rename_names({"node_balance": ["node/balance", True], "unit_flow": "[flows]", "ok": "ok"},
                           tmp_path / "plots.yaml")
    msg = str(err.value)
    assert "node_balance: 'node/balance' holds '/'" in msg, msg
    assert "unit_flow: '[flows]' holds '[' or ']'" in msg, msg
    assert "ok:" not in msg and "plots.yaml" in msg


def test_a_bad_rename_name_stops_the_run_before_the_solve(tmp_path, monkeypatch) -> None:
    """``resolve_output_settings`` (called by a run before its solve) checks the rename names when CSV or Excel is
    written; with only parquet they are not used."""
    from flextool.process_outputs import _output_settings as settings

    config = tmp_path / "plots.yaml"
    config.write_text("rename:\n  node_balance: [node/balance, true]\n", encoding="utf-8")

    def resolved(write_methods):
        def _resolve(*args, **kwargs):
            return write_methods, str(config), ["default"], (0, 167), str(tmp_path), "png", None
        return _resolve

    monkeypatch.setattr(settings, "_resolve_settings", resolved(["parquet", "csv"]))
    with pytest.raises(FlexToolConfigError, match="node/balance"):
        settings.resolve_output_settings(write_methods=None, output_location=None, settings_db_url=None,
                                         fallback_output_location=str(tmp_path))
    monkeypatch.setattr(settings, "_resolve_settings", resolved(["parquet"]))
    assert settings.resolve_output_settings(write_methods=None, output_location=None, settings_db_url=None,
                                            fallback_output_location=str(tmp_path))[1] == ["parquet"]


def test_the_output_config_of_the_command_line_is_checked_before_the_solve(tmp_path) -> None:
    """``flextool-run --output-config my.yaml`` passes its file to ``resolve_output_settings``."""
    from flextool.process_outputs._output_settings import resolve_output_settings

    config = tmp_path / "my.yaml"
    config.write_text("rename:\n  node_balance: [node/balance, true]\n", encoding="utf-8")
    with pytest.raises(FlexToolConfigError, match="node/balance"):
        resolve_output_settings(write_methods=["csv"], output_location=str(tmp_path), settings_db_url=None,
                                fallback_output_location=str(tmp_path), output_config_path=str(config))
