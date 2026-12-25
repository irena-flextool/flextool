"""tools/related_tests.py: the tests a change relates to, by import, by the names of its equations and, for a tool of
``tools/``, by the tests that load it; the changed modules that relate to no test are reported."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.dev_tools

REPO = Path(__file__).resolve().parents[1]


def _tool():
    spec = importlib.util.spec_from_file_location("related_tests", REPO / "tools" / "related_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_module_of_a_split_package_relates_the_importers_of_the_package() -> None:
    """test_coarse_row_rule imports only ``flextool.engine.model.core`` (the facade); _ramp is imported by the
    facade itself, _storage_links only through other modules of the package: both relate it."""
    tool = _tool()
    for changed in ("flextool/engine/model/core/_ramp.py", "flextool/engine/model/core/_storage_links.py"):
        assert "tests/engine/test_coarse_row_rule.py" in tool.related([changed])


def test_a_module_of_a_split_package_relates_the_importers_of_the_modules_that_import_it() -> None:
    """test_piecewise_reader imports ``_derived._process_method`` (not the facade); _process_method imports
    ``_derived._scope``, so a change of _scope relates it.  No module of the package imports _ladder, so a change of
    _ladder does not."""
    tool = _tool()
    assert "tests/engine/test_piecewise_reader.py" in tool.related(
        ["flextool/engine/preprocess/params/_derived/_scope.py"])
    assert "tests/engine/test_piecewise_reader.py" not in tool.related(
        ["flextool/engine/preprocess/params/_derived/_ladder.py"])


def test_importing_a_plain_package_still_does_not_count() -> None:
    """``flextool.engine.model`` is a package whose __init__ imports none of its modules: a change of _online
    relates only the tests that import _online by name."""
    tool = _tool()
    assert "tests/engine/test_coarse_row_rule.py" not in tool.related(["flextool/engine/model/_online.py"])


def test_a_directory_counts_as_its_python_files() -> None:
    """A package directory, with or without a trailing slash, selects what its modules select: test_region_filter
    imports ``flextool.engine.solve._region_filter``, whose facade imports the package's modules."""
    tool = _tool()
    expected = tool.related(sorted(
        p.relative_to(REPO).as_posix() for p in (REPO / "flextool/engine/solve/_region_filter").glob("*.py")))
    assert "tests/engine/test_region_filter.py" in expected
    for changed in ("flextool/engine/solve/_region_filter", "flextool/engine/solve/_region_filter/"):
        assert tool.related([changed]) == expected


def test_a_model_module_relates_the_tests_that_name_its_equations() -> None:
    """test_non_anticipativity_storage_use_emits builds through the cascade and imports no model module; it names
    ``non_anticipativity_storage_use``, whose ``EQ. ───`` header is in model/_non_anticipativity.py, so a change of
    that module relates it.  A module without that header (model/_online.py) does not."""
    tool = _tool()
    test = "tests/engine/emission/test_non_anticipativity_storage_use_emits.py"
    assert test in tool.related(["flextool/engine/model/_non_anticipativity.py"])
    assert test not in tool.related(["flextool/engine/model/_online.py"])


def test_every_name_of_an_equation_header_counts() -> None:
    """The names are read with the formulation page's parser: every name of every header (320 today, the
    formulation page's), not only the first.  _cumulative_invest's header ``minInvest_entity_total_path_{p,n}``
    gives two names, ``{max,min}Cumulative_capacity_{p,n}`` four; _coarse_flows' ``<family>_coarse:`` headers give
    ``maxFlow_coarse``."""
    tool = _tool()
    formulation = tool.formulation()
    files = {h.file for h in formulation.all_headers()}
    names = set().union(*(tool.equation_names(REPO / f) for f in files))
    assert names == {n for h in formulation.all_headers() if h.kind == "EQ" for n in h.names}
    cumulative = tool.equation_names(REPO / "flextool/engine/model/_cumulative_invest.py")
    assert {"minInvest_entity_total_path_p", "minInvest_entity_total_path_n", "maxCumulative_capacity_p",
            "minCumulative_capacity_n"} <= cumulative
    assert "maxFlow_coarse" in tool.equation_names(REPO / "flextool/engine/model/_coarse_flows.py")
    assert tool.names_an_equation({"maxFlow[coal,west,p2020,t0001]"}, {"maxFlow"})
    assert not tool.names_an_equation({"maxFlowX"}, {"maxFlow"})


def test_a_model_module_relates_the_tests_that_name_a_later_name_of_a_header() -> None:
    """test_coarse_flows and test_coarse_groups import no model module; they name ``maxFlow_coarse`` /
    ``maxFlow_online_linear_coarse``, names of the ``<family>_coarse:`` header of _coarse_flows."""
    related = _tool().related(["flextool/engine/model/_coarse_flows.py"])
    assert {"tests/engine/test_coarse_flows.py", "tests/engine/test_coarse_groups.py"} <= set(related)


def test_a_tool_relates_the_tests_that_load_it() -> None:
    """A tool of tools/ is loaded by path or imported after tools/ is put on sys.path:
    * lp_snapshot_current: test_lp_snapshot_current loads ``tools/lp_snapshot_current.py`` by path;
    * output_snapshot: test_output_work_folder_isolation imports it, test_lp_snapshot_tool loads it by name
      (``_load("output_snapshot")``);
    * a fixture module of the lp_snapshot_fixtures package: test_label_order_invariance imports
      ``lp_snapshot_fixtures._coarse_storage``; _coarse_twins is imported by the package, which lp_snapshot imports,
      so the tests of lp_snapshot relate it;
    * assistant_eval_scoring: the grounding conftest loads it, so the tests of that folder relate it."""
    tool = _tool()
    assert "tests/test_lp_snapshot_current.py" in tool.related(["tools/lp_snapshot_current.py"])
    out = set(tool.related(["tools/output_snapshot.py"]))
    assert {"tests/test_output_work_folder_isolation.py", "tests/test_lp_snapshot_tool.py"} <= out
    assert "tests/engine/test_label_order_invariance.py" in tool.related(["tools/lp_snapshot_fixtures/_coarse_storage.py"])
    assert "tests/test_lp_snapshot_tool.py" in tool.related(["tools/lp_snapshot_fixtures/_coarse_twins.py"])
    assert "tests/assistant/grounding/test_grounding_scorer.py" in tool.related(["tools/assistant_eval_scoring.py"])
    assert "tests/test_related_tests.py" in tool.related(["tools/related_tests.py"])
    assert "tests/test_lp_snapshot_current.py" not in tool.related(["tools/code_index.py"])


def test_a_changed_module_that_relates_to_no_test_is_reported() -> None:
    """preprocess/_co2_methods.py is imported by no test and has no equation header (V08 lists it); model/_online.py
    has its own tests."""
    tool = _tool()
    changed = ["flextool/engine/preprocess/_co2_methods.py", "flextool/engine/model/_online.py", "docs/index.md"]
    assert tool.unrelated(changed) == ["flextool/engine/preprocess/_co2_methods.py"]
