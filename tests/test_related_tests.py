"""tools/related_tests.py: a module of a package that its facade imports relates the tests that import the package."""
from __future__ import annotations

import importlib.util
from pathlib import Path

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


def test_an_equation_header_expands_its_alternatives_and_optional_parts() -> None:
    tool = _tool()
    assert tool._expand("max{Invest,Divest}_entity_total[_path]") == {
        "maxInvest_entity_total", "maxDivest_entity_total", "maxInvest_entity_total_path",
        "maxDivest_entity_total_path"}
    assert tool._expand("maxFlow") == {"maxFlow"}
    assert tool.names_an_equation({"maxFlow[coal,west,p2020,t0001]"}, {"maxFlow"})
    assert not tool.names_an_equation({"maxFlowX"}, {"maxFlow"})
