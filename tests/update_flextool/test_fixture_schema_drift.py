"""Every repository fixture and canonical JSON carries exactly the schema's sections.

The five schema sections (entity classes, value lists, groups, definitions,
types) of each JSON with ``parameter_definitions`` under ``tests/fixtures/``,
``tests/engine/data/`` and ``flextool/schemas/canonical_databases/`` are
compared, order-free and decoded, with ``spinedb_schema.json`` built
through a database once per process (``fixture_schema.schema_sections``).

Not covered on purpose: ``flextool/schemas/pre_v26/*`` and
``old_flextool_import_template.json`` (old-version inputs of the importers
and migration chain), the output / comparison / results templates (other
schemas), and the frozen migration-test seeds under ``tests/update_flextool/data``.

The shipped schema, the canonical and the fixture JSONs also carry no
behaviour-change marker.

Fix a failure with ``python -m flextool.update_flextool.test_fixtures
migrate-all`` (tests/fixtures) or ``python -m
flextool.update_flextool.canonical_databases migrate-all`` (canonical).
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from flextool._resources import package_data_path
from flextool.update_flextool.fixture_schema import Format, schema_sections, section_diffs

pytestmark = pytest.mark.dev_tools

TESTS = Path(__file__).resolve().parents[1]
CANONICAL = Path(package_data_path("schemas/canonical_databases"))


def _with_definitions(paths) -> list[Path]:
    out = []
    for path in sorted(paths):
        with open(path, encoding="utf-8") as f:
            if "parameter_definitions" in json.load(f):
                out.append(path)
    return out


CASES: list[tuple[Path, Format]] = (
    [(p, "packed") for p in _with_definitions((TESTS / "fixtures").glob("*.json"))]
    + [(p, "packed") for p in _with_definitions((TESTS / "engine" / "data").rglob("*.json"))]
    + [(p, "decoded") for p in _with_definitions(CANONICAL.glob("*.json"))]
)


def _fix_command(fmt: Format) -> str:
    module = "test_fixtures" if fmt == "packed" else "canonical_databases"
    return f"python -m flextool.update_flextool.{module} migrate-all"


@pytest.mark.parametrize(("path", "fmt"), CASES, ids=lambda c: c.name if isinstance(c, Path) else c)
def test_json_carries_the_schema_sections(path: Path, fmt: Format) -> None:
    with open(path, encoding="utf-8") as f:
        diffs = section_diffs(json.load(f), fmt)
    shown = "\n  ".join(diffs[:40]) + (f"\n  ... {len(diffs) - 40} more" if len(diffs) > 40 else "")
    assert not diffs, f"{path.name} differs from spinedb_schema.json:\n  {shown}\nFix: {_fix_command(fmt)}"


@pytest.mark.parametrize("path", [package_data_path("schemas/spinedb_schema.json"), *sorted(CANONICAL.glob("*.json")),
                                  *sorted((TESTS / "fixtures").glob("*.json"))], ids=lambda p: Path(p).name)
def test_repository_jsons_carry_no_behaviour_markers(path: Path) -> None:
    """The behaviour-change markers of an upgrade tell the user of an upgraded database: no shipped one has them."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    assert not any(str(row[0]).startswith("flextool_behaviour_change:") for row in data.get("metadata", []))


def test_drift_is_named_per_field() -> None:
    """Negative twin: tests.json data on the schema's sections, with one default nulled and one
    list value removed, fails with exactly those two differences."""
    with open(TESTS / "fixtures" / "tests.json", encoding="utf-8") as f:
        data = json.load(f)
    data.update(schema_sections("packed"))
    assert section_diffs(data, "packed") == []
    for row in data["parameter_definitions"]:
        if row[:2] == ["unit", "lifetime_method"]:
            row[2] = [None, None]
    choice = next(i for i, row in enumerate(data["parameter_value_lists"])
                  if row[0] == "lifetime_methods" and json.loads(base64.b64decode(row[1][0]))
                  == "reinvest_choice")
    del data["parameter_value_lists"][choice]
    assert section_diffs(data, "packed") == [
        "parameter_value_lists: lifetime_methods: fixture=['reinvest_automatic', 'no_reinvestment'] "
        "schema=['reinvest_automatic', 'reinvest_choice', 'no_reinvestment']",
        "parameter_definitions: unit/lifetime_method: default: fixture='<no default>' schema='reinvest_choice'",
    ]


def test_schema_sections_do_not_depend_on_the_locale_encoding() -> None:
    """The schema JSON is UTF-8 (arrows, dashes, ellipses in descriptions) and is read as UTF-8 whatever the
    locale: built under an ASCII locale (as a cp1252 Windows locale, which decodes the same bytes to mojibake
    instead of failing) the decoded sections equal those of this process."""
    descriptions = [row[4] for row in schema_sections("decoded")["parameter_definitions"] if row[4]]
    assert any(not d.isascii() for d in descriptions)
    env = {**os.environ, "LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0",
           "PYTHONIOENCODING": "utf-8"}
    code = ("import json, locale; from flextool.update_flextool.fixture_schema import schema_sections; "
            "print(locale.getpreferredencoding(False)); print(json.dumps(schema_sections('decoded')))")
    out = subprocess.run([sys.executable, "-X", "utf8=0", "-c", code], env=env, cwd=TESTS.parent,
                         capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    encoding, sections = out.stdout.splitlines()[-2:]
    assert encoding.lower() not in ("utf-8", "utf8"), encoding
    assert json.loads(sections) == schema_sections("decoded")
