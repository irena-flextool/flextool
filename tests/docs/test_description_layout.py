"""The layout of the schema's descriptions (parameter definitions and entity classes).

Plain text.  The first line is the summary: for a parameter it starts with the unit bracket
(``test_parameter_unit_prefixes.py``), and it is at most :data:`FIRST_LINE_MAX` characters.  The details follow in
blocks separated by one blank line: a bullet list (each line ``"- "``, one option, case or rule per line, no nesting)
or a paragraph on one line.  Every line but the last ends a sentence, so the text still reads as one paragraph where a
viewer turns the line breaks into spaces.  No other markup: no backticks, ``**``, HTML tags, headings or other list markers.
"""
from __future__ import annotations

import json
import re

import pytest

from flextool._resources import package_data_path

#: The longest first line (the summary a list or a tooltip shows).
FIRST_LINE_MAX = 300
_HTML_TAG = re.compile(r"</?(qt|br|p|b|i|u|ul|ol|li|a|span|div|em|strong|code|pre|h[1-6]|table|tr|td)\b[^>]*>",
                       re.IGNORECASE)
_OTHER_LIST_MARKER = re.compile(r"^(\*|•|\d+[.)]|#+)\s")


def layout_errors(text: str) -> list[str]:
    """What *text* breaks of the layout (empty when it follows it)."""
    errors: list[str] = []
    lines = text.split("\n")
    if any(line != line.strip() for line in lines) or text != text.strip():
        errors.append("whitespace at the start or end of a line")
    if lines[0].startswith("- "):
        errors.append("the first line is a bullet")
    if len(lines[0]) > FIRST_LINE_MAX:
        errors.append(f"the first line has {len(lines[0])} characters (at most {FIRST_LINE_MAX})")
    if len(lines) > 1 and lines[1] != "":
        errors.append("no blank line after the first line")
    for i, (prev, line) in enumerate(zip(lines, lines[1:])):
        if line == "" and prev == "":
            errors.append("two blank lines")
        if line.startswith("-") and not line.startswith("- "):
            errors.append(f"a bullet without '- ': {line[:40]!r}")
        if line.startswith("- ") and prev and not prev.startswith("- "):
            errors.append(f"a bullet list without a blank line before it: {line[:40]!r}")
        if prev.startswith("- ") and line and not line.startswith("- "):
            errors.append(f"a paragraph without a blank line after a bullet list: {line[:40]!r}")
        if prev and line and not prev.startswith("- ") and not line.startswith("- ") and i > 0:
            errors.append(f"a paragraph broken over lines: {line[:40]!r}")
        if _OTHER_LIST_MARKER.match(line):
            errors.append(f"a list marker or heading other than '- ': {line[:40]!r}")
    errors += [f"a line that does not end a sentence: ...{line[-40:]!r}" for line in lines[:-1]
               if line and line[-1] not in ".:?!"]
    if "`" in text or "**" in text or _HTML_TAG.search(text):
        errors.append("markup (backticks, ** or an HTML tag)")
    return errors


def _schema() -> dict:
    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        return json.load(f)


SCHEMA = _schema()
DEFINITIONS = {f"{row[0]}.{row[1]}": row[4] or "" for row in SCHEMA["parameter_definitions"]}
CLASSES = {row[0]: row[2] or "" for row in SCHEMA["entity_classes"] if row[2]}


@pytest.mark.parametrize("key", sorted(DEFINITIONS))
def test_parameter_description_layout(key: str) -> None:
    assert layout_errors(DEFINITIONS[key]) == [], DEFINITIONS[key]


@pytest.mark.parametrize("name", sorted(CLASSES))
def test_class_description_layout(name: str) -> None:
    assert layout_errors(CLASSES[name]) == [], CLASSES[name]


@pytest.mark.parametrize("text, error", [
    ("[MW] Capacity.\n\n- a: x.\n- b: y.\n\nConstant.", None),
    ("[MW] Capacity.\n- a: x.", "no blank line after the first line"),
    ("[MW] Capacity.\n\n-a: x.", "a bullet without '- '"),
    ("[MW] Capacity.\n\n- a: x.\nConstant.", "a paragraph without a blank line after a bullet list"),
    ("[MW] Capacity.\n\nSome text.\n- a: x.", "a bullet list without a blank line before it"),
    ("[MW] Capacity.\n\n\n- a: x.", "two blank lines"),
    ("[MW] Capacity.\n\nOne.\nTwo.", "a paragraph broken over lines"),
    ("[MW] Capacity.\n\n* a: x.", "a list marker or heading other than '- '"),
    ("[MW] Capacity\n\n- a: x.", "a line that does not end a sentence"),
    ("[MW] Capacity in MW", None),
    ("[MW] Capacity of `unit`.", "markup"),
    ("<qt>[MW] Capacity.</qt>", "markup"),
    ("[MW] Capacity. \n\n- a.", "whitespace at the start or end of a line"),
    ("[MW] " + "x" * FIRST_LINE_MAX + ".", "the first line has"),
])
def test_layout_errors(text: str, error: str | None) -> None:
    errors = layout_errors(text)
    if error is None:
        assert errors == []
    else:
        assert any(e.startswith(error) for e in errors), errors
