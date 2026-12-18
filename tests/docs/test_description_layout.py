"""The layout of the schema's descriptions (parameter definitions and entity classes).

Two conventions.  The parameters of the classes in :data:`SHORT_CLASSES` have the short one
(:func:`short_layout_errors`): a reminder of how to use the parameter, the rest is in the user docs.  The others
keep the earlier one (:func:`layout_errors`) until their class is rewritten and added to :data:`SHORT_CLASSES`.

The earlier convention: plain text.  The first line is the summary: for a parameter it starts with the unit bracket
(``test_parameter_unit_prefixes.py``), and it is at most :data:`FIRST_LINE_MAX` characters.  The details follow in
blocks separated by one blank line: a bullet list (each line ``"- "``, one option, case or rule per line, no nesting)
or a paragraph on one line.  Every line but the last ends a sentence, so the text still reads as one paragraph where a
viewer turns the line breaks into spaces.  No other markup: no backticks, ``**``, HTML tags, headings or other list markers.

The short convention: the unit bracket, then a short description of what the parameter is (an example value, where
one helps, only after it: "..., e.g. 0.81."), at most :data:`SHORT_FIRST_LINE_MAX` characters.  Then only bullet lines
(``"- "``, no blank line, no paragraph), each a full sentence of at most :data:`SHORT_BULLET_MAX` characters: for a
``[choice]`` parameter one per option (``"- `value` (default): what it does."``), else the rules by importance.  No
``;``-joined sentences.  A Markdown subset only: names in backticks and a few key words in ``**bold**``.  The shapes
bullet ("- Constant or period.") or, for a map over other names, the index bullet ("- Index: constraint name, value:
coefficient.") is the last line of every parameter but a ``[choice]``, ``[yes/no]`` or ``[text]`` one, which has
none.  At most :data:`SHORT_TOTAL_MAX` characters, the option bullets of a ``[choice]`` parameter not counted.
Characters are counted without the backticks and ``**``.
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

#: The classes whose parameter descriptions follow the short convention (extended class by class).
SHORT_CLASSES: frozenset[str] = frozenset({
    "storage", "node", "unit", "unit__inputNode", "unit__outputNode", "connection", "connection__node",
    "group", "flowGroup", "constraint", "profile", "unit__node__profile", "connection__profile", "storage__profile",
    "reserve__upDown__group", "reserve__upDown__unit__node", "reserve__upDown__connection__node",
    "reserve__upDown__storage", "reserve", "commodity", "model", "timeline", "timeset", "solve",
})
#: The short convention's limits, in characters without the Markdown markers.
SHORT_FIRST_LINE_MAX = 160
SHORT_BULLET_MAX = 120
SHORT_TOTAL_MAX = 400
#: The brackets of the parameters without a shapes bullet.
_NO_SHAPES = ("[choice]", "[yes/no]", "[text]")
_MARKERS = re.compile(r"`|\*\*")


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


def _visible(text: str) -> str:
    return _MARKERS.sub("", text)


def short_layout_errors(text: str) -> list[str]:
    """What *text* breaks of the short convention (empty when it follows it)."""
    errors: list[str] = []
    lines = text.split("\n")
    first, bullets = lines[0], lines[1:]
    mark = first[: first.index("]") + 1] if first.startswith("[") and "]" in first else ""
    if not mark:
        errors.append("the first line does not start with the unit bracket")
    elif first[len(mark):].lstrip().startswith("e.g."):
        errors.append("the first line starts with an example, not the description")
    if len(_visible(first)) > SHORT_FIRST_LINE_MAX:
        errors.append(f"the first line has {len(_visible(first))} characters (at most {SHORT_FIRST_LINE_MAX})")
    for line in bullets:
        if not line.startswith("- "):
            errors.append(f"a line after the first that is no bullet: {line[:40]!r}")
        elif len(_visible(line)) > SHORT_BULLET_MAX:
            errors.append(f"a bullet has {len(_visible(line))} characters (at most {SHORT_BULLET_MAX}): {line[:40]!r}")
    if any(line != line.strip() or not line or line[-1] not in ".:?!" for line in lines):
        errors.append("a line that is empty, has whitespace at an end or does not end a sentence")
    if ";" in text[len(mark):]:
        errors.append("a ';'-joined sentence")
    if any(line.count("`") % 2 or line.count("**") % 2 or "*" in _visible(line) for line in lines):
        errors.append("unbalanced backticks or ** (or a single *)")
    if _HTML_TAG.search(text) or any(_OTHER_LIST_MARKER.match(line) for line in lines):
        errors.append("markup other than backticks, ** and '- ' bullets")
    counted = [first] + [b for b in bullets if not (mark == "[choice]" and b.startswith("- `"))]
    total = sum(len(_visible(line)) for line in counted) + len(counted) - 1
    if total > SHORT_TOTAL_MAX:
        errors.append(f"the text has {total} characters (at most {SHORT_TOTAL_MAX}, the option bullets not counted)")
    shapes = [i for i, line in enumerate(bullets) if line.startswith(("- Constant", "- Index:", "- Array"))]
    if mark in _NO_SHAPES:
        if shapes:
            errors.append(f"a shapes bullet on a {mark} parameter")
    elif shapes != [len(bullets) - 1]:
        errors.append("the shapes bullet ('- Constant ...', '- Index: ...' or '- Array ...') is not the one last line")
    return errors


def _schema() -> dict:
    with open(package_data_path("schemas/spinedb_schema.json"), encoding="utf-8") as f:
        return json.load(f)


SCHEMA = _schema()


def _texts(key: str, description) -> dict[str, str]:
    """``{key: text}`` of one description; one key per text of a description with extension variants
    (``key[base]``, ``key[<ext>+<ext>]``): every text a database can get is laid out."""
    if not isinstance(description, dict):
        return {key: description or ""}
    return {f"{key}[base]": description["base"]} | {f"{key}[{k}]": t for k, t in description["variants"].items()}


DEFINITIONS = {k: t for row in SCHEMA["parameter_definitions"] for k, t in _texts(f"{row[0]}.{row[1]}", row[4]).items()}
CLASSES = {k: t for row in SCHEMA["entity_classes"] if row[2] for k, t in _texts(row[0], row[2]).items()}


@pytest.mark.parametrize("key", sorted(DEFINITIONS))
def test_parameter_description_layout(key: str) -> None:
    check = short_layout_errors if key.split(".", 1)[0] in SHORT_CLASSES else layout_errors
    assert check(DEFINITIONS[key]) == [], DEFINITIONS[key]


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


@pytest.mark.parametrize("text, error", [
    ("[MW] Flow capacity of one unit.\n- It is **required** for every `storage_method`.\n- Constant.", None),
    ("[-] Round-trip efficiency, e.g. 0.81.\n- Constant, period or time.", None),
    ("[choice] How it works.\n- `a` (default): it does **this**.\n- `b`: it does that.", None),
    ("[unit of the constraint per MW] Coefficient.\n- Index: constraint name, value: coefficient.", None),
    ("Flow capacity.\n- Constant.", "the first line does not start with the unit bracket"),
    ("[-] e.g. 0.81. Efficiency.\n- Constant.", "the first line starts with an example"),
    ("[MW] Capacity.\n\n- Constant.", "a line that is empty"),
    ("[MW] Capacity.\nMore text.\n- Constant.", "a line after the first that is no bullet"),
    ("[MW] Capacity; of one unit.\n- Constant.", "a ';'-joined sentence"),
    ("[MW] Capacity of `unit.\n- Constant.", "unbalanced backticks"),
    ("[MW] Capacity of *one* unit.\n- Constant.", "unbalanced backticks"),
    ("[MW] Capacity <b>here</b>.\n- Constant.", "markup other than"),
    ("[MW] Capacity.\n- Constant.\n- It is required.", "the shapes bullet"),
    ("[MW] Capacity.\n- It is required.", "the shapes bullet"),
    ("[choice] How.\n- `a`: this.\n- Constant.", "a shapes bullet on a [choice] parameter"),
    ("[MW] " + "x" * SHORT_FIRST_LINE_MAX + ".\n- Constant.", "the first line has"),
    ("[MW] Capacity.\n- " + "x" * SHORT_BULLET_MAX + ".\n- Constant.", "a bullet has"),
    ("[MW] Capacity.\n" + "- It is a rule of one hundred characters, written out in full to fill the line up.\n" * 5
     + "- Constant.", "the text has"),
    ("[choice] How.\n" + "- `option`: it is a rule of one hundred characters, written out in full to fill it.\n" * 6
     + "- **No value** means the default.", None),
])
def test_short_layout_errors(text: str, error: str | None) -> None:
    errors = short_layout_errors(text)
    if error is None:
        assert errors == []
    else:
        assert any(e.startswith(error) for e in errors), errors
