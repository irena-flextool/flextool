"""Every control the GUI docs send the user to is in the window.

Each ``**bold**`` name in ``docs/flextool_gui_interface.md`` and ``docs/tutorial.md`` must occur in a string literal
of ``flextool/gui/`` (its label, title or menu entry), so that a renamed or removed control fails here instead of in
a user's hands.  The rules:

- A path of controls is split at `` → `` and a list of alternatives at `` / ``; each part is checked.
- The literal's white space is collapsed (a label may break its line with ``\\n``).  A name matches a literal that
  contains it.  ``N`` in a doc name stands for a value the label shows: a name matches an f-string that contains it
  with ``N`` for each replacement field (``N databases were upgraded``), or one whose fixed text it fills
  (``Add N checked scenarios ...`` for ``f"Add {checked} checked {noun} ..."``).  An f-string needs some fixed text
  to match: ``f"{x}"`` matches nothing.
- A bold phrase that ends with a full stop is a paragraph's lead-in, not a control, and is skipped.
- Key names, product names and the controls of the Spine database editor (which the tutorial drives, and which
  are not FlexTool's) are listed below.
"""
from __future__ import annotations

import ast
import re
from functools import cache
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
GUI_ROOT = REPO / "flextool" / "gui"
DOCS = ("docs/flextool_gui_interface.md", "docs/tutorial.md")

#: Keys and key combinations, as the docs write them.
KEY_NAMES = frozenset({
    "↑", "↓", "←", "→", "PgUp", "PgDn", "Ctrl-Enter", "Ctrl-A", "Ctrl-C", "Ctrl-V", "F9", "F2", "Enter", "Tab",
    "Escape", "Space", "Alt-C", "Alt-↑", "Alt-↓",
})
#: Names in bold that are no label of the FlexTool window: products, and the Spine database editor's own controls
#: and fields that the tutorial's modelling steps use.
NOT_FLEXTOOL_LABELS = frozenset({
    "primary", "FlexTool GUI", "Spine database editor",
    # The Spine database editor.
    "Alternative", "Entity tree", "Add entities...", "entity name", "alternative", "Entity alternative",
    "Parameter value", "value", "Map", "Edit value", "Parameter type", "Edit…", "Scenario tree", "Remove", "Purge",
    "commit",
})

_BOLD = re.compile(r"\*\*([^*\n]+?)\*\*")
_FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
#: The least fixed text (letters and digits) an f-string needs to match a doc name.
_MIN_FIXED_CHARS = 6


def _collapse(text: str) -> str:
    return " ".join(text.split())


@cache
def _gui_strings() -> tuple[tuple[str, ...], tuple[re.Pattern[str], ...]]:
    """The plain string literals of ``flextool/gui`` (white space collapsed) and a pattern of each f-string with
    enough fixed text, its replacement fields matching any text."""
    plain: list[str] = []
    patterns: list[re.Pattern[str]] = []
    for path in sorted(GUI_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        in_fstring: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                parts: list[str] = []
                shown: list[str] = []
                fixed = 0
                for value in node.values:
                    in_fstring.add(id(value))
                    if isinstance(value, ast.Constant) and isinstance(value.value, str):
                        parts.append(re.escape(_collapse(value.value)).replace(r"\ ", r"\s*"))
                        shown.append(value.value)
                        fixed += sum(ch.isalnum() for ch in value.value)
                    else:
                        parts.append(".+?")
                        shown.append("N")
                if fixed >= _MIN_FIXED_CHARS:
                    patterns.append(re.compile(r"\s*".join(parts)))
                    plain.append(_collapse("".join(shown)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in in_fstring:
                plain.append(_collapse(node.value))
    return tuple(plain), tuple(patterns)


def in_window(name: str) -> bool:
    """Whether *name* occurs in a string literal of ``flextool/gui`` (the rules of the module docstring)."""
    plain, patterns = _gui_strings()
    if any(name in literal for literal in plain):
        return True
    return any(pattern.fullmatch(name) for pattern in patterns)


def bold_names(text: str) -> list[str]:
    """The control names of the ``**bold**`` spans of the markdown *text*: paths and alternatives split, lead-ins,
    keys and names that are no FlexTool label left out."""
    names: list[str] = []
    for span in _BOLD.findall(_FENCE.sub("", text)):
        span = span.strip()
        if span.endswith("."):
            continue
        for part in re.split(r" → | / ", span):
            part = part.strip()
            if part and part not in KEY_NAMES and part not in NOT_FLEXTOOL_LABELS and part not in names:
                names.append(part)
    return names


@pytest.mark.parametrize("doc", DOCS)
def test_every_bold_control_is_in_the_window(doc: str) -> None:
    missing = [name for name in bold_names((REPO / doc).read_text(encoding="utf-8")) if not in_window(name)]
    assert not missing, (f"{doc} names controls that no string literal under flextool/gui has (fix the docs, or "
                         f"list a name that is no FlexTool label in this test): {missing}")


def test_the_guard_catches_a_control_the_window_does_not_have() -> None:
    # The Png settings dialog never had this button in this form; the docs described it until the docs pass.
    assert not in_window("Edit dispatch plots…")
    # A label that breaks its line, and one with a count: "Delete selected\nresults irrevocably" and
    # f"Add {checked} checked {noun} to\nthe execution list [F9]".
    assert in_window("Delete selected results irrevocably")
    assert in_window("Add N checked scenarios to the execution list [F9]")
    # A path is split, a lead-in skipped, a key left out.
    assert bold_names("**Add… → Copy from FlexTool template**, **Capacity.** and **PgUp / PgDn**") == [
        "Add…", "Copy from FlexTool template"]
