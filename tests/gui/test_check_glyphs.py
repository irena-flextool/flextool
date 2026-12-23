"""Every list and dialog of the window draws its check column with the one glyph pair of ``check_tree``.

Static: outside ``flextool/gui/check_tree.py`` no module of ``flextool/gui`` holds a string with a check glyph
(the pair, or the filled square the lists used before), assigns a name that looks like a check glyph constant, or
passes its own glyphs to ``CheckTreeController``.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import flextool.gui
from flextool.gui.check_tree import CHECK_OFF, CHECK_ON

GUI = Path(flextool.gui.__file__).parent
HOME = GUI / "check_tree.py"
#: The pair, and the filled square (U+25A0) that meant "checked" before.  The empty square (U+25A1) stays legal:
#: the Execution window shows a waiting job with it.
GLYPHS = {CHECK_ON, CHECK_OFF, "\u25a0"}
CONSTANT_NAME = re.compile(r"^_*(COMP_)?(CHECK_(ON|OFF)|CHECKED|UNCHECKED)$")


def _offences(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(glyph in node.value for glyph in GLYPHS):
                found.append(f"{path.name}:{node.lineno} a check glyph in a string")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for name_node in ast.walk(target):
                    name = name_node.id if isinstance(name_node, ast.Name) else (
                        name_node.attr if isinstance(name_node, ast.Attribute) else None)
                    if name is not None and CONSTANT_NAME.match(name):
                        found.append(f"{path.name}:{node.lineno} defines {name}")
        elif isinstance(node, ast.keyword) and node.arg in {"checked_glyph", "unchecked_glyph"}:
            found.append(f"{path.name}:{node.value.lineno} passes {node.arg}")
    return found


def test_the_pair_is_a_tick_in_a_box_and_an_empty_box():
    assert (CHECK_ON, CHECK_OFF) == ("\u2611", "\u2610")


def test_check_glyphs_come_from_check_tree_only():
    offences = [hit for path in sorted(GUI.rglob("*.py")) if path != HOME for hit in _offences(path)]
    assert offences == []


def test_the_guard_finds_a_copy(tmp_path: Path):
    copy = tmp_path / "copy.py"
    copy.write_text('CHECK_ON = "\\u2611"\nx = f(tree, checked_glyph="\\u25a0")\n', encoding="utf-8")
    assert sorted(_offences(copy)) == ["copy.py:1 a check glyph in a string", "copy.py:1 defines CHECK_ON",
                                       "copy.py:2 a check glyph in a string", "copy.py:2 passes checked_glyph"]
