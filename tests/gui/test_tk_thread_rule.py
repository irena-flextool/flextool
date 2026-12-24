"""Worker threads never touch Tk: a function started as a thread or submitted to an executor in ``flextool/gui``
does not call ``.after(`` / ``.after_idle(`` (the rule of ``main_window.post_to_main``; off the Tk thread
``after`` raises "main thread is not in main loop" when the main thread is outside ``mainloop``).

Static: every ``threading.Thread(target=f)`` and ``<executor>.submit(f, …)`` whose *f* is a function of the same
module (a nested function or a method named through ``self``) is found and its body scanned, without the bodies of
functions defined inside it (those run where they are posted to).
"""
from __future__ import annotations

import ast
from pathlib import Path

import flextool.gui

GUI = Path(flextool.gui.__file__).parent
TK_CALLS = {"after", "after_idle"}


def _target_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    return None


def _thread_targets(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "Thread" or isinstance(func, ast.Name) and func.id == "Thread":
            for kw in node.keywords:
                if kw.arg == "target" and (name := _target_name(kw.value)):
                    names.add(name)
        elif isinstance(func, ast.Attribute) and func.attr == "submit" and node.args:
            if name := _target_name(node.args[0]):
                names.add(name)
    return names


def _own_calls(function: ast.FunctionDef | ast.AsyncFunctionDef):
    """The calls in *function*'s body, not in the functions or lambdas defined inside it."""
    stack: list[ast.AST] = list(function.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Call):
            yield node
        stack.extend(ast.iter_child_nodes(node))


def _violations() -> tuple[list[str], set[str]]:
    found: list[str] = []
    scanned: set[str] = set()
    for path in sorted(GUI.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        targets = _thread_targets(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in targets:
                scanned.add(f"{path.relative_to(GUI).as_posix()}:{node.name}")
                for call in _own_calls(node):
                    if isinstance(call.func, ast.Attribute) and call.func.attr in TK_CALLS:
                        found.append(f"{path.relative_to(GUI).as_posix()}:{call.lineno} in {node.name}")
    return found, scanned


def test_thread_bodies_do_not_call_after() -> None:
    found, scanned = _violations()
    # The scan reaches the bodies the rule was broken in (the viewer's figure build, the FT2 conversion worker).
    assert "result_viewer/_render.py:_build_figure_from_plan_async" in scanned
    assert any(s.startswith("dialogs/add_dialog.py:") for s in scanned)
    assert found == [], "worker threads must post with post_to_main, not after():\n" + "\n".join(found)
