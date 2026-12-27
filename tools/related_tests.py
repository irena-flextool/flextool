"""Test modules that import the code you changed, so a change runs its own tests and not a sweep.

A test module is related to a changed source module when it imports it by name (``import a.b.c``,
``from a.b.c import x`` or ``from a.b import c``).  Importing only the package (``from flextool.engine import
model``) does not count: that would select half the suite.  The one exception is a module split into a package
(``model/core/``): a changed module of it that the package's ``__init__.py`` imports, directly or through other
modules of the package, also relates the tests that import the package, since they reach it through the facade,
and the tests that import another module of the package that imports it, directly or through other modules of it
(``from params._derived._process_method import x`` reaches ``_derived/_scope.py``), as they did the one module.
Changed test modules are related to themselves.
A model module also relates the tests that name one of its equations: a string constant equal to a name of an
``EQ.`` header of the changed module (every name of the header, read by the formulation page's parser
``flextool/docs_build/formulation.py``), or that name followed by ``[`` (an LP row name).
A tool of ``tools/`` (``tools/<name>.py``, or a module of a package there such as ``lp_snapshot_fixtures``) relates
the tests that load it: by path or name (a string constant ``<name>``, ``<name>.py`` or ``tools/<name>.py`` in a test
that names ``tools``) or by importing it once ``tools/`` is on ``sys.path``; also through the tools that import it,
and a ``conftest.py`` that loads it relates every test module of its folder.
End-to-end tests of other code that reach it only through a solve (an input check, a pick inside preprocess) are
not found; prove the LP effect of a model change with ``tools/lp_snapshot.py``.  A changed module that relates to no
test is listed (stderr) so the gap is visible.

Usage::

    python tools/related_tests.py                       # files changed against HEAD (+ untracked)
    python tools/related_tests.py --base main           # files changed since the merge base with main
    python tools/related_tests.py flextool/engine/model/_online.py
    python tools/related_tests.py flextool/engine/solve/_region_filter   # a directory: its .py files
    python tools/related_tests.py --run                 # run them: pytest -n 8 -q --tb=short

Each line is ``<seconds in CI> <test module>``, slowest last (seconds from ``tests/ci_durations.json``; ``?``
when the module has no entry yet).  ``--run`` leaves out modules over ``HEAVY_SECONDS`` (run single tests of
those with ``<module>::<test>``) unless ``--include-heavy``.
"""

from __future__ import annotations

import argparse
import ast
import functools
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parent.parent
TOOLS = REPO / "tools"
HEAVY_SECONDS = 300.0


def _git_lines(*args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8", check=True)
    return [line for line in out.stdout.splitlines() if line]


def changed_files(base: str | None) -> list[str]:
    if base:
        return _git_lines("diff", "--name-only", f"{base}...HEAD") + _git_lines("diff", "--name-only", "HEAD")
    return (_git_lines("diff", "--name-only", "HEAD")
            + _git_lines("ls-files", "--others", "--exclude-standard"))


def module_name(rel: str) -> str | None:
    if not rel.endswith(".py") or not rel.startswith(("flextool/", "flextool_")):
        return None
    parts = rel[:-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def tool_module_name(rel: str) -> str | None:
    """The name a tool of ``tools/`` is imported by once ``tools/`` is on ``sys.path``
    (``tools/lp_snapshot_fixtures/_common.py`` -> ``lp_snapshot_fixtures._common``); None for another file."""
    if not rel.endswith(".py") or not rel.startswith("tools/"):
        return None
    parts = rel[len("tools/"):-3].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or None


@functools.cache
def formulation() -> ModuleType:
    """``flextool/docs_build/formulation.py`` of this checkout, loaded by path (importing the ``flextool`` package
    would cost a second)."""
    name = "_related_tests_formulation"
    spec = importlib.util.spec_from_file_location(name, REPO / "flextool" / "docs_build" / "formulation.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module      # dataclasses look their module up while it executes
    spec.loader.exec_module(module)
    return module


@functools.cache
def _facts(path: Path) -> tuple[tuple, frozenset[str]]:
    """One walk of the file at *path*: its imports ``(level, module, names)`` and its string constants."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return (), frozenset()
    imports: list[tuple[int, str, tuple[str, ...]]] = []
    constants: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports += [(0, a.name, ()) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports.append((node.level, node.module or "", tuple(a.name for a in node.names)))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            constants.add(node.value)
    return tuple(imports), frozenset(constants)


def imported_modules(path: Path, package: str = "") -> set[str]:
    """The modules the file at *path* imports by name; a relative import is resolved against *package* (the package
    the file is in; empty: relative imports are left out)."""
    names: set[str] = set()
    for level, module, members in _facts(path)[0]:
        if level == 0:
            base = module
        elif package and level - 1 < len(parts := package.split(".")):
            base = ".".join(parts[:len(parts) - level + 1] + ([module] if module else []))
        else:
            continue
        if not base:
            continue
        names.add(base)
        names.update(f"{base}.{m}" for m in members)
    return names


def string_constants(path: Path) -> set[str]:
    return set(_facts(path)[1])


def equation_names(path: Path) -> set[str]:
    """Every name of every ``EQ.`` header in the source file at *path* (``formulation.parse_headers``)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return set()
    if "EQ." not in text:
        return set()
    return {n for h in formulation().parse_headers(text, path.as_posix(), "") if h.kind == "EQ" for n in h.names}


def names_an_equation(constants: set[str], equations: set[str]) -> bool:
    """A string constant is one of *equations* or one of them followed by ``[`` (an LP row name)."""
    return bool(constants & equations) or any(c.partition("[")[0] in equations for c in constants if "[" in c)


def _facade_modules(package: str) -> set[str]:
    """The modules of ``package`` that its ``__init__.py`` imports, directly or through other modules of it."""
    pkg_dir = REPO.joinpath(*package.split("."))
    seen: set[str] = set()
    todo = [pkg_dir / "__init__.py"]
    while todo:
        for name in imported_modules(todo.pop()):
            if name.startswith(package + ".") and name not in seen:
                path = REPO.joinpath(*name.split(".")).with_suffix(".py")
                if path.is_file():
                    seen.add(name)
                    todo.append(path)
    return seen


def _importers_in_package(package: str, module: str) -> set[str]:
    """The modules of ``package`` that import ``module``, directly or through other modules of it."""
    pkg_dir = REPO.joinpath(*package.split("."))
    imports = {f"{package}.{p.stem}": imported_modules(p) for p in pkg_dir.glob("*.py") if p.stem != "__init__"}
    seen: set[str] = set()
    todo = [module]
    while todo:
        target = todo.pop()
        for name, names in imports.items():
            if target in names and name not in seen and name != module:
                seen.add(name)
                todo.append(name)
    return seen


@functools.cache
def _tool_imports() -> dict[str, set[str]]:
    """``{tool module: the modules it imports}`` over every ``.py`` under ``tools/``."""
    out: dict[str, set[str]] = {}
    for path in TOOLS.rglob("*.py"):
        name = tool_module_name(path.relative_to(REPO).as_posix())
        if name is None or "__pycache__" in path.parts:
            continue
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        out[name] = imported_modules(path, package)
    return out


def _tool_targets(module: str) -> set[str]:
    """*module* and the tools that import it, directly or through other tools."""
    imports = _tool_imports()
    seen = {module}
    todo = [module]
    while todo:
        target = todo.pop()
        for name, names in imports.items():
            if name not in seen and (target in names or any(n.startswith(target + ".") for n in names)):
                seen.add(name)
                todo.append(name)
    return seen


def expand_dirs(files: list[str]) -> list[str]:
    """``files`` with each directory (``flextool/engine/solve/_region_filter``) replaced by the ``.py`` files under it."""
    out: list[str] = []
    for f in files:
        path = REPO / f
        if path.is_dir():
            out += sorted(p.relative_to(REPO).as_posix() for p in path.rglob("*.py") if "__pycache__" not in p.parts)
        else:
            out.append(f)
    return out


@functools.cache
def _test_texts() -> dict[str, str]:
    """``{test module or conftest (repo-relative): its text}``."""
    out: dict[str, str] = {}
    for path in (REPO / "tests").rglob("*.py"):
        if path.name.startswith("test_") or path.name == "conftest.py":
            try:
                out[path.relative_to(REPO).as_posix()] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
    return out


def _flextool_targets(module: str) -> set[str]:
    targets = {module}
    package = module.rpartition(".")[0]
    if package and (REPO.joinpath(*package.split(".")) / "__init__.py").is_file() \
            and module in _facade_modules(package):
        targets.add(package)
        targets |= _importers_in_package(package, module)
    return targets


def _loads_tool(rel: str, text: str, tools: set[str]) -> bool:
    """Whether the test file *rel* loads one of the tool modules *tools*: imports it, or (naming ``tools``) holds a
    string constant ``<name>``, ``<name>.py`` or ``tools/<name>.py`` of a top-level tool."""
    path = REPO / rel
    if imported_modules(path) & tools:
        return True
    if "tools" not in text:
        return False
    loads = {form for t in tools if "." not in t for form in (t, f"{t}.py", f"tools/{t}.py")}
    return bool(string_constants(path) & loads)


def _may_import(text: str, targets: set[str]) -> bool:
    """Whether *text* can import one of the dotted *targets*: it holds ``a.b.c``, or ``a.b`` and ``c`` (``from a.b
    import c``)."""
    for t in targets:
        parent, _, tail = t.rpartition(".")
        if t in text or (parent and parent in text and tail in text):
            return True
    return False


def _related_one(rel: str) -> set[str]:
    """The test modules related to the one changed file *rel*."""
    path = REPO / rel
    if rel.startswith("tests/"):
        return {rel} if path.name.startswith("test_") and path.exists() else set()
    texts = _test_texts()
    found: set[str] = set()
    if (tool := tool_module_name(rel)) is not None:
        tools = _tool_targets(tool)
        for test, text in texts.items():
            if _may_import(text, tools) and _loads_tool(test, text, tools):
                if test.endswith("/conftest.py"):
                    folder = test.rpartition("/")[0] + "/"
                    found |= {t for t in texts if t.startswith(folder) and not t.endswith("/conftest.py")}
                else:
                    found.add(test)
        return found
    module = module_name(rel)
    if module is None:
        return set()
    targets = _flextool_targets(module)
    equations = equation_names(path)
    for test, text in texts.items():
        if test.endswith("/conftest.py") or not (_may_import(text, targets) or any(n in text for n in equations)):
            continue
        test_path = REPO / test
        if (imported_modules(test_path) & targets
                or (equations and names_an_equation(string_constants(test_path), equations))):
            found.add(test)
    return found


def related(files: list[str]) -> list[str]:
    return sorted(set().union(*(_related_one(f) for f in expand_dirs(files))))


def unrelated(files: list[str]) -> list[str]:
    """The changed source modules (``flextool`` and ``tools/`` Python files) that relate to no test module."""
    return [f for f in expand_dirs(files)
            if (module_name(f) or tool_module_name(f)) and (REPO / f).is_file() and not _related_one(f)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="changed files or directories (default: git diff against HEAD + untracked)")
    ap.add_argument("--base", help="also include commits since the merge base with this ref")
    ap.add_argument("--run", action="store_true", help="run the related modules with pytest -n 8")
    ap.add_argument("--include-heavy", action="store_true", help=f"--run also modules over {HEAVY_SECONDS:.0f} s")
    args = ap.parse_args(argv)
    files = args.files or changed_files(args.base)
    tests = related(files)
    recorded = json.loads((REPO / "tests" / "ci_durations.json").read_text(encoding="utf-8"))["modules"]
    durations = {module: sum(seconds.values()) for module, seconds in recorded.items()}
    tests.sort(key=lambda t: durations.get(t, 0.0))
    heavy = {t for t in tests if durations.get(t, 0.0) > HEAVY_SECONDS}
    for t in tests:
        sec = durations.get(t)
        print(f"{'?' if sec is None else f'{sec:.0f}':>6} {t}{'  (heavy: run single tests)' if t in heavy else ''}")
    gaps = unrelated(files)
    if gaps:
        print("no test relates to these changed modules (prove them end to end: tools/lp_snapshot.py, the scenario "
              "tests):", *gaps, sep="\n  ", file=sys.stderr)
    if not tests:
        print("no related test modules", file=sys.stderr)
        return 0
    if not args.run:
        return 0
    to_run = tests if args.include_heavy else [t for t in tests if t not in heavy]
    skipped = [] if args.include_heavy else [t for t in tests if t in heavy]
    code = 0
    if to_run:
        cmd = [sys.executable, "-m", "pytest", "-n", "8", "-q", "--tb=short"]
        if any(t.startswith("tests/csv_reload/") for t in to_run):
            # The opt-in csv_reload tests run only when -m names them (tests/csv_reload/conftest.py).
            cmd += ["-m", "csv_reload or not (csv_reload or axis_enums or commercial_shim)"]
        sys.stdout.flush()  # the list before pytest's output
        code = subprocess.call([*cmd, *to_run], cwd=REPO)
    if skipped:
        print("NOT RUN (heavy; run the tests of these that your change reaches, <module>::<test>, or --include-heavy):",
              *skipped, sep="\n  ", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
