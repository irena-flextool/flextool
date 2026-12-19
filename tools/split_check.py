"""Prove that splitting a module into several moved code and changed none of it.

The old modules are read from git (``REV:PATH``), the new ones from the working tree (files or folders)::

    python tools/split_check.py --old BASE:flextool/engine/model/core.py flextool/engine/model/core [--import-check]

(``--old`` once per old module, e.g. SPLIT-1 moved ``db_migration.py`` and ``v84_branching.py`` from 9605e9dd.)
A tool split into modules it imports from its own folder through ``sys.path`` is checked with ``--root tools``.

Checked, each failure printed and counted (exit code 1 when any; ``--accept REGEX`` lists a failure reviewed and
accepted on purpose instead of counting it — name each one in the split's spec):

1. Every top-level statement of the old modules (definitions, assignments, ``if`` blocks) is in the new modules
   exactly once with the same ``ast.dump`` (decorators included, positions excluded).  The new modules add nothing
   else but imports, ``if TYPE_CHECKING:`` import blocks, module docstrings and ``__all__``.  An import, at the top
   level or inside a body, is compared by the name it binds and the absolute target it reads (relative imports
   resolved against the package of the module holding it); an import of one of the old (new) modules themselves
   is compared by what it resolves to (check 2).  Module docstrings are not compared.
2. Every global name a moved statement reads (annotations included: dataclasses and ``get_type_hints`` read them)
   resolves in its new module to what it resolved to in the old one: the same old statement (followed through
   imports between the new modules and star imports, which bind ``__all__`` or the public names), the same outside
   object (a different dotted path passes when both import to the identical object; ``import a.b`` is not
   ``import a``), the same builtin.  Module-level code (assignments, decorators, default values, class bodies up to
   the class's own binding) sees the bindings made before it; function bodies and annotations see the module's
   last binding.  ``__name__`` / ``__file__`` / … are the module's own, so a moved reader of them fails
   (``pkg/__main__.py`` counts as ``pkg`` for ``__name__``: ``python -m pkg`` runs it as it ran the old
   ``if __name__ == '__main__'`` block).  A new module stands for the old one of its dotted name, or for the old
   module it holds all statements of.  A name an old function rebinds with ``global`` (an assignment, an import, a
   def) is used — read, written, defined, imported or re-exported — in one new module only: an import elsewhere
   holds a stale copy.  A name callers patch on an old module (``monkeypatch.setattr``, ``mock.patch``, an
   attribute assignment) is read by moved code in the module of the old name only.
3. Imports and names kept: every top-level import binding of an old module is bound to the same object in some new
   module; every name of an old module's ``__all__``, and every name the other tracked modules of the repository
   take from it (``from D import x``, ``D.x``, an alias from ``import_module``; submodules of the new package
   aside), resolves in the new module with the old module's dotted name (which must exist) to the same thing; a
   new module holding statements of an old one has its ``__future__`` features.
4. Order: the statements a new module takes from one old module keep their old relative order; and, simulating
   the import of the new modules (from the ones with the old modules' names, each in-set import executed where it
   stands, ``try`` / ``if`` bodies included), the statements with import-time effects of each old module run in
   their old order, in modules that import reaches, after the side-effect-only imports (no statement reads the
   name) that preceded them.  Effect-free (order free): undecorated ``def`` with such defaults, assignments of
   literals, names and containers of them, operators and builtin constructors of literals and of immutable
   constants, undecorated classes of such statements.
5. Extracted bodies: a new top-level function *g* that is not an old statement must replace a statement list of an
   old function exactly: the new function holds the call ``g(a, b)`` (a whole statement list, *g*'s parameters
   ``a, b``) where the old one held *g*'s body, statement for statement.  The body must read only its parameters and
   module-level names — no local of the old function (or of a class inside it), by Python's scope rules
   (comprehension variables and nested functions' locals are not *g*'s, a ``:=`` in a comprehension is), unless
   *g* binds it on every path before reading it (``x += 1`` and ``del x`` read) — assign nothing the rest of the
   old function reads, and hold no ``return`` / ``yield`` / ``break`` / ``continue`` / ``global`` that would act on
   the old function.  Its global reads are checked as in 2.
6. Every comment line of the old modules is in the new ones (extra comments are listed, not failed); a comment
   reworded on purpose is named with ``--allow-lost-comment REGEX`` (listed, not failed).
7. The top-level imports between the new modules have no cycle; with ``--import-check`` each new module imports.

8. Classes split into mixins (``--class [OLD.DOTTED:]NAME``): the class *NAME* of the old modules becomes the class
   of that name in the new modules plus mixin classes, the bases of it that are new classes (bound in its module
   directly or through imports between the new modules).  Its header (decorators, keywords, the old bases) is
   compared as a top-level statement with the mixins left out of the bases; the mixins come before every old base,
   have no bases, keywords or decorators of their own, and serve one class.  Every member (method, class
   attribute, nested class) of the old class body is in the new class or one mixin exactly once with the same
   ``ast.dump`` (decorators included, imports as in 1); nothing else is added but a docstring of a mixin; the
   class docstring stays.  A changed member is paired by name and reported at each innermost statement that
   differs (``at old line N``), so ``--accept`` can name one line and the rest of the member is still checked.
   The attribute lookup is as before: each name is defined in one of the classes only, so the MRO (the class,
   then its mixins, then the old bases) finds the old definition; ``super().x`` (zero-argument, or
   ``super(NAME, ...)``) must not now find a mixin's ``x``; a member in a mixin reads no ``__class__`` and uses no
   private ``__x`` name (mangled with the class name).  Each class keeps the old relative order of its members; a
   name a member reads in the class body (a decorator ``@x.setter``, a default) that an earlier member binds is in
   the same class.  The global reads of every member resolve in the module of its class as in 2 (import-time
   reads at the class statement; callers' patches as in 2), and the members with effects at class creation
   (decorators other than ``staticmethod`` / ``classmethod`` / ``property`` / an accessor of a class property and
   those named with ``--pure-decorator``; defaults and values that are not literals or names) run in their old
   order: a mixin's body runs when the import reaches its module, the class's own body last.  Changed by such a
   split, not checked: ``__qualname__`` / ``__module__`` of the moved members and ``vars(NAME)`` / ``NAME.__dict__``
   (the members live in the mixins), and code that reads a method's source file.

Not covered: dynamic access (``globals()[...]``, ``getattr(module, name)`` with a computed name); a function
called at import time before a later top-level import it reads (ruff E402 flags that layout); ``try`` /
``except ImportError`` import blocks are statements (one new module holds each).
"""
from __future__ import annotations

import argparse
import ast
import builtins
import copy
import importlib
import io
import re
import subprocess
import sys
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_BUILTINS = set(dir(builtins))
_LIST_FIELDS = ("body", "orelse", "finalbody")
_DUNDERS = {"__name__", "__file__", "__package__", "__spec__", "__loader__", "__path__", "__doc__", "__cached__"}
_COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_UNRESOLVED = object()


# --- modules and their top-level bindings ------------------------------------------------------------------------

@dataclass
class _Binding:
    pos: int            # index of the binding statement in the module body
    name: str
    kind: str           # "def" (a statement of the module), "mod" (import a.b), "from" (from m import x), "star"
    target: str         # "mod": the module; "from" / "star": the absolute module
    attr: str           # "from": the imported name
    node: ast.stmt


@dataclass
class _Mod:
    key: str | Path     # the old spec or the new file
    dotted: str
    is_pkg: bool
    file: str           # the path a moved reader of __file__ sees
    tree: ast.Module
    bindings: list[_Binding] = field(default_factory=list)
    future: frozenset[str] = frozenset()
    all_names: set[str] | None = None      # the literal ``__all__``, if any
    pos: dict[int, int] = field(default_factory=dict)

    @property
    def package(self) -> str:
        return self.dotted if self.is_pkg else self.dotted.rpartition(".")[0]


def _absolute(node: ast.ImportFrom, package: str) -> str:
    if not node.level:
        return node.module or ""
    parts = package.split(".") if package else []
    base = parts[:len(parts) - (node.level - 1)] if node.level - 1 <= len(parts) else []
    return ".".join(base + ([node.module] if node.module else []))


def _make_mod(key: str | Path, dotted: str, is_pkg: bool, file: str, tree: ast.Module) -> _Mod:
    mod = _Mod(key, dotted, is_pkg, file, tree)
    future: set[str] = set()
    for pos, top in enumerate(tree.body):
        mod.pos[id(top)] = pos
        for n in (top.body if _is_import_block(top) else [top]):
            if isinstance(n, ast.Import):
                for a in n.names:   # ``import a.b`` binds ``a`` and loads ``a.b``: attr keeps the full name
                    target = a.name if a.asname else a.name.split(".")[0]
                    mod.bindings.append(_Binding(pos, _bound(a, plain=True), "mod", target, a.name, n))
            elif isinstance(n, ast.ImportFrom):
                absmod = _absolute(n, mod.package)
                if absmod == "__future__":
                    future.update(a.name for a in n.names)
                    continue
                for a in n.names:
                    if a.name == "*":
                        mod.bindings.append(_Binding(pos, "*", "star", absmod, "", n))
                    else:
                        mod.bindings.append(_Binding(pos, _bound(a), "from", absmod, a.name, n))
            else:
                for name in sorted(_binds(_scope_nodes([n])[0])):
                    mod.bindings.append(_Binding(pos, name, "def", "", "", n))
                if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["__all__"]:
                    try:
                        mod.all_names = set(ast.literal_eval(n.value))
                    except ValueError:
                        mod.all_names = None
    mod.future = frozenset(future)
    return mod


def _is_import_block(n: ast.stmt) -> bool:
    """``if TYPE_CHECKING:`` holding only imports: compared as imports (each new module may need its own)."""
    return (isinstance(n, ast.If) and not n.orelse and ast.unparse(n.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING")
            and all(isinstance(x, (ast.Import, ast.ImportFrom)) for x in n.body))


def _old_mod(spec: str, text: str, root: Path = ROOT) -> _Mod:
    path = Path(spec.split(":", 1)[-1])
    rel = (ROOT / path).resolve()
    parts = list((rel.relative_to(root.resolve()) if rel.is_relative_to(root.resolve()) else path)
                 .with_suffix("").parts)
    is_pkg = parts[-1] == "__init__"
    return _make_mod(spec, ".".join(parts[:-1] if is_pkg else parts), is_pkg, path.as_posix(), ast.parse(text))


def _new_mod(f: Path, text: str, root: Path) -> _Mod:
    rf = f.resolve()
    file = rf.relative_to(ROOT).as_posix() if rf.is_relative_to(ROOT) else rf.as_posix()
    return _make_mod(f, _dotted(f, root), f.name == "__init__.py", file, ast.parse(text))


# --- statement comparison ----------------------------------------------------------------------------------------

class _NormImports(ast.NodeTransformer):
    """Imports compared by the name they bind and the absolute target they read.  A target among the modules of
    the same side (*inset*: old or new) is written ``<in-set>``: what it binds is compared by resolution (check 2),
    as the module paths differ by the split itself."""

    def __init__(self, package: str, inset: set[str]) -> None:
        self.package, self.inset = package, inset

    def visit_Import(self, node: ast.Import) -> ast.AST:
        if all("=" in a.name for a in node.names):     # normalised already (an extracted body)
            return node
        return ast.Import(names=[ast.alias(name=f"{_bound(a, plain=True)}=import "
                                                f"{'<in-set>' if a.name in self.inset else a.name}")
                                 for a in node.names])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        absmod = _absolute(node, self.package)
        return ast.Import(names=[ast.alias(name=f"{_bound(a)}=from "
                                                f"{'<in-set>' if _from_in_set(absmod, a.name, self.inset) else absmod}"
                                                f" import {a.name}")
                                 for a in node.names])


def _from_in_set(absmod: str, attr: str, inset: set[str]) -> bool:
    return absmod in inset or f"{absmod}.{attr}" in inset


def _bound(alias: ast.alias, plain: bool = False) -> str:
    if alias.asname:
        return alias.asname
    return alias.name.split(".")[0] if plain else alias.name


def _dump(node: ast.AST, package: str, inset: set[str]) -> str:
    return ast.dump(_NormImports(package, inset).visit(copy.deepcopy(node)))


def _is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _units(tree: ast.Module) -> list[ast.stmt]:
    """Top-level statements other than imports and the module docstring."""
    body = tree.body[1:] if tree.body and _is_docstring(tree.body[0]) else tree.body
    return [n for n in body if not isinstance(n, (ast.Import, ast.ImportFrom)) and not _is_import_block(n)]


def _comments(text: str) -> Counter:
    out: Counter = Counter()
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.COMMENT:
            out[tok.string.strip()] += 1
    return out


def _git_show(spec: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", spec], check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def _new_files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        path = (ROOT / p) if not Path(p).is_absolute() else Path(p)
        out.extend(sorted(path.rglob("*.py")) if path.is_dir() else [path])
    return out


# --- scopes (Python's rules, from the AST: symtable merges inlined comprehensions from 3.12 on) -----------------

def _scope_nodes(nodes: list[ast.AST], anns: list[ast.AST] | None = None) -> tuple[list[ast.AST], list[ast.AST]]:
    """The nodes of *nodes* evaluated in their own scope, and the nested scopes (functions, lambdas, classes,
    comprehensions) whose defaults, decorators, bases and first iterable belong to it.  Annotations are left out
    of both; with *anns* they are collected there.  A walrus target inside a comprehension binds in this scope."""
    own: list[ast.AST] = []
    subs: list[ast.AST] = []
    stack = list(reversed(nodes))
    while stack:
        n = stack.pop()
        if isinstance(n, (*_FUNCS, ast.Lambda)):
            if not isinstance(n, ast.Lambda):
                own.append(n)
                stack.extend(n.decorator_list)
                if anns is not None:
                    a = n.args
                    anns.extend(x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs
                                + [v for v in (a.vararg, a.kwarg) if v] if x.annotation is not None)
                    anns.extend([n.returns] if n.returns is not None else [])
            stack.extend(n.args.defaults + [d for d in n.args.kw_defaults if d is not None])
            subs.append(n)
        elif isinstance(n, ast.ClassDef):
            own.append(n)
            stack.extend(n.decorator_list + n.bases + [k.value for k in n.keywords])
            subs.append(n)
        elif isinstance(n, _COMPS):
            stack.append(n.generators[0].iter)
            own.extend(_walrus_targets(n))
            subs.append(n)
        elif isinstance(n, ast.AnnAssign):
            own.append(n)
            stack.extend([n.target] + ([n.value] if n.value else []))
            if anns is not None:
                anns.append(n.annotation)
        else:
            own.append(n)
            stack.extend(reversed(list(ast.iter_child_nodes(n))))
    return own, subs


def _walrus_targets(comp: ast.AST) -> list[ast.Name]:
    """The ``:=`` targets inside the comprehension *comp* (and its nested comprehensions): they bind outside it."""
    out: list[ast.Name] = []
    stack = list(ast.iter_child_nodes(comp))
    while stack:
        x = stack.pop()
        if isinstance(x, (*_FUNCS, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(x, ast.NamedExpr):
            out.append(x.target)
        stack.extend(ast.iter_child_nodes(x))
    return out


def _ann_reads(anns: list[ast.AST], visible: set[str], out: _Reads) -> None:
    """Annotations are read when inspected (dataclasses, typing.get_type_hints): at call time."""
    for a in anns:
        for x in ast.walk(a):
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id not in visible:
                out.add(x.id, False)


def _binds(own: list[ast.AST]) -> set[str]:
    out: set[str] = set()
    for x in own:
        if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del)):
            out.add(x.id)
        elif isinstance(x, (*_FUNCS, ast.ClassDef)):
            out.add(x.name)
        elif isinstance(x, (ast.Import, ast.ImportFrom)):
            out.update(_bound(a, plain=isinstance(x, ast.Import)) for a in x.names if a.name != "*")
        elif isinstance(x, ast.ExceptHandler) and x.name:
            out.add(x.name)
        elif isinstance(x, (ast.MatchAs, ast.MatchStar)) and x.name:
            out.add(x.name)
        elif isinstance(x, ast.MatchMapping) and x.rest:
            out.add(x.rest)
    return out


@dataclass
class _Reads:
    reads: dict[str, bool] = field(default_factory=dict)    # global name -> read at import time (else call time)
    global_writes: set[str] = field(default_factory=set)
    func_locals: set[str] = field(default_factory=set)      # names local to a function or class scope inside

    def add(self, name: str, import_time: bool) -> None:
        self.reads[name] = self.reads.get(name, False) or import_time


def _comp_parts(n: ast.AST) -> list[ast.AST]:
    gens = n.generators
    elts = [n.key, n.value] if isinstance(n, ast.DictComp) else [n.elt]
    return elts + [g.target for g in gens] + [i for g in gens for i in g.ifs] + [g.iter for g in gens[1:]]


def _scope(n: ast.AST, enclosing: set[str], import_time: bool, out: _Reads) -> None:
    """Record the global reads and ``global`` writes of the nested scope *n*."""
    if isinstance(n, (*_FUNCS, ast.Lambda)):
        a = n.args
        params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [v for v in (a.vararg, a.kwarg) if v]}
        anns: list[ast.AST] = []
        own, subs = _scope_nodes(n.body if isinstance(n.body, list) else [n.body], anns)
        gdecl = {x for s in own if isinstance(s, ast.Global) for x in s.names}
        nldecl = {x for s in own if isinstance(s, ast.Nonlocal) for x in s.names}
        local = (_binds(own) | params) - gdecl - nldecl
        out.func_locals |= local
        visible, import_time = enclosing | local | nldecl, False
        for x in own:
            if isinstance(x, ast.Name):
                if isinstance(x.ctx, ast.Load) and (x.id in gdecl or x.id not in visible):
                    out.add(x.id, False)
                elif x.id in gdecl:
                    out.global_writes.add(x.id)
                    out.add(x.id, False)
            elif _binds([x]) & gdecl:      # ``global np; import numpy as np``, a def or class of a global name
                out.global_writes |= _binds([x]) & gdecl
        _ann_reads(anns, visible, out)
    elif isinstance(n, ast.ClassDef):
        bound: set[str] = set()
        subs = []
        for stmt in n.body:    # a class body reads a name it binds later from the module
            anns = []
            own, sub = _scope_nodes([stmt], anns)
            for x in own:
                if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id not in bound | enclosing:
                    out.add(x.id, import_time)
            _ann_reads(anns, enclosing, out)
            bound |= _binds(own)
            subs += sub
        out.func_locals |= bound
        visible = enclosing
    else:
        own, subs = _scope_nodes(_comp_parts(n))
        local = _binds(own) - {t.id for t in _walrus_targets(n)}
        for x in own:
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load) and x.id not in local | enclosing:
                out.add(x.id, import_time)
        visible = enclosing | local
    for s in subs:
        _scope(s, visible, import_time and not isinstance(s, (*_FUNCS, ast.Lambda)), out)


def _reads(stmt: ast.stmt) -> _Reads:
    """The global names the top-level statement *stmt* reads."""
    out = _Reads()
    anns: list[ast.AST] = []
    own, subs = _scope_nodes([stmt], anns)
    for x in own:
        if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load):
            out.add(x.id, True)
    _ann_reads(anns, set(), out)
    for s in subs:
        _scope(s, set(), not isinstance(s, (*_FUNCS, ast.Lambda)), out)
    return out


# --- resolution --------------------------------------------------------------------------------------------------

class _Resolver:
    """Canonical values of global names: ``("def", spec, i)`` for an old statement, ``("new", file, line)`` for a
    new statement that is not an old one, ``("ext", dotted)``, ``("module", dotted)`` for a module of the set,
    ``("builtin", name)``, ``("dunder", name, module)``, ``("missing", name)``."""

    def __init__(self, mods: list[_Mod], ident: dict[int, tuple[str, int]],
                 module_id: dict[str, str] | None = None) -> None:
        self.mods = {m.dotted: m for m in mods}
        self.ident = ident
        self.module_id = module_id or {d: d for d in self.mods}

    def resolve(self, mod: _Mod, name: str, before: int | None = None, seen: frozenset = frozenset()) -> tuple:
        cands = [b for b in mod.bindings if before is None or b.pos < before]
        for b in reversed(cands):
            if b.name == name:
                return self.binding(mod, b, seen)
            if b.kind == "star" and (b.target, name) not in seen and self._star_binds(b.target, name):
                t = self.mods.get(b.target)
                return ("ext", f"{b.target}.{name}") if t is None else self.resolve(t, name, None,
                                                                                     seen | {(t.dotted, name)})
        if name in _DUNDERS:   # ``python -m pkg`` runs pkg/__main__.py as the old module ran: one __name__ test
            return ("dunder", name, mod.file if name == "__file__" else mod.dotted.removesuffix(".__main__"))
        return ("builtin", name) if name in _BUILTINS else ("missing", name)

    def _star_binds(self, target: str, name: str) -> bool:
        """``from target import *`` binds *name*: in ``__all__``, or without one a public name of the module."""
        t = self.mods.get(target)
        if t is not None:
            if t.all_names is not None:
                return name in t.all_names
            return not name.startswith("_") and any(x.name == name and x.kind != "star" for x in t.bindings)
        obj = _ext_obj(target)
        if obj is _UNRESOLVED:
            return False
        names = getattr(obj, "__all__", None)
        return name in names if names is not None else not name.startswith("_") and hasattr(obj, name)

    def binding(self, mod: _Mod, b: _Binding, seen: frozenset = frozenset()) -> tuple:
        if b.kind == "def":
            if id(b.node) in self.ident:
                return ("def", *self.ident[id(b.node)])
            return ("new", str(mod.key), b.node.lineno)
        if b.kind == "mod":
            if b.target in self.mods:
                return ("module", self.module_id[b.target])
            return ("ext", b.target) if b.attr in (b.target, "") else ("ext", b.target, f"import {b.attr}")
        full = f"{b.target}.{b.attr}"
        t = self.mods.get(b.target)
        if t is not None and any(x.name == b.attr for x in t.bindings) and (t.dotted, b.attr) not in seen:
            return self.resolve(t, b.attr, None, seen | {(t.dotted, b.attr)})
        if full in self.mods:
            return ("module", self.module_id[full])
        return ("ext", full) if t is None else ("missing", full)

    def nested_imports(self, node: ast.AST, mod: _Mod) -> Counter:
        """``(bound name, canonical value)`` of the imports inside *node* that read a module of the set."""
        out: Counter = Counter()
        for x in ast.walk(node):
            if isinstance(x, ast.Import):
                for a in x.names:
                    if a.name in self.mods:
                        target = a.name if a.asname else a.name.split(".")[0]
                        out[(_bound(a, plain=True), self.binding(mod, _Binding(0, "", "mod", target, "", x)))] += 1
            elif isinstance(x, ast.ImportFrom):
                absmod = _absolute(x, mod.package)
                for a in x.names:
                    if _from_in_set(absmod, a.name, set(self.mods)):
                        out[(_bound(a), self.binding(mod, _Binding(0, "", "from", absmod, a.name, x)))] += 1
        return out


_EXT_CACHE: dict[str, object] = {}


def _ext_obj(dotted: str) -> object:
    if dotted not in _EXT_CACHE:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        try:
            obj = importlib.import_module(dotted)
        except Exception:   # noqa: BLE001 — not a module: an attribute of one
            mod, _, attr = dotted.rpartition(".")
            try:
                obj = getattr(importlib.import_module(mod), attr) if mod else _UNRESOLVED
            except Exception:   # noqa: BLE001 — unresolvable: never identical
                obj = _UNRESOLVED
        _EXT_CACHE[dotted] = obj
    return _EXT_CACHE[dotted]


def _same(a: tuple, b: tuple) -> bool:
    if a == b:
        return True
    if a[0] == "ext" and b[0] == "ext" and a[2:] == b[2:]:
        oa, ob = _ext_obj(a[1]), _ext_obj(b[1])
        return oa is ob and oa is not _UNRESOLVED
    return False


def _fmt(c: tuple) -> str:
    if c[0] == "def":
        return f"{c[1]} statement {c[2]}"
    if c[0] == "new":
        return f"the new statement {c[1]}:{c[2]}"
    if c[0] == "dunder":
        return f"{c[1]} of {c[2]}"
    if c[0] in ("missing", "module"):
        return f"{c[0]} {c[1]}"
    return c[1] if len(c) == 2 else f"{c[1]} ({c[2]})"


# --- extraction --------------------------------------------------------------------------------------------------

def _call_target(stmts: list[ast.stmt], extracted: dict[str, ast.FunctionDef]) -> str | None:
    """The extracted function *stmts* is exactly a call of (with its parameter names as arguments), else None."""
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Expr) or not isinstance(stmts[0].value, ast.Call):
        return None
    call = stmts[0].value
    if not isinstance(call.func, ast.Name) or call.func.id not in extracted or call.keywords:
        return None
    params = [a.arg for a in extracted[call.func.id].args.args]
    if [a.id if isinstance(a, ast.Name) else None for a in call.args] != params:
        return None
    return call.func.id


def _substitute(node: ast.AST, extracted: dict[str, ast.FunctionDef], used: list[str]) -> ast.AST:
    """*node* with each statement list that calls an extracted function replaced by that function's body."""
    node = copy.deepcopy(node)
    for sub in ast.walk(node):
        for fld in _LIST_FIELDS:
            stmts = getattr(sub, fld, None)
            if isinstance(stmts, list):
                name = _call_target(stmts, extracted)
                if name is not None:
                    used.append(name)
                    setattr(sub, fld, copy.deepcopy(extracted[name].body))
    return node


def _loads(nodes: list[ast.AST]) -> set[str]:
    return {x.id for n in nodes for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)}


def _escapes(stmts: list[ast.stmt]) -> list[str]:
    """``return`` / ``yield`` / ``break`` / ``continue`` / ``global`` of *stmts* that act outside them."""
    found: list[str] = []

    def walk(node: ast.AST, in_loop: bool) -> None:
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            if isinstance(ch, (ast.Return, ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal)):
                found.append(f"{type(ch).__name__} at line {ch.lineno}")
            if isinstance(ch, (ast.Break, ast.Continue)) and not in_loop:
                found.append(f"{type(ch).__name__} at line {ch.lineno}")
            walk(ch, in_loop or isinstance(ch, (ast.For, ast.AsyncFor, ast.While)))
    walk(ast.Module(body=stmts, type_ignores=[]), False)
    return found


def _check_extraction(old: ast.stmt, new: ast.stmt, names: list[str], extracted: dict[str, ast.FunctionDef],
                      errors: list[str]) -> None:
    if not isinstance(old, _FUNCS):
        errors.append(f"{', '.join(names)}: extracted from {type(old).__name__} at old line {old.lineno}, "
                      "not from a function")
        return
    old_reads = _Reads()
    _scope(old, set(), False, old_reads)
    old_locals = old_reads.func_locals
    rest_loads = _loads([new])
    for name in names:
        g = extracted[name]
        params = {a.arg for a in g.args.args}
        own, _ = _scope_nodes(g.body)
        gdecl = {x for s in own if isinstance(s, ast.Global) for x in s.names}
        stores = _binds(own) - gdecl
        free = set(_reads(g).reads) - {name}
        free |= {x for x in stores & old_locals if not _bound_before_read(g.body, x)}
        if free & old_locals:
            errors.append(f"{name}: reads locals of {old.name}: {sorted(free & old_locals)}")
        if (stores - params) & (rest_loads | old_locals - stores):
            clash = sorted((stores - params) & (rest_loads | old_locals - stores))
            errors.append(f"{name}: assigns names the rest of {old.name} uses: {clash}")
        if stores & params:
            errors.append(f"{name}: assigns its parameters {sorted(stores & params)}")
        for esc in _escapes(g.body):
            errors.append(f"{name}: {esc} would act on {old.name}")
        if g.decorator_list or g.args.defaults or g.args.kwonlyargs or g.args.vararg or g.args.kwarg \
                or g.args.posonlyargs:
            errors.append(f"{name}: not a plain function of positional parameters")


def _bound_before_read(body: list[ast.stmt], name: str) -> bool:
    """*name* is bound for sure before any read of it in the statements *body* (``x += 1``, ``del x`` and a read
    in a nested scope count as reads; a binding inside a block counts after it only when every path binds)."""
    def reads(nodes: list[ast.AST]) -> bool:
        stack = [n for n in nodes if n is not None]
        while stack:
            x = stack.pop()
            if isinstance(x, _COMPS) and name in _binds([t for g in x.generators for t in ast.walk(g.target)]):
                stack.append(x.generators[0].iter)      # the comprehension's own variable
                continue
            if isinstance(x, (*_FUNCS, ast.Lambda)):
                inner = _Reads()
                _scope(x, set(), False, inner)
                if name not in inner.reads:             # local there, or not read
                    stack.extend(x.args.defaults + [d for d in x.args.kw_defaults if d is not None])
                    stack.extend(getattr(x, "decorator_list", []))
                    continue
                return True
            if (isinstance(x, ast.Name) and x.id == name and isinstance(x.ctx, (ast.Load, ast.Del))) or (
                    isinstance(x, ast.AugAssign) and isinstance(x.target, ast.Name) and x.target.id == name):
                return True
            stack.extend(ast.iter_child_nodes(x))
        return False

    def ends(stmts: list[ast.stmt]) -> bool:
        """*stmts* never fall through to what follows them."""
        return bool(stmts) and isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break))

    def binds(nodes: list[ast.AST]) -> bool:
        return name in _binds([x for n in nodes if n is not None for x in ast.walk(n)])

    def scan(stmts: list[ast.stmt], bound: bool) -> tuple[bool, bool]:
        """(no read before a binding, bound after *stmts*)."""
        for st in stmts:
            if isinstance(st, (ast.Assign, ast.AnnAssign)):
                targets = st.targets if isinstance(st, ast.Assign) else [st.target]
                if not bound and reads([st.value] + [t for t in targets if not isinstance(t, ast.Name)]):
                    return False, bound
                bound = bound or (st.value is not None and binds(targets))
            elif isinstance(st, (ast.Import, ast.ImportFrom, *_FUNCS, ast.ClassDef)):
                if not bound and isinstance(st, (*_FUNCS, ast.ClassDef)) and reads([st]):
                    return False, bound
                bound = bound or name in _binds([st])
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                header = [st.iter] if isinstance(st, (ast.For, ast.AsyncFor)) else [st.test]
                if not bound and reads(header):
                    return False, bound
                inner = bound or (isinstance(st, (ast.For, ast.AsyncFor)) and binds([st.target]))
                if not (scan(st.body, inner)[0] and scan(st.orelse, bound)[0]):
                    return False, bound
            elif isinstance(st, ast.If):
                if not bound and reads([st.test]):
                    return False, bound
                ok_b, after_b = scan(st.body, bound)
                ok_o, after_o = scan(st.orelse, bound)
                if not (ok_b and ok_o):
                    return False, bound
                bound = (after_b or ends(st.body)) and (after_o or ends(st.orelse))
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                if not bound and reads([it.context_expr for it in st.items]):
                    return False, bound
                ok, bound = scan(st.body, bound or binds([it.optional_vars for it in st.items]))
                if not ok:
                    return False, bound
            elif isinstance(st, ast.Try) or type(st).__name__ == "TryStar":
                ok, after = scan(st.body, bound)
                handled = [scan(h.body, bound or h.name == name) for h in st.handlers]
                ok_e, after_e = scan(st.orelse, after)
                ok_f, after_f = scan(st.finalbody, bound)
                if not (ok and all(h[0] for h in handled) and ok_e and ok_f):
                    return False, bound
                bound = after_f or (after_e and all(h[1] or ends(h_st.body)
                                                    for h, h_st in zip(handled, st.handlers)))
            elif not bound and reads([st]):
                return False, bound
            elif binds([st]):
                bound = True
        return True, bound
    return scan(body, False)[0]


# --- imports between the new modules -----------------------------------------------------------------------------

def _in_set_imports(n: ast.stmt, mod: _Mod, dotted: set[str]) -> list[str]:
    """The modules of *dotted* the top-level statement *n* of *mod* imports when it runs (parent packages first)."""
    out: list[str] = []
    for t in _import_targets(n, mod):
        parts = t.split(".")
        for k in range(1, len(parts) + 1):
            p = ".".join(parts[:k])
            if p in dotted and p not in out:
                out.append(p)
    return out


def _import_targets(n: ast.stmt, mod: _Mod) -> list[str]:
    """The absolute modules (and ``from`` names) the module-level imports in *n* read, ``TYPE_CHECKING`` aside."""
    if _is_import_block(n):
        return []
    targets: list[str] = []
    for x in _scope_nodes([n])[0]:
        if isinstance(x, ast.Import):
            targets += [a.name for a in x.names]
        elif isinstance(x, ast.ImportFrom):
            absmod = _absolute(x, mod.package)
            targets += [absmod] + [f"{absmod}.{a.name}" for a in x.names]
    return targets


def _import_graph(mods: list[_Mod]) -> dict[str, set[str]]:
    dotted = {m.dotted for m in mods}
    graph: dict[str, set[str]] = defaultdict(set)
    for m in mods:
        for n in m.tree.body:
            graph[m.dotted].update(t for t in _in_set_imports(n, m, dotted)
                                   if t != m.dotted and not m.dotted.startswith(t + "."))
    return graph


def _dotted(f: Path, root: Path = ROOT) -> str:
    """The dotted module name of *f* (under *root*; elsewhere the parent folder and the file)."""
    f, root = f.resolve(), root.resolve()
    rel = f.relative_to(root) if f.is_relative_to(root) else f.relative_to(f.parents[1])
    parts = list(rel.with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    found, state = [], {}

    def visit(node: str, path: list[str]) -> None:
        state[node] = 1
        for nxt in sorted(graph.get(node, ())):
            if state.get(nxt) == 1:
                found.append(path[path.index(nxt):] + [nxt] if nxt in path else [node, nxt])
            elif nxt not in state:
                visit(nxt, path + [nxt])
        state[node] = 2
    for node in sorted(graph):
        if node not in state:
            visit(node, [node])
    return found


def _execution_order(mods: list[_Mod], first: set[str]) -> tuple[list[tuple[_Mod, ast.stmt]], set[str]]:
    """The top-level statements of *mods* in the order an import of the package runs them (starting from the
    modules named in *first*), and the modules that import reaches."""
    by = {m.dotted: m for m in mods}
    started: set[str] = set()
    order: list[tuple[_Mod, ast.stmt]] = []

    def run(d: str) -> None:
        parts = d.split(".")
        for k in range(1, len(parts)):
            parent = ".".join(parts[:k])
            if parent in by and parent not in started:
                run(parent)
        if d in started:
            return
        started.add(d)
        m = by[d]
        for n in m.tree.body:
            for t in _in_set_imports(n, m, set(by)):
                if t not in started:
                    run(t)
            order.append((m, n))
    for d in sorted(first & set(by)):
        run(d)
    reached = set(started)
    for m in sorted(mods, key=lambda m: str(m.key)):
        if m.dotted not in started:
            run(m.dotted)
    return order, reached


# --- classes split into mixins (``--class``) ---------------------------------------------------------------------

#: Decorators that only wrap the function they get: a member they decorate may run at its mixin's creation.
_PURE_DECORATORS = ("staticmethod", "classmethod", "property")
_ACCESSORS = ("setter", "getter", "deleter")


@dataclass
class _Member:
    """An old member of a split class and where it is now (*k*: index of the new class in the new MRO)."""
    old: ast.stmt
    index: int                  # position among the old class's members
    om: _Mod
    new: ast.stmt
    nm: _Mod
    f: Path
    k: int
    local: set[str] = field(default_factory=set)    # class-body names it reads at class creation


@dataclass
class _ClassSplit:
    name: str
    om: _Mod
    old_class: ast.ClassDef
    classes: list[tuple[Path, _Mod, ast.ClassDef]]  # the new class, then its mixins in MRO order
    members: list[_Member]


def _member_label(n: ast.stmt) -> str:
    names = sorted(_binds(_scope_nodes([n])[0]))
    return names[0] if len(names) == 1 else (", ".join(names) or ast.unparse(n)[:40])


def _blocks(n: ast.AST) -> list[str]:
    """The fields of *n* that hold statement lists (``body``, ``handlers``, ``cases`` …)."""
    return [k for k, v in ast.iter_fields(n) if isinstance(v, list) and v
            and all(isinstance(x, (ast.stmt, ast.excepthandler, ast.match_case)) for x in v)]


def _diff_lines(a: ast.AST, b: ast.AST, pa: str, pb: str, sa: set[str], sb: set[str],
                line: tuple[int, int] = (0, 0)) -> list[tuple[int, int]]:
    """``(old line, new line)`` of the innermost statements where the old *a* and the new *b* differ."""
    line = (getattr(a, "lineno", line[0]), getattr(b, "lineno", line[1]))
    if _dump(a, pa, sa) == _dump(b, pb, sb):
        return []
    blocks = _blocks(a)
    if type(a) is type(b) and blocks == _blocks(b) and all(len(getattr(a, k)) == len(getattr(b, k)) for k in blocks):
        ha, hb = copy.copy(a), copy.copy(b)
        for k in blocks:
            setattr(ha, k, [])
            setattr(hb, k, [])
        if _dump(ha, pa, sa) == _dump(hb, pb, sb):
            return [d for k in blocks for x, y in zip(getattr(a, k), getattr(b, k))
                    for d in _diff_lines(x, y, pa, pb, sa, sb, line)]
    return [line]


def _find_class(nm: _Mod, name: str, by_dotted: dict[str, _Mod],
                seen: frozenset = frozenset()) -> tuple[_Mod, ast.ClassDef] | None:
    """The class of the new modules that *name* binds in *nm* (followed through imports between them)."""
    b = next((x for x in reversed(nm.bindings) if x.name == name), None)
    if b is None or (nm.dotted, name) in seen:
        return None
    if b.kind == "def":
        return (nm, b.node) if isinstance(b.node, ast.ClassDef) and b.node.name == name else None
    if b.kind == "from" and b.target in by_dotted:
        return _find_class(by_dotted[b.target], b.attr, by_dotted, seen | {(nm.dotted, name)})
    return None


def _split_classes(classes: tuple[str, ...], olds: dict[str, _Mod], news: dict[Path, _Mod], old_set: set[str],
                   new_set: set[str], errors: list[str]) -> tuple[list[_ClassSplit], set[int]]:
    """Check 8, statement part: each class named in *classes* (``[old dotted:]Name``) is the new class of that
    name plus its mixins.  Its old and new class statements are cut to their headers in place (``class X(bases):
    pass``, the mixins left out of the bases), so that the module checks compare the headers; the members are
    paired here.  Returns the splits and the ids of the mixin class statements (not new statements)."""
    by_dotted = {m.dotted: m for m in news.values()}
    file_of = {m.dotted: f for f, m in news.items()}
    old_names = {b.name for om in olds.values() for b in om.bindings if b.kind == "def"}
    splits: list[_ClassSplit] = []
    mixin_ids: set[int] = set()
    for spec in classes:
        want, _, cname = spec.rpartition(":")
        found_old = [(om, n) for om in olds.values() if not want or om.dotted == want
                     for n in _units(om.tree) if isinstance(n, ast.ClassDef) and n.name == cname]
        found_new = [(f, nm, n) for f, nm in news.items()
                     for n in _units(nm.tree) if isinstance(n, ast.ClassDef) and n.name == cname]
        if len(found_old) != 1 or len(found_new) != 1:
            errors.append(f"--class {spec}: {len(found_old)} old and {len(found_new)} new classes of that name "
                          "(one each needed)")
            continue
        (om, oc), (f, nm, nc) = found_old[0], found_new[0]
        mixins: list[tuple[Path, _Mod, ast.ClassDef]] = []
        kinds: list[bool] = []
        for b in nc.bases:
            hit = _find_class(nm, b.id, by_dotted) if isinstance(b, ast.Name) else None
            is_mixin = hit is not None and hit[1].name not in old_names
            kinds.append(is_mixin)
            if is_mixin:
                mm, mc = hit
                if id(mc) in mixin_ids or any(mc is x[2] for x in mixins):
                    errors.append(f"{cname}: the mixin {mc.name} is a base more than once")
                    continue
                mixin_ids.add(id(mc))
                mixins.append((file_of[mm.dotted], mm, mc))
                if mc.bases or mc.keywords or mc.decorator_list or getattr(mc, "type_params", None):
                    errors.append(f"{cname}: the mixin {mc.name} has bases, keywords or decorators")
        if True in kinds and False in kinds and kinds.index(False) < len(kinds) - kinds[::-1].index(True) - 1:
            errors.append(f"{cname}: a mixin follows an old base; the old base would win the attribute lookup")
        if not mixins:
            errors.append(f"--class {spec}: the new class has no mixin among its bases")
        old_body, new_bodies = oc.body, [nc.body] + [mc.body for _, _, mc in mixins]
        oc.body = [ast.Pass()]
        nc.body = [ast.Pass()]
        nc.bases = [b for b, is_mixin in zip(nc.bases, kinds) if not is_mixin]
        classes_ = [(f, nm, nc)] + mixins
        old_doc = old_body[0] if old_body and _is_docstring(old_body[0]) else None
        old_members = old_body[1:] if old_doc is not None else list(old_body)
        new_doc = new_bodies[0][0] if new_bodies[0] and _is_docstring(new_bodies[0][0]) else None
        if (old_doc is None) != (new_doc is None) or (old_doc is not None and ast.dump(old_doc) != ast.dump(new_doc)):
            errors.append(f"{cname}: the class docstring changed")
        pool: dict[str, list[int]] = defaultdict(list)
        for i, n in enumerate(old_members):
            pool[_dump(n, om.package, old_set)].append(i)
        placed: list[tuple[int, ast.stmt, int]] = []    # (k, new member, old index)
        unmatched: list[tuple[int, ast.stmt]] = []
        for k, body in enumerate(new_bodies):
            cf, cm, _ = classes_[k]
            skip_doc = k == 0 and new_doc is not None or k > 0 and body and _is_docstring(body[0])
            for n in body[1:] if skip_doc else body:
                hits = pool.get(_dump(n, cm.package, new_set))
                if hits:
                    placed.append((k, n, hits.pop(0)))
                else:
                    unmatched.append((k, n))
        left = {i for hits in pool.values() for i in hits}
        for k, n in unmatched:
            cf, cm, _ = classes_[k]
            label = _member_label(n)
            partner = next((i for i in sorted(left) if type(old_members[i]) is type(n)
                            and _member_label(old_members[i]) == label), None)
            if partner is None:
                errors.append(f"new member of {cname}: {cf}:{n.lineno} {label}")
                continue
            left.discard(partner)
            placed.append((k, n, partner))
            old = old_members[partner]
            for ol, nl in _diff_lines(old, n, om.package, cm.package, old_set, new_set):
                errors.append(f"changed: {cname}.{label} (old line {old.lineno}, now {cf}:{n.lineno}) "
                              f"at old line {ol} (new line {nl})")
        for i in sorted(left):
            errors.append(f"missing from {cname} and its mixins: {_member_label(old_members[i])} "
                          f"(old line {old_members[i].lineno})")
        members = [_Member(old_members[i], i, om, n, classes_[k][1], classes_[k][0], k) for k, n, i in placed]
        _check_members(cname, classes_, members, old_members, errors)
        splits.append(_ClassSplit(cname, om, oc, classes_, members))
    return splits, mixin_ids


def _check_members(cname: str, classes: list[tuple[Path, _Mod, ast.ClassDef]], members: list[_Member],
                   old_members: list[ast.stmt], errors: list[str]) -> None:
    """Check 8, member part: one definition of each name, old order in each class, class-body reads in the
    class that binds them, ``super()`` lookups and private (mangled) names as before."""
    names = [_binds(_scope_nodes([n])[0]) for n in old_members]
    where: dict[str, set[int]] = defaultdict(set)
    for m in members:
        for name in names[m.index]:
            where[name].add(m.k)
    for name, ks in sorted(where.items()):
        if len(ks) > 1:
            errors.append(f"{name} is defined in more than one of {cname} and its mixins: "
                          f"{', '.join(classes[k][2].name for k in sorted(ks))}")
    for k, (cf, _, c) in enumerate(classes):
        idx = [m.index for m in sorted((m for m in members if m.k == k), key=lambda m: m.new.lineno)]
        if idx != sorted(idx):
            errors.append(f"{cf}: members of {c.name} out of their old order")
    home = {name: m.k for m in members for name in names[m.index]}
    defined_after = [set().union(*(names[m.index] for m in members if m.k > k)) for k in range(len(classes))]
    for m in members:
        label = f"{cname}.{_member_label(m.old)}"
        early = set().union(*names[:m.index]) if m.index else set()
        m.local = {x for x, at_import in _reads(m.old).reads.items() if at_import and x in early}
        for x in sorted(m.local):
            if home.get(x) != m.k:
                errors.append(f"{label}: reads {x} from the class body, but {x} is now in another class")
        parents = {id(c): p for p in ast.walk(m.new) for c in ast.iter_child_nodes(p)}
        for x in ast.walk(m.new):
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "super":
                if x.args and not (len(x.args) == 2 and isinstance(x.args[0], ast.Name)
                                   and x.args[0].id == cname):
                    continue        # super(Other, obj): not this class's lookup
                k = m.k if not x.args else 0
                p = parents.get(id(x))
                if not isinstance(p, ast.Attribute):
                    errors.append(f"{label}: super() at line {x.lineno} not as super().name")
                elif p.attr in defined_after[k]:
                    errors.append(f"{label}: super().{p.attr} at line {x.lineno} now finds a mixin's {p.attr}")
            if m.k and isinstance(x, ast.Name) and x.id == "__class__":
                errors.append(f"{label}: reads __class__ (the mixin, not {cname}) at line {x.lineno}")
            ident = (x.attr if isinstance(x, ast.Attribute) else x.id if isinstance(x, ast.Name)
                     else x.name if isinstance(x, (*_FUNCS, ast.ClassDef)) and x is not m.new else None)
            if m.k and ident and ident.startswith("__") and not ident.endswith("__"):
                errors.append(f"{label}: the private name {ident} (line {x.lineno}) is mangled with the mixin's "
                              "class name")
        if m.k and isinstance(m.new, (*_FUNCS, ast.ClassDef)) and m.new.name.startswith("__") \
                and not m.new.name.endswith("__"):
            errors.append(f"{label}: the private name {m.new.name} is mangled with the mixin's class name")


def _member_effect_free(m: _Member, split: _ClassSplit, new_res: _Resolver, consts: set[str],
                        pure_decorators: tuple[str, ...]) -> bool:
    """*m* runs nothing at class creation beyond binding: pure defaults and values, decorators that only wrap."""
    n = m.new
    pos = m.nm.pos[id(split.classes[m.k][2])]
    pure = [("builtin", d) for d in _PURE_DECORATORS] + [("ext", d) for d in pure_decorators]
    for d in getattr(n, "decorator_list", []):
        if isinstance(d, ast.Attribute) and isinstance(d.value, ast.Name) and d.value.id in m.local \
                and d.attr in _ACCESSORS:
            continue
        if not (isinstance(d, ast.Name) and any(_same(new_res.resolve(m.nm, d.id, pos), p) for p in pure)):
            return False
    if isinstance(n, _FUNCS):
        return all(_pure(x, consts) for x in n.args.defaults + n.args.kw_defaults)
    if isinstance(n, (ast.Assign, ast.AnnAssign)):
        return _pure(n.value, consts)
    return isinstance(n, ast.Pass) or _is_docstring(n)


def _check_class_effects(splits: list[_ClassSplit], news: dict[Path, _Mod], olds: dict[str, _Mod],
                         new_res: _Resolver, pure_decorators: tuple[str, ...], errors: list[str]) -> None:
    """Check 8, order part: the members with effects at class creation run in their old order along the import
    (each mixin's body runs when its module is imported, the class's own body last)."""
    order, _ = _execution_order(list(news.values()), {m.dotted for m in olds.values()})
    run_at = {id(n): i for i, (_, n) in enumerate(order)}
    for split in splits:
        consts = _constants(split.om)
        effectful = [m for m in split.members if not _member_effect_free(m, split, new_res, consts, pure_decorators)]
        effectful.sort(key=lambda m: (run_at.get(id(split.classes[m.k][2]), -1), m.new.lineno))
        bad = next(((a, b) for a, b in zip(effectful, effectful[1:]) if b.index < a.index), None)
        if bad:
            errors.append(f"{split.name}: members with effects at class creation run out of their old order: "
                          f"{_member_label(bad[0].old)} (old line {bad[0].old.lineno}) before "
                          f"{_member_label(bad[1].old)} (old line {bad[1].old.lineno}); a decorator that only "
                          "wraps is named with --pure-decorator")


# --- the check ---------------------------------------------------------------------------------------------------

def check(old_specs: list[str], new_paths: list[str], import_check: bool = False,
          allow_lost: tuple[str, ...] = (), classes: tuple[str, ...] = (),
          pure_decorators: tuple[str, ...] = (), root: Path = ROOT) -> list[str]:
    """The failures of the checks of this module (empty: the split only moved code).  *root*: the folder the
    dotted module names are taken under (a folder on ``sys.path``, e.g. ``tools/`` for a tool and the modules it
    imports from its own folder)."""
    files = _new_files(new_paths)
    olds = {spec: _git_show(spec) for spec in old_specs}
    dotteds = {_old_mod(spec, "", root).dotted for spec in olds}
    callers, patched = _callers(dotteds, files, root)
    return check_texts(olds, {f: f.read_text(encoding="utf-8") for f in files}, import_check, allow_lost, root,
                       callers=callers, patched=patched, classes=classes, pure_decorators=pure_decorators)


def _callers(dotteds: set[str], exclude: list[Path],
             root: Path = ROOT) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """The names the tracked modules of the repository other than *exclude* take from each module of *dotteds*
    (``from D import x``, ``D.x``, ``alias.x`` after ``import D as alias`` / ``from P import last`` /
    ``alias = importlib.import_module("D")``), and the names they patch on it (``setattr`` / ``monkeypatch.setattr``
    / ``mock.patch.object`` of an alias, ``mock.patch("D.x")``, ``alias.x = ...``)."""
    out: dict[str, set[str]] = defaultdict(set)
    patched: dict[str, set[str]] = defaultdict(set)

    def dotted_of(e: ast.AST, alias: dict[str, str]) -> str | None:
        if isinstance(e, ast.Name) and e.id in alias:
            return alias[e.id]
        if isinstance(e, (ast.Attribute, ast.Name)) and ast.unparse(e) in dotteds:
            return ast.unparse(e)
        return None

    def by_string(text: str) -> tuple[str, str] | None:
        for d in dotteds:
            rest = text[len(d) + 1:] if text.startswith(d + ".") else ""
            if rest and "." not in rest:
                return d, rest
        return None
    skip = {f.resolve() for f in exclude}
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.py"], check=True, capture_output=True,
                            text=True, encoding="utf-8").stdout.split()
    for rel in listed:
        f = (ROOT / rel).resolve()
        if f in skip or not f.is_file():
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        dotted = _dotted(f, root) if f.is_relative_to(root.resolve()) else _dotted(f)
        package = dotted if f.name == "__init__.py" else dotted.rpartition(".")[0]
        alias: dict[str, str] = {}
        for x in ast.walk(tree):
            if isinstance(x, ast.ImportFrom):
                absmod = _absolute(x, package)
                for a in x.names:
                    if absmod in dotteds and a.name != "*":
                        out[absmod].add(a.name)
                    elif f"{absmod}.{a.name}" in dotteds:
                        alias[_bound(a)] = f"{absmod}.{a.name}"
            elif isinstance(x, ast.Import):
                for a in x.names:
                    if a.name in dotteds and a.asname:
                        alias[a.asname] = a.name
            elif (isinstance(x, ast.Assign) and isinstance(x.value, ast.Call) and x.value.args
                  and ast.unparse(x.value.func).endswith("import_module")
                  and isinstance(x.value.args[0], ast.Constant) and x.value.args[0].value in dotteds):
                alias.update({t.id: x.value.args[0].value for t in x.targets if isinstance(t, ast.Name)})
        for x in ast.walk(tree):
            if isinstance(x, ast.Attribute):
                d = dotted_of(x.value, alias)
                if d is not None:
                    out[d].add(x.attr)
                    if isinstance(x.ctx, ast.Store):
                        patched[d].add(x.attr)
            elif isinstance(x, ast.Call) and x.args:
                func = ast.unparse(x.func)
                first = x.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str) and (
                        func.endswith("patch") or func.endswith("setattr")):
                    hit = by_string(first.value)
                    if hit:
                        out[hit[0]].add(hit[1])
                        patched[hit[0]].add(hit[1])
                elif (func.endswith("setattr") or func.endswith("patch.object")) and len(x.args) > 1 \
                        and isinstance(x.args[1], ast.Constant) and isinstance(x.args[1].value, str):
                    d = dotted_of(first, alias)
                    if d is not None:
                        out[d].add(x.args[1].value)
                        patched[d].add(x.args[1].value)
    return out, patched


def check_texts(old_texts: dict[str, str], new_texts: dict[Path, str], import_check: bool = False,
                allow_lost: tuple[str, ...] = (), root: Path = ROOT,
                callers: dict[str, set[str]] | None = None, patched: dict[str, set[str]] | None = None,
                classes: tuple[str, ...] = (), pure_decorators: tuple[str, ...] = ()) -> list[str]:
    """:func:`check` of the old module texts ``{name: text}`` against the new ones ``{path: text}``; the new
    modules' dotted names are taken relative to *root*; *callers* ``{old dotted name: names}`` are the names other
    modules take from an old module, *patched* the names they patch on it (``monkeypatch.setattr``,
    ``mock.patch``, an attribute assignment; :func:`_callers`); *classes* the classes split into mixins
    (``[old dotted:]Name``, check 8), *pure_decorators* the dotted names of decorators that only wrap."""
    errors: list[str] = []
    files = list(new_texts)
    olds = {spec: _old_mod(spec, text, root) for spec, text in old_texts.items()}
    news = {f: _new_mod(f, t, root) for f, t in new_texts.items()}
    old_set, new_set = {m.dotted for m in olds.values()}, {m.dotted for m in news.values()}
    splits, mixin_ids = _split_classes(classes, olds, news, old_set, new_set, errors) if classes else ([], set())

    old_pool: dict[str, list[tuple[str, int, ast.stmt]]] = defaultdict(list)
    old_ident: dict[int, tuple[str, int]] = {}
    old_node: dict[tuple[str, int], ast.stmt] = {}
    for spec, om in olds.items():
        for i, n in enumerate(_units(om.tree)):
            old_pool[_dump(n, om.package, old_set)].append((spec, i, n))
            old_ident[id(n)] = (spec, i)
            old_node[(spec, i)] = n
    match: dict[int, tuple[str, int]] = {}
    unmatched_new: list[tuple[Path, ast.stmt]] = []
    for f, nm in news.items():
        for n in _units(nm.tree):
            if id(n) in mixin_ids:
                continue
            hits = old_pool.get(_dump(n, nm.package, new_set))
            if hits:
                spec, i, _ = hits.pop(0)
                match[id(n)] = (spec, i)
            else:
                unmatched_new.append((f, n))
    unmatched_old = [(spec, i, n) for hits in old_pool.values() for spec, i, n in hits]

    old_names = {n.name for _, _, n in unmatched_old if hasattr(n, "name")}
    extracted = {n.name: n for _, n in unmatched_new
                 if isinstance(n, ast.FunctionDef) and n.name not in old_names}
    extracted_file = {n.name: f for f, n in unmatched_new if getattr(n, "name", None) in extracted}
    extracted_norm = {name: _NormImports(news[extracted_file[name]].package, new_set).visit(copy.deepcopy(g))
                      for name, g in extracted.items()}    # each body's imports read against its own package
    used_all: list[str] = []
    used_by: dict[int, list[str]] = {}
    for spec, i, old in sorted(unmatched_old, key=lambda x: (x[0], x[1])):
        partner = next(((f, n) for f, n in unmatched_new if getattr(n, "name", None) == getattr(old, "name", 0)
                        and type(n) is type(old)), None)
        if partner is None:
            errors.append(f"missing from the new modules: {spec} statement {i} "
                          f"({getattr(old, 'name', type(old).__name__)}, old line {old.lineno})")
            continue
        f, new = partner
        used: list[str] = []
        if (_dump(_substitute(new, extracted_norm, used), news[f].package, new_set)
                != _dump(old, olds[spec].package, old_set) or not used):
            errors.append(f"changed: {getattr(old, 'name', '?')} (old line {old.lineno}, now {f}:{new.lineno})")
            continue
        unmatched_new.remove(partner)
        match[id(new)] = (spec, i)
        used_by[id(new)] = used
        _check_extraction(old, new, used, extracted, errors)
        used_all += used
    for name, count in Counter(used_all).items():
        if count > 1:
            errors.append(f"{name}: replaces {count} bodies")
    for f, n in unmatched_new:
        name = getattr(n, "name", None)
        if name in extracted and name in used_all:
            continue
        if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["__all__"]:
            continue
        errors.append(f"new statement: {f}:{n.lineno} {name or ast.unparse(n)[:80]}")

    old_res = _Resolver(list(olds.values()), old_ident)
    new_res = _Resolver(list(news.values()), match, _module_ids(olds, news, match))
    readers = _check_resolution(olds, news, match, old_node, used_by, extracted, extracted_file, old_res, new_res,
                                errors, splits)
    _check_class_effects(splits, news, olds, new_res, pure_decorators, errors)
    _check_kept(olds, news, match, old_res, new_res, callers or {}, errors)
    for dotted, names in sorted((patched or {}).items()):
        for name in sorted(names):
            elsewhere = readers.get(name, set()) - {dotted}
            if elsewhere:
                errors.append(f"callers patch {dotted}.{name}, but moved code reading {name} in "
                              f"{', '.join(sorted(elsewhere))} no longer sees the patch")
    _check_order(olds, news, match, errors, splits)

    old_comments = sum((_comments(t) for t in old_texts.values()), Counter())
    new_comments = sum((_comments(t) for t in new_texts.values()), Counter())
    allowed = [re.compile(r) for r in allow_lost]
    for c, k in (old_comments - new_comments).items():
        if any(r.search(c) for r in allowed):
            print(f"comment reworded on purpose ({k}x): {c[:100]}")
        else:
            errors.append(f"comment lost ({k}x): {c[:100]}")
    extra = new_comments - old_comments
    for cyc in _cycles(_import_graph(list(news.values()))):
        errors.append(f"import cycle: {' -> '.join(cyc)}")
    if import_check:
        for folder in (ROOT, root):
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        for f in files:
            try:
                importlib.import_module(_dotted(f, root))
            except Exception as exc:   # noqa: BLE001 — every failure is reported
                errors.append(f"import of {_dotted(f, root)} fails: {exc!r}")

    print(f"old: {sum(len(_units(m.tree)) for m in olds.values())} top-level statements in "
          f"{len(old_texts)} module(s); new: {len(files)} module(s); extracted functions: {len(set(used_all))}")
    for split in splits:
        print(f"class {split.name}: {len(split.members)} members in {split.classes[0][2].name} and "
              f"{len(split.classes) - 1} mixins ({', '.join(c.name for _, _, c in split.classes[1:])})")
    for f in files:
        print(f"  {_dotted(f, root)}: {new_texts[f].count(chr(10))} lines")
    if extra:
        print(f"comments added: {sum(extra.values())}")
        for c in sorted(extra):
            print(f"  + {c[:110]}")
    return errors


def _module_ids(olds: dict[str, _Mod], news: dict[Path, _Mod], match: dict[int, tuple[str, int]]) -> dict[str, str]:
    """The old module each new module stands for: the one of its dotted name, or the one it holds all of."""
    old_by_dotted = {m.dotted: m for m in olds.values()}
    out: dict[str, str] = {}
    for nm in news.values():
        specs = [match[id(n)][0] for n in _units(nm.tree) if id(n) in match]
        out[nm.dotted] = nm.dotted
        if nm.dotted not in old_by_dotted and len(set(specs)) == 1 and len(specs) == len(_units(olds[specs[0]].tree)):
            out[nm.dotted] = olds[specs[0]].dotted
    return out


def _check_resolution(olds: dict[str, _Mod], news: dict[Path, _Mod], match: dict[int, tuple[str, int]],
                      old_node: dict[tuple[str, int], ast.stmt], used_by: dict[int, list[str]],
                      extracted: dict[str, ast.FunctionDef], extracted_file: dict[str, Path],
                      old_res: _Resolver, new_res: _Resolver, errors: list[str],
                      splits: list[_ClassSplit] = ()) -> dict[str, set[str]]:
    """Check 2: the global reads of every moved statement, extracted body and member of a class split into mixins
    (check 8; read where its class is created) resolve as they did.  Returns the new modules whose moved code
    reads each global name."""
    rebound: dict[str, set[str]] = defaultdict(set)     # name rebound by `global` -> new modules using it
    readers: dict[str, set[str]] = defaultdict(set)     # global name -> new modules whose moved code reads it
    old_writes: set[str] = set()
    for om in olds.values():
        for n in _units(om.tree):
            old_writes |= _reads(n).global_writes
    for split in splits:      # their old class statements are cut to the header
        for m in split.members:
            old_writes |= _reads(m.old).global_writes

    def compare(where: str, nm: _Mod, om: _Mod, name: str, new_before: int | None,
                old_before: int | None) -> None:
        nc, oc = new_res.resolve(nm, name, new_before), old_res.resolve(om, name, old_before)
        if not _same(nc, oc):
            errors.append(f"{where}: {name} resolves to {_fmt(nc)}, was {_fmt(oc)}")

    moved: list[tuple[str, _Mod, ast.stmt, _Mod, ast.stmt, int, int, set[str]]] = []
    for f, nm in news.items():
        for n in _units(nm.tree):
            if id(n) in match:
                spec, i = match[id(n)]
                om, old = olds[spec], old_node[(spec, i)]
                moved.append((f"{f}:{n.lineno} {getattr(n, 'name', None) or ast.unparse(n)[:40]}", nm, n, om, old,
                              nm.pos[id(n)], om.pos[id(old)], set()))
    for split in splits:
        for m in split.members:
            moved.append((f"{m.f}:{m.new.lineno} {split.name}.{_member_label(m.old)}", m.nm, m.new, m.om, m.old,
                          m.nm.pos[id(split.classes[m.k][2])], m.om.pos[id(split.old_class)], m.local))
    for where, nm, n, om, old, new_pos, old_pos, local in moved:
        used = used_by.get(id(n), [])
        r = _reads(n)
        for name in sorted(set(r.reads) - local):
            if name in used:
                g = extracted[name]
                got = new_res.resolve(nm, name, None)
                if got != ("new", str(extracted_file[name]), g.lineno):
                    errors.append(f"{where}: {name} resolves to {_fmt(got)}, not the extracted function")
                continue
            compare(where, nm, om, name, new_pos if r.reads[name] else None, old_pos if r.reads[name] else None)
            readers[name].add(nm.dotted)
        got = new_res.nested_imports(n, nm)
        for name in used:
            got += new_res.nested_imports(extracted[name], news[extracted_file[name]])
        want = old_res.nested_imports(old, om)
        if got != want:
            errors.append(f"{where}: imports inside it bind {sorted((b, _fmt(c)) for b, c in got.elements())}, "
                          f"was {sorted((b, _fmt(c)) for b, c in want.elements())}")
        binds = _binds(_scope_nodes([n])[0]) if id(n) in match else set()    # a member binds a class attribute
        for name in (set(r.reads) | r.global_writes | binds) & old_writes:
            rebound[name].add(nm.dotted)
        for name in used:
            gf = extracted_file[name]
            for read in sorted(set(_reads(extracted[name]).reads) - {name}):
                compare(f"{gf}:{extracted[name].lineno} {name}", news[gf], om, read, None, None)
                readers[read].add(news[gf].dotted)
                if read in old_writes:
                    rebound[read].add(news[gf].dotted)
    for nm in news.values():     # an import of a rebound name (a re-export, too) holds a stale copy
        for b in nm.bindings:
            if b.name in old_writes and b.kind in ("from", "star"):
                rebound[b.name].add(nm.dotted)
    for name, where in sorted(rebound.items()):
        if len(where) > 1:
            errors.append(f"{name} is rebound by `global` but used in several new modules: {', '.join(sorted(where))}")
    return readers


def _check_kept(olds: dict[str, _Mod], news: dict[Path, _Mod], match: dict[int, tuple[str, int]],
                old_res: _Resolver, new_res: _Resolver, callers: dict[str, set[str]], errors: list[str]) -> None:
    """Check 3: old imports, the names callers and ``__all__`` take from an old module, ``__future__`` kept."""
    new_by_dotted = {m.dotted: m for m in news.values()}
    for spec, om in olds.items():
        for b in om.bindings:
            if b.kind not in ("mod", "from") or (b.kind == "from" and b.target in old_res.mods):
                continue
            want = old_res.binding(om, b)
            if not any(_same(new_res.binding(nm, x), want) for nm in news.values() for x in nm.bindings
                       if x.name == b.name and x.kind in ("mod", "from")):
                alias = next(a for a in b.node.names if _bound(a, plain=b.kind == "mod") == b.name)
                stmt = (ast.Import(names=[alias]) if b.kind == "mod" else
                        ast.ImportFrom(module=b.node.module, names=[alias], level=b.node.level))
                errors.append(f"dropped import: {spec}: {ast.unparse(stmt)}")
        nm = new_by_dotted.get(om.dotted)
        if nm is None and (callers.get(om.dotted) or om.all_names):
            errors.append(f"no new module is named {om.dotted}, but callers or its __all__ take names from it: "
                          f"{', '.join(sorted(set(callers.get(om.dotted, ())) | (om.all_names or set()))[:8])}")
        if nm is not None:
            public = set(callers.get(om.dotted, ()))
            for n in om.tree.body:
                if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["__all__"]:
                    try:
                        public |= set(ast.literal_eval(n.value))
                    except ValueError:
                        errors.append(f"{spec}: __all__ is not a literal")
            for name in sorted(public - _DUNDERS):
                if f"{om.dotted}.{name}" in new_res.mods:   # a submodule of the new package
                    continue
                nc, oc = new_res.resolve(nm, name), old_res.resolve(om, name)
                if not _same(nc, oc):
                    errors.append(f"kept name {name} of {om.dotted} resolves to {_fmt(nc)}, was {_fmt(oc)}")
    for f, nm in news.items():
        for spec in sorted({match[id(n)][0] for n in _units(nm.tree) if id(n) in match}):
            if nm.future != olds[spec].future:
                errors.append(f"{f}: __future__ features {sorted(nm.future)} differ from {spec}'s "
                              f"{sorted(olds[spec].future)}")


_PURE_CALLS = {"frozenset", "tuple", "dict", "set", "list", "str", "int", "float", "bool"}


def _side_effect_imports(om: _Mod, member_reads: set[str] = frozenset()) -> set[str]:
    """The modules *om* imports at the top level for their effects only: no statement reads the name bound (nor a
    member of a class split into mixins, *member_reads*: its class statement is cut to the header)."""
    read: set[str] = set(member_reads)
    for n in _units(om.tree):
        read |= set(_reads(n).reads)
    out: set[str] = set()
    for b in om.bindings:
        if b.kind in ("mod", "from") and b.name not in read and not _is_import_block(b.node):
            out.add(b.attr if b.kind == "mod" else b.target)
    return out


def _pure(e: ast.AST | None, consts: set[str], names: bool = True) -> bool:
    """*e* evaluates without effects and without reading mutable state: literals, containers, operators and
    builtin constructors of literals and of *consts* (immutable constants); any other name only as a whole value
    or a container element (*names*: a reference, not a copy)."""
    if e is None or isinstance(e, ast.Constant):
        return True
    if isinstance(e, ast.Name):
        return names or e.id in consts
    if isinstance(e, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Starred)):
        return all(_pure(c, consts, names) for c in ast.iter_child_nodes(e) if isinstance(c, ast.expr))
    if isinstance(e, ast.Call):
        return (isinstance(e.func, ast.Name) and e.func.id in _PURE_CALLS
                and all(_pure(a, consts, False) for a in e.args)
                and all(_pure(k.value, consts, False) for k in e.keywords))
    if isinstance(e, (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.JoinedStr, ast.FormattedValue,
                      ast.IfExp)):
        return all(_pure(c, consts, False) for c in ast.iter_child_nodes(e) if isinstance(c, ast.expr))
    return False


def _immutable(e: ast.AST | None, consts: set[str]) -> bool:
    """*e* is an immutable constant: numbers, strings, tuples / frozensets of them, operators on them."""
    if isinstance(e, ast.Constant):
        return True
    if isinstance(e, ast.Name):
        return e.id in consts
    if isinstance(e, ast.Call):
        return (isinstance(e.func, ast.Name) and e.func.id in {"frozenset", "tuple", "str", "int", "float", "bool"}
                and not e.keywords and all(_immutable(a, consts) or _pure(a, consts, False) for a in e.args))
    if isinstance(e, (ast.Tuple, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.JoinedStr,
                      ast.FormattedValue, ast.IfExp)):
        return all(_immutable(c, consts) for c in ast.iter_child_nodes(e) if isinstance(c, ast.expr))
    return isinstance(e, (ast.operator, ast.unaryop, ast.boolop, ast.cmpop))


def _constants(om: _Mod) -> set[str]:
    """The names *om* binds once, at the top level, to an immutable constant."""
    counts = Counter(b.name for b in om.bindings)
    out: set[str] = set()
    for n in om.tree.body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and _immutable(n.value, out):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            out |= {t.id for t in targets if isinstance(t, ast.Name) and counts[t.id] == 1}
    return out


def _effect_free(n: ast.stmt, consts: set[str]) -> bool:
    """*n* has no import-time effect beyond binding its names: its order against other modules is free."""
    if isinstance(n, _FUNCS):
        return not n.decorator_list and all(_pure(d, consts) for d in n.args.defaults + n.args.kw_defaults)
    if isinstance(n, ast.Assign):
        return all(isinstance(t, ast.Name) for t in n.targets) and _pure(n.value, consts)
    if isinstance(n, ast.AnnAssign):
        return isinstance(n.target, ast.Name) and _pure(n.value, consts)
    if isinstance(n, ast.ClassDef):
        return (not n.decorator_list and not n.keywords and all(_pure(b, consts) for b in n.bases)
                and all(_effect_free(x, consts) or _is_docstring(x) or isinstance(x, ast.Pass) for x in n.body))
    return False


def _check_order(olds: dict[str, _Mod], news: dict[Path, _Mod], match: dict[int, tuple[str, int]],
                 errors: list[str], splits: list[_ClassSplit] = ()) -> None:
    """Check 4: old order within each new module, and of import-time effects along the package import."""
    for f, nm in news.items():
        by_spec: dict[str, list[int]] = defaultdict(list)
        for n in _units(nm.tree):
            if id(n) in match:
                spec, i = match[id(n)]
                by_spec[spec].append(i)
        for spec, idx in by_spec.items():
            if idx != sorted(idx):
                errors.append(f"{f}: statements from {spec} out of their old order")
    entries = {m.dotted for m in olds.values()}
    consts = {spec: _constants(om) for spec, om in olds.items()}
    order, reached = _execution_order(list(news.values()), entries)
    seq: dict[str, list[int]] = defaultdict(list)
    imported: set[str] = set()
    before: dict[tuple[str, int], set[str]] = {}       # side-effect imports run before an effectful statement
    for nm, n in order:
        imported.update(_import_targets(n, nm))
        if id(n) in match and not _effect_free(n, consts[match[id(n)][0]]):
            spec, i = match[id(n)]
            seq[spec].append(i)
            before[(spec, i)] = set(imported)
            if entries & set(reached) and nm.dotted not in reached and not nm.dotted.endswith(".__main__"):
                errors.append(f"{nm.dotted} holds import-time effects of {spec} (statement {i}) but an import of "
                              f"{', '.join(sorted(entries & reached))} does not run it")
    for spec, om in sorted(olds.items()):
        effect_imports = _side_effect_imports(om, {x for split in splits if split.om is om
                                                   for m in split.members for x in _reads(m.old).reads})
        done: set[str] = set()
        units = {id(n): i for i, n in enumerate(_units(om.tree))}
        for n in om.tree.body:
            if id(n) in units and (spec, units[id(n)]) in before:
                late = (done & effect_imports & imported) - before[(spec, units[id(n)])]   # dropped: check 3
                if late:
                    errors.append(f"{spec} statement {units[id(n)]} now runs before the import of "
                                  f"{', '.join(sorted(late))} (an import only for its effects)")
            done.update(_import_targets(n, om))
    for spec, idx in sorted(seq.items()):
        bad = next(((a, b) for a, b in zip(idx, idx[1:]) if b < a), None)
        if bad:
            errors.append(f"statements with import-time effects of {spec} run out of their old order: "
                          f"statement {bad[0]} before {bad[1]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--old", action="append", required=True, help="REV:PATH of an old module (repeatable)")
    parser.add_argument("new", nargs="+", help="new module files or folders")
    parser.add_argument("--import-check", action="store_true", help="also import every new module")
    parser.add_argument("--allow-lost-comment", action="append", default=[], metavar="REGEX",
                        help="an old comment matching REGEX may be missing (reworded on purpose; repeatable)")
    parser.add_argument("--accept", action="append", default=[], metavar="REGEX",
                        help="a failure matching REGEX is a change reviewed and accepted on purpose: listed, not "
                             "counted (repeatable; name it in the split's spec)")
    parser.add_argument("--class", dest="classes", action="append", default=[], metavar="[OLD.DOTTED:]NAME",
                        help="the class NAME of an old module is split into mixins: check its members (check 8; "
                             "repeatable)")
    parser.add_argument("--pure-decorator", action="append", default=[], metavar="DOTTED",
                        help="a decorator that only wraps the function it gets (e.g. "
                             "flextool.gui.error_handling.safe_callback): a member it decorates may run at its "
                             "mixin's creation (repeatable)")
    parser.add_argument("--root", type=Path, default=ROOT, metavar="DIR",
                        help="the folder module names are taken under (default: the repository); e.g. tools for a "
                             "tool that imports modules of its own folder through sys.path")
    args = parser.parse_args(argv)
    found = check(args.old, args.new, args.import_check, tuple(args.allow_lost_comment), tuple(args.classes),
                  tuple(args.pure_decorator), args.root.resolve())
    accepted = [re.compile(r) for r in args.accept]
    errors = [e for e in found if not any(r.search(e) for r in accepted)]
    for e in found:
        print(f"{'FAIL' if e in errors else 'accepted on purpose:'} {e}")
    print("split check: " + ("OK" if not errors else f"{len(errors)} failure(s)"))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
