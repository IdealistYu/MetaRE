"""Mutation analysis for estimators implemented in Python.

A mutant is one syntactic change to one module of the tool under test. Mutants are never
written to site-packages: an import hook substitutes the mutated source when the target
module is first imported in a fresh process.

Operators
---------
AOR  arithmetic operator replacement      + <-> -,  * <-> /,  // -> /,  ** -> *,  % -> *
ROR  relational operator replacement      < <-> <=, > <-> >=, == <-> !=, < <-> >
LCR  logical connector replacement        and <-> or
CRP  constant replacement                 int c -> c+1, c-1;  float c -> 2c, c/2;  True <-> False
FNR  rounding/extremum function swap      ceil <-> floor, max <-> min, ceiling <-> floor
UOD  unary operator deletion              -x -> x,  not x -> x
"""
from __future__ import annotations

import ast
import copy
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from typing import List, Optional, Tuple

_AOR = {ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.Div], ast.Div: [ast.Mult],
        ast.FloorDiv: [ast.Div], ast.Pow: [ast.Mult], ast.Mod: [ast.Mult]}
_ROR = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt], ast.Gt: [ast.GtE, ast.Lt], ast.GtE: [ast.Gt],
        ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq]}
_FNR = {"ceil": "floor", "floor": "ceil", "max": "min", "min": "max", "ceiling": "floor"}


def _skip_nodes(tree: ast.AST) -> set:
    """ids of nodes that must not be mutated (docstrings, annotations, decorators, __all__)."""
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                skip.update(id(n) for n in ast.walk(body[0]))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                skip.update(id(n) for n in ast.walk(d))
            if node.returns is not None:
                skip.update(id(n) for n in ast.walk(node.returns))
            for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
                if a.annotation is not None:
                    skip.update(id(n) for n in ast.walk(a.annotation))
        if isinstance(node, ast.ClassDef):
            for d in node.decorator_list:
                skip.update(id(n) for n in ast.walk(d))
        if isinstance(node, ast.AnnAssign):
            skip.update(id(n) for n in ast.walk(node.annotation))
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            skip.update(id(n) for n in ast.walk(node))
        if isinstance(node, (ast.Raise, ast.Assert)):
            skip.update(id(n) for n in ast.walk(node))  # error messages / assertions
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            skip.update(id(n) for n in ast.walk(node))
    return skip


def enumerate_mutants(source: str, lines: Optional[set] = None) -> List[Tuple[int, str, int, str]]:
    """Return a list of (node_index, operator, variant, description) for ``source``.

    node_index is the position of the node in ``ast.walk`` order; restricting to ``lines``
    keeps only mutation points on those (covered) source lines.
    """
    tree = ast.parse(source)
    skip = _skip_nodes(tree)
    out = []
    for i, node in enumerate(ast.walk(tree)):
        if id(node) in skip or not hasattr(node, "lineno"):
            continue
        if lines is not None and node.lineno not in lines:
            continue
        ln = node.lineno
        if isinstance(node, ast.BinOp) and type(node.op) in _AOR:
            if isinstance(node.op, ast.Mod) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                continue  # string formatting
            for v, new in enumerate(_AOR[type(node.op)]):
                out.append((i, "AOR", v, f"L{ln}: {type(node.op).__name__} -> {new.__name__}"))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _ROR:
            for v, new in enumerate(_ROR[type(node.ops[0])]):
                out.append((i, "ROR", v, f"L{ln}: {type(node.ops[0]).__name__} -> {new.__name__}"))
        elif isinstance(node, ast.BoolOp):
            out.append((i, "LCR", 0, f"L{ln}: {type(node.op).__name__} -> {'Or' if isinstance(node.op, ast.And) else 'And'}"))
        elif isinstance(node, ast.Constant):
            c = node.value
            if isinstance(c, bool):
                out.append((i, "CRP", 0, f"L{ln}: {c} -> {not c}"))
            elif isinstance(c, int):
                out.append((i, "CRP", 0, f"L{ln}: {c} -> {c + 1}"))
                out.append((i, "CRP", 1, f"L{ln}: {c} -> {c - 1}"))
            elif isinstance(c, float):
                out.append((i, "CRP", 0, f"L{ln}: {c} -> {c * 2}"))
                out.append((i, "CRP", 1, f"L{ln}: {c} -> {c / 2}"))
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in _FNR:
                out.append((i, "FNR", 0, f"L{ln}: {name} -> {_FNR[name]}"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
            out.append((i, "UOD", 0, f"L{ln}: drop {type(node.op).__name__}"))
    return out


def apply_mutant(source: str, node_index: int, operator: str, variant: int) -> str:
    tree = ast.parse(source)
    parents = {}
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            parents[id(c)] = p
    node = list(ast.walk(tree))[node_index]
    if operator == "AOR":
        node.op = _AOR[type(node.op)][variant]()
    elif operator == "ROR":
        node.ops = [_ROR[type(node.ops[0])][variant]()]
    elif operator == "LCR":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif operator == "CRP":
        c = node.value
        if isinstance(c, bool):
            node.value = not c
        elif isinstance(c, int):
            node.value = c + 1 if variant == 0 else c - 1
        else:
            node.value = c * 2 if variant == 0 else c / 2
    elif operator == "FNR":
        f = node.func
        if isinstance(f, ast.Name):
            f.id = _FNR[f.id]
        else:
            f.attr = _FNR[f.attr]
    elif operator == "UOD":
        parent = parents[id(node)]
        for field, value in ast.iter_fields(parent):
            if value is node:
                setattr(parent, field, node.operand)
            elif isinstance(value, list):
                for k, v in enumerate(value):
                    if v is node:
                        value[k] = node.operand
    else:
        raise ValueError(operator)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


# ------------------------------------------------------------------ import hook
class _MutLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, new_source: str):
        super().__init__(fullname, path)
        self._new_source = new_source

    def get_data(self, path):
        if path == self.path:
            return self._new_source.encode()
        return super().get_data(path)

    def get_code(self, fullname):  # bypass the bytecode cache
        return compile(self._new_source, self.path, "exec", dont_inherit=True)


class _MutFinder(importlib.abc.MetaPathFinder):
    def __init__(self, module: str, new_source: str):
        self.module, self.new_source = module, new_source

    def find_spec(self, fullname, path, target=None):
        if fullname != self.module:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.origin is None:
            return None
        spec.loader = _MutLoader(fullname, spec.origin, self.new_source)
        return spec


def module_source(module: str) -> Tuple[str, str]:
    """(path, source) of a module, located without importing anything."""
    import os
    parts = module.split(".")
    top = importlib.util.find_spec(parts[0])  # top-level lookup does not import the package
    base = list(top.submodule_search_locations)[0]
    path = os.path.join(base, *parts[1:])
    path = os.path.join(path, "__init__.py") if os.path.isdir(path) else path + ".py"
    with open(path) as f:
        return path, f.read()


def install(module: str, new_source: str) -> None:
    """Make the next import of ``module`` load ``new_source``. Must run before the import."""
    assert module not in sys.modules, f"{module} already imported"
    sys.meta_path.insert(0, _MutFinder(module, new_source))


# ------------------------------------------------------------------ line coverage
class LineCoverage:
    """Record executed lines of the given source files (sys.settrace based)."""

    def __init__(self, paths):
        self.paths = set(paths)
        self.hit = {p: set() for p in self.paths}

    def _trace(self, frame, event, arg):
        fn = frame.f_code.co_filename
        if fn not in self.paths:
            return None
        if event == "line" or event == "call":
            self.hit[fn].add(frame.f_lineno)
        return self._trace

    def __enter__(self):
        sys.settrace(self._trace)
        return self

    def __exit__(self, *a):
        sys.settrace(None)
