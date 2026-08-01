"""Deterministic static consistency checks (no execution).

Three checks, all cheap and unambiguous:
  1. every file compiles;
  2. every `from X import y` resolves (y defined at top level of X);
  3. every direct positional call to a repo-defined function respects the
     callee's [min_required, max_positional] arity window.

Returns a list of error dicts; the count is the "consistency errors" metric.
"""
from __future__ import annotations

import ast


def check_repo(files: dict[str, str]) -> list[dict]:
    errors: list[dict] = []
    trees: dict[str, ast.Module] = {}
    for path, src in files.items():
        try:
            trees[path] = ast.parse(src)
        except SyntaxError as e:
            errors.append({"kind": "syntax", "file": path,
                           "line": e.lineno or 0, "msg": str(e.msg)})
    # top-level symbol table: module -> name -> ('func', min_args, max_args) | other
    defs: dict[str, dict[str, tuple]] = {}
    for path, tree in trees.items():
        d: dict[str, tuple] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef):
                pos = [a for a in stmt.args.args]
                n_def = len(stmt.args.defaults)
                d[stmt.name] = ("func", len(pos) - n_def, len(pos))
            elif isinstance(stmt, ast.ClassDef):
                d[stmt.name] = ("class",)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        d[t.id] = ("const",)
        defs[path] = d

    for path, tree in trees.items():
        imports: dict[str, tuple[str, str]] = {}
        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module:
                mod = stmt.module + ".py"
                for alias in stmt.names:
                    local = alias.asname or alias.name
                    imports[local] = (mod, alias.name)
                    if mod in defs and alias.name not in defs[mod]:
                        errors.append({"kind": "missing_symbol", "file": path,
                                       "line": stmt.lineno,
                                       "msg": f"{alias.name} not in {mod}"})

        def resolve(name: str):
            if name in defs.get(path, {}):
                return defs[path][name]
            if name in imports:
                mod, orig = imports[name]
                return defs.get(mod, {}).get(orig)
            return None

        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                continue
            info = resolve(call.func.id)
            if not info or info[0] != "func":
                continue
            _, lo, hi = info
            n = len(call.args)
            if call.keywords:
                continue                      # keyword calls: skip arity check
            if not (lo <= n <= hi):
                errors.append({"kind": "arity", "file": path,
                               "line": call.lineno,
                               "msg": f"{call.func.id}() takes {lo}..{hi} "
                                      f"positional args, got {n}"})
    return errors
