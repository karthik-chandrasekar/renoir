"""Typed repository graph, derived from emitted source (AST is ground truth).

Nodes: functions, methods, classes, top-level constant assignments, tests.
Edges: CONTAINS, IMPORTS, CALLS, READS, TESTS (+ constructor calls resolved to
the class node). Also provides per-file segment lists for model serialization,
frame->node mapping for tracebacks, and line-splicing for patches.

Works on any small Python repo laid out as flat modules + tests/ (i.e., not
SynRepo-specific), which is what lets the same code run on real repos later.
"""
from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass, field


CONTRACT_EDGES = {"CALLS", "TESTS", "READS", "CONSTRUCTS"}


@dataclass
class Node:
    id: str                 # "file.py::qualname"
    kind: str               # function | method | class | const | test
    file: str
    name: str
    qualname: str
    lineno: int             # 1-based, inclusive
    end_lineno: int         # 1-based, inclusive
    source: str
    params: list[str] = field(default_factory=list)
    shell_end: int | None = None   # last line of the shell (def line); body starts after


@dataclass
class Segment:
    kind: str               # "text" | "block"
    node_id: str | None
    line_start: int
    line_end: int
    text: str


class RepoGraph:
    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.nodes: dict[str, Node] = {}
        self.edges: list[tuple[str, str, str]] = []
        self._adj: dict[str, list[tuple[str, str]]] = {}
        self._import_map: dict[str, dict[str, str]] = {}   # file -> local name -> module file

    # ------------------------------------------------------------------ build
    @classmethod
    def from_files(cls, files: dict[str, str]) -> "RepoGraph":
        g = cls()
        g.files = dict(files)
        symbols: dict[tuple[str, str], str] = {}  # (file, bare name) -> node_id
        class_of_file: dict[str, list[str]] = {}

        # pass 1: nodes + per-file import maps
        for path, src in files.items():
            tree = ast.parse(src)
            imap: dict[str, str] = {}
            for stmt in tree.body:
                if isinstance(stmt, ast.ImportFrom) and stmt.module:
                    for alias in stmt.names:
                        imap[alias.asname or alias.name] = stmt.module + ".py"
            g._import_map[path] = imap
            is_test_file = path.startswith("tests/")
            for stmt in tree.body:
                if isinstance(stmt, ast.FunctionDef):
                    kind = "test" if (is_test_file and stmt.name.startswith("test")) \
                        else "function"
                    g._add_func_node(path, src, stmt, stmt.name, kind)
                    symbols[(path, stmt.name)] = f"{path}::{stmt.name}"
                elif isinstance(stmt, ast.ClassDef):
                    cid = f"{path}::{stmt.name}"
                    g.nodes[cid] = Node(
                        id=cid, kind="class", file=path, name=stmt.name,
                        qualname=stmt.name, lineno=stmt.lineno,
                        end_lineno=stmt.end_lineno,
                        source=ast.get_source_segment(src, stmt) or "")
                    symbols[(path, stmt.name)] = cid
                    class_of_file.setdefault(path, []).append(stmt.name)
                    for sub in stmt.body:
                        if isinstance(sub, ast.FunctionDef):
                            qn = f"{stmt.name}.{sub.name}"
                            g._add_func_node(path, src, sub, qn, "method")
                            symbols[(path, qn)] = f"{path}::{qn}"
                elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and \
                        isinstance(stmt.targets[0], ast.Name):
                    nm = stmt.targets[0].id
                    nid = f"{path}::{nm}"
                    g.nodes[nid] = Node(
                        id=nid, kind="const", file=path, name=nm, qualname=nm,
                        lineno=stmt.lineno, end_lineno=stmt.end_lineno,
                        source=ast.get_source_segment(src, stmt) or "")
                    symbols[(path, nm)] = nid

        def resolve(path: str, bare: str) -> str | None:
            if (path, bare) in symbols:
                return symbols[(path, bare)]
            src_file = g._import_map.get(path, {}).get(bare)
            if src_file and (src_file, bare) in symbols:
                return symbols[(src_file, bare)]
            return None

        # pass 2: edges
        for path, src in files.items():
            tree = ast.parse(src)
            for mod in g._import_map[path].values():
                g._edge(f"{path}", f"{mod}", "IMPORTS")  # file-level, ids are paths
            for stmt in ast.walk(tree):
                if not isinstance(stmt, ast.FunctionDef):
                    continue
                qn = g._qualname_for(path, stmt)
                src_id = f"{path}::{qn}"
                if src_id not in g.nodes:
                    continue
                caller_kind = g.nodes[src_id].kind
                # local var -> class name (for method-call resolution)
                local_cls: dict[str, str] = {}
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call) \
                            and isinstance(sub.value.func, ast.Name):
                        tgt_cls = resolve(path, sub.value.func.id)
                        if tgt_cls and g.nodes[tgt_cls].kind == "class" and \
                                len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                            local_cls[sub.targets[0].id] = tgt_cls
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call):
                        tgt = None
                        if isinstance(sub.func, ast.Name):
                            tgt = resolve(path, sub.func.id)
                            if tgt and g.nodes[tgt].kind == "class":
                                g._edge(src_id, tgt, "CONSTRUCTS")
                                tgt = None
                        elif isinstance(sub.func, ast.Attribute) and \
                                isinstance(sub.func.value, ast.Name):
                            base = sub.func.value.id
                            cls_id = local_cls.get(base)
                            if base == "self":
                                cls_name = qn.split(".")[0]
                                cand = f"{path}::{cls_name}.{sub.func.attr}"
                                tgt = cand if cand in g.nodes else None
                            elif cls_id:
                                cls_name = g.nodes[cls_id].name
                                cand = f"{g.nodes[cls_id].file}::{cls_name}.{sub.func.attr}"
                                tgt = cand if cand in g.nodes else None
                        if tgt:
                            et = "TESTS" if caller_kind == "test" else "CALLS"
                            g._edge(src_id, tgt, et)
                    elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        tgt = resolve(path, sub.id)
                        if tgt and g.nodes[tgt].kind == "const":
                            g._edge(src_id, tgt, "READS")
        # dedupe edges
        g.edges = sorted(set(g.edges))
        g._adj = {}
        for a, b, t in g.edges:
            g._adj.setdefault(a, []).append((b, t))
            g._adj.setdefault(b, []).append((a, t))
        return g

    def _add_func_node(self, path: str, src: str, stmt: ast.FunctionDef,
                       qualname: str, kind: str) -> None:
        nid = f"{path}::{qualname}"
        self.nodes[nid] = Node(
            id=nid, kind=kind, file=path, name=stmt.name, qualname=qualname,
            lineno=stmt.lineno, end_lineno=stmt.end_lineno,
            source=ast.get_source_segment(src, stmt) or "",
            params=[a.arg for a in stmt.args.args],
            shell_end=stmt.body[0].lineno - 1 if stmt.body else stmt.lineno)

    def _qualname_for(self, path: str, stmt: ast.FunctionDef) -> str:
        # methods are re-walked from module level; reconstruct via lineno lookup
        for nid, n in self.nodes.items():
            if n.file == path and n.lineno == stmt.lineno and n.name == stmt.name:
                return n.qualname
        return stmt.name

    def _edge(self, a: str, b: str, t: str) -> None:
        self.edges.append((a, b, t))

    # -------------------------------------------------------------- queries
    def function_nodes(self, include_tests: bool = False) -> list[Node]:
        kinds = {"function", "method"} | ({"test"} if include_tests else set())
        return [n for n in self.nodes.values() if n.kind in kinds]

    def code_nodes(self) -> list[Node]:
        """Mutable/maskable blocks: functions, methods, consts (not tests)."""
        return [n for n in self.nodes.values()
                if n.kind in ("function", "method", "const")]

    def out_edges(self, nid: str, types: set[str] | None = None):
        for a, b, t in self.edges:
            if a == nid and (types is None or t in types):
                yield b, t

    def neighbors(self, nid: str, types: set[str] | None = None) -> list[str]:
        return [b for b, t in self._adj.get(nid, [])
                if types is None or t in types]

    def distance(self, a: str, b: str, types: set[str] | None = None,
                 max_d: int = 8) -> int:
        """Undirected BFS hop distance over selected edge types; max_d+1 if unreachable."""
        if a == b:
            return 0
        seen, q = {a}, deque([(a, 0)])
        while q:
            cur, d = q.popleft()
            if d >= max_d:
                continue
            for nxt in self.neighbors(cur, types):
                if nxt == b:
                    return d + 1
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, d + 1))
        return max_d + 1

    def connected_block_sets(self, sizes=(2, 3), types: set[str] | None = None,
                             rng=None) -> list[list[str]]:
        """Sample connected sets of code nodes (for L3-style tasks)."""
        import random as _r
        rng = rng or _r.Random(0)
        types = types or CONTRACT_EDGES
        out = []
        code_ids = [n.id for n in self.code_nodes()]
        for size in sizes:
            for seed_id in code_ids:
                grp = [seed_id]
                frontier = [x for x in self.neighbors(seed_id, types) if x in code_ids]
                rng.shuffle(frontier)
                for f in frontier:
                    if len(grp) >= size:
                        break
                    if f not in grp:
                        grp.append(f)
                if len(grp) == size:
                    out.append(sorted(grp))
        uniq = sorted({tuple(g) for g in out})
        return [list(g) for g in uniq]

    # ----------------------------------------------------- files & segments
    def file_segments(self, path: str) -> list[Segment]:
        src = self.files[path]
        lines = src.splitlines()
        marks = sorted([n for n in self.nodes.values() if n.file == path
                        and n.kind != "class"], key=lambda n: n.lineno)
        # class nodes overlap their methods; represent class header lines as text
        segs: list[Segment] = []
        cur = 1
        for n in marks:
            if n.lineno > cur:
                txt = "\n".join(lines[cur - 1:n.lineno - 1])
                segs.append(Segment("text", None, cur, n.lineno - 1, txt))
            segs.append(Segment("block", n.id, n.lineno, n.end_lineno,
                                "\n".join(lines[n.lineno - 1:n.end_lineno])))
            cur = n.end_lineno + 1
        if cur <= len(lines):
            segs.append(Segment("text", None, cur, len(lines),
                                "\n".join(lines[cur - 1:])))
        return segs

    def map_frame(self, file: str, line: int) -> str | None:
        """Map a traceback frame to the containing node (innermost)."""
        best = None
        for n in self.nodes.values():
            if n.file == file and n.lineno <= line <= n.end_lineno and n.kind != "class":
                if best is None or (n.end_lineno - n.lineno) < \
                        (best.end_lineno - best.lineno):
                    best = n
        return best.id if best else None

    def replace_node_source(self, files: dict[str, str], node_id: str,
                            new_source: str) -> dict[str, str]:
        """Return a new files dict with node's line span replaced by new_source."""
        n = self.nodes[node_id]
        lines = files[n.file].splitlines()
        new_lines = new_source.rstrip("\n").splitlines()
        out = lines[:n.lineno - 1] + new_lines + lines[n.end_lineno:]
        nf = dict(files)
        nf[n.file] = "\n".join(out) + "\n"
        return nf

    def tests_covering(self, node_id: str) -> list[str]:
        """Tests with a direct TESTS edge to node_id."""
        return sorted({a for a, b, t in self.edges if t == "TESTS" and b == node_id})
