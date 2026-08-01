"""Fault injection via mutation operators.

Each operator transforms one node's AST (or, for multi-node operators, a
coupled set of nodes) and returns the exact set of changed node ids — the
free ground-truth fault region used by the oracle arm and all localization
metrics. Operators never touch import lines, so every injected bug is
repairable purely by regenerating blocks.

Operator classes (holdout key = op name):
  value:      flip_comparison, off_by_one, wrong_arith, mutate_return,
              remove_round, const_value, swap_call
  control:    delete_guard, drop_call
  signature:  wrong_default_get, swap_def_params, reorder_call_args
  multi-node: add_param_partial, inconsistent_pair   (cross-file capable)
"""
from __future__ import annotations

import ast
import copy
import random
from dataclasses import dataclass, field

from .graph import Node, RepoGraph

# ----------------------------------------------------------------------------


@dataclass
class MutationResult:
    op: str
    changed_nodes: list[str]
    files: dict[str, str]           # mutated repo
    meta: dict = field(default_factory=dict)

    @property
    def cross_file(self) -> bool:
        return len({nid.split("::")[0] for nid in self.changed_nodes}) > 1

    @property
    def multi_node(self) -> bool:
        return len(self.changed_nodes) > 1


def _parse_node(node: Node) -> ast.Module:
    return ast.parse(node.source)


def _indent_of(files: dict[str, str], node: Node) -> str:
    line = files[node.file].splitlines()[node.lineno - 1]
    return line[: len(line) - len(line.lstrip())]


def _unparse_with_indent(tree: ast.Module, indent: str) -> str:
    out = ast.unparse(tree)
    if not indent:
        return out
    return "\n".join(indent + ln if ln.strip() else ln for ln in out.splitlines())


def _splice(graph: RepoGraph, files: dict[str, str], node: Node,
            tree: ast.Module) -> dict[str, str]:
    new_src = _unparse_with_indent(tree, _indent_of(files, node))
    return graph.replace_node_source(files, node.id, new_src)


# --------------------------------------------------------------- single-node

_CMP_SWAPS = {ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq],
              ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt, ast.GtE],
              ast.Gt: [ast.GtE, ast.Lt], ast.GtE: [ast.Gt, ast.LtE]}

_ARITH_SWAPS = {ast.Add: [ast.Sub], ast.Sub: [ast.Add],
                ast.Mult: [ast.Add, ast.Sub], ast.Div: [ast.Mult]}


def op_flip_comparison(node: Node, tree: ast.Module, rng: random.Random):
    sites = [c for c in ast.walk(tree) if isinstance(c, ast.Compare)
             and type(c.ops[0]) in _CMP_SWAPS]
    if not sites:
        return None
    c = rng.choice(sites)
    c.ops[0] = rng.choice(_CMP_SWAPS[type(c.ops[0])])()
    return tree


def op_off_by_one(node: Node, tree: ast.Module, rng: random.Random):
    sites = [c for c in ast.walk(tree)
             if isinstance(c, ast.Constant) and isinstance(c.value, int)
             and not isinstance(c.value, bool)]
    if not sites:
        return None
    c = rng.choice(sites)
    c.value = c.value + rng.choice([-1, 1])
    return tree


def op_wrong_arith(node: Node, tree: ast.Module, rng: random.Random):
    sites = [b for b in ast.walk(tree) if isinstance(b, ast.BinOp)
             and type(b.op) in _ARITH_SWAPS]
    if not sites:
        return None
    b = rng.choice(sites)
    b.op = rng.choice(_ARITH_SWAPS[type(b.op)])()
    return tree


def op_mutate_return(node: Node, tree: ast.Module, rng: random.Random):
    rets = [r for r in ast.walk(tree) if isinstance(r, ast.Return)
            and r.value is not None and not isinstance(r.value, ast.Constant)]
    if not rets:
        return None
    r = rng.choice(rets)
    r.value = ast.BinOp(left=r.value, op=rng.choice([ast.Add(), ast.Sub()]),
                        right=ast.Constant(rng.randint(1, 5)))
    return tree


def op_remove_round(node: Node, tree: ast.Module, rng: random.Random):
    class T(ast.NodeTransformer):
        def __init__(self):
            self.hit = False

        def visit_Call(self, n: ast.Call):
            self.generic_visit(n)
            if (not self.hit and isinstance(n.func, ast.Name)
                    and n.func.id == "round" and n.args):
                self.hit = True
                return n.args[0]
            return n
    t = T()
    tree = t.visit(tree)
    return tree if t.hit else None


def op_wrong_default_get(node: Node, tree: ast.Module, rng: random.Random):
    sites = [c for c in ast.walk(tree) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Attribute) and c.func.attr == "get"
             and len(c.args) == 2]
    if not sites:
        return None
    rng.choice(sites).args.pop()          # .get(k, d) -> .get(k): None leaks
    return tree


def op_delete_guard(node: Node, tree: ast.Module, rng: random.Random):
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef) or len(fn.body) < 2:
        return None
    guards = [s for s in fn.body if isinstance(s, ast.If) and any(
        isinstance(x, (ast.Raise, ast.Return)) for x in s.body) and not s.orelse]
    if not guards:
        return None
    fn.body.remove(rng.choice(guards))
    if not fn.body:
        return None
    return tree


def op_drop_call(node: Node, tree: ast.Module, rng: random.Random):
    sites = [s for s in ast.walk(tree) if isinstance(s, ast.Assign)
             and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name)
             and len(s.value.args) == 1 and not s.value.keywords]
    if not sites:
        return None
    s = rng.choice(sites)
    s.value = s.value.args[0]             # v = f(x)  ->  v = x
    return tree


def op_swap_def_params(node: Node, tree: ast.Module, rng: random.Random):
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef):
        return None
    args = [a for a in fn.args.args if a.arg != "self"]
    if len(args) < 2:
        return None
    i, j = 0, 1
    k = fn.args.args.index(args[i]), fn.args.args.index(args[j])
    fn.args.args[k[0]], fn.args.args[k[1]] = fn.args.args[k[1]], fn.args.args[k[0]]
    return tree


def op_reorder_call_args(node: Node, tree: ast.Module, rng: random.Random):
    sites = [c for c in ast.walk(tree) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name) and len(c.args) == 2
             and not c.keywords
             and ast.dump(c.args[0]) != ast.dump(c.args[1])]
    if not sites:
        return None
    c = rng.choice(sites)
    c.args[0], c.args[1] = c.args[1], c.args[0]
    return tree


SINGLE_NODE_OPS = {
    "flip_comparison": op_flip_comparison,
    "off_by_one": op_off_by_one,
    "wrong_arith": op_wrong_arith,
    "mutate_return": op_mutate_return,
    "remove_round": op_remove_round,
    "wrong_default_get": op_wrong_default_get,
    "delete_guard": op_delete_guard,
    "drop_call": op_drop_call,
    "swap_def_params": op_swap_def_params,
    "reorder_call_args": op_reorder_call_args,
}


# ------------------------------------------------------------------- consts

def op_const_value(node: Node, rng: random.Random) -> str | None:
    """Const nodes: NAME = value  -> perturbed value (source-level)."""
    try:
        tree = ast.parse(node.source)
        assign = tree.body[0]
        assert isinstance(assign, ast.Assign)
    except Exception:
        return None
    v = assign.value
    if isinstance(v, ast.Constant) and isinstance(v.value, bool):
        return None
    if isinstance(v, ast.Constant) and isinstance(v.value, int):
        v.value = v.value + rng.choice([-3, -2, -1, 1, 2, 3])
    elif isinstance(v, ast.Constant) and isinstance(v.value, float):
        delta = rng.choice([-0.15, -0.1, 0.1, 0.2])
        v.value = round(max(0.01, v.value + delta), 2)
    elif isinstance(v, ast.Constant) and isinstance(v.value, str):
        v.value = v.value + "x"
    elif isinstance(v, ast.Dict) and v.values:
        i = rng.randrange(len(v.values))
        val = v.values[i]
        if isinstance(val, ast.Constant) and isinstance(val.value, float):
            val.value = round(val.value + rng.choice([0.1, 0.2, -0.1]), 2)
            val.value = round(max(0.01, val.value), 2)
        else:
            return None
    else:
        return None
    return ast.unparse(tree)


# ----------------------------------------------------------- swap_call (ctx)

def op_swap_call(graph: RepoGraph, node: Node, tree: ast.Module,
                 rng: random.Random):
    """Replace one direct call f(...) with a *visible* same-arity function g."""
    visible: dict[str, str] = {}
    for nid2, n2 in graph.nodes.items():
        if n2.kind != "function":
            continue
        same_file = n2.file == node.file
        imported = graph._import_map.get(node.file, {}).get(n2.name) == n2.file
        if same_file or imported:
            visible[n2.name] = nid2
    sites = [c for c in ast.walk(tree) if isinstance(c, ast.Call)
             and isinstance(c.func, ast.Name) and c.func.id in visible]
    rng.shuffle(sites)
    for c in sites:
        cur = graph.nodes[visible[c.func.id]]
        cands = [nm for nm, nid2 in visible.items()
                 if nm != c.func.id
                 and len([p for p in graph.nodes[nid2].params if p != "self"])
                 == len(c.args)]
        if cands:
            c.func.id = rng.choice(cands)
            return tree
    return None


# ------------------------------------------------------------- multi-node ops

def op_add_param_partial(graph: RepoGraph, files: dict[str, str],
                         rng: random.Random) -> MutationResult | None:
    """Add a required param to a def and update only a subset of callers."""
    cands = []
    for n in graph.function_nodes():
        if n.kind != "function":
            continue
        callers = sorted({a for a, b, t in graph.edges
                          if t == "CALLS" and b == n.id})
        if len(callers) >= 2:
            cands.append((n, callers))
    if not cands:
        return None
    n, callers = rng.choice(cands)
    # mutate the def
    tree = _parse_node(n)
    fn = tree.body[0]
    fn.args.args.append(ast.arg(arg="bump"))
    fn.body.insert(0, ast.parse("_ = bump").body[0])
    new_files = _splice(graph, files, n, tree)
    changed = [n.id]
    # update all callers except one (graph line spans still valid: single splice
    # per file per step, so rebuild the graph after each splice)
    keep_stale = rng.choice(callers)
    for cid in callers:
        if cid == keep_stale:
            continue
        g2 = RepoGraph.from_files(new_files)
        cn = g2.nodes[cid]
        ctree = ast.parse(cn.source)
        hit = False
        for call in ast.walk(ctree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) \
                    and call.func.id == n.name:
                call.args.append(ast.Constant(0))
                hit = True
        if not hit:
            continue
        new_files = _splice(g2, new_files, cn, ctree)
        changed.append(cid)
    if len(changed) < 2:
        return None
    return MutationResult(op="add_param_partial", changed_nodes=sorted(changed),
                          files=new_files, meta={"stale_caller": keep_stale})


def op_inconsistent_pair(graph: RepoGraph, files: dict[str, str],
                         rng: random.Random) -> MutationResult | None:
    """Mutate a callee's return AND one of its callers — coupled wrong values."""
    pairs = []
    for a, b, t in graph.edges:
        if t != "CALLS":
            continue
        if graph.nodes[a].kind in ("function", "method") and \
                graph.nodes[b].kind == "function":
            pairs.append((graph.nodes[b], graph.nodes[a]))   # (callee, caller)
    if not pairs:
        return None
    rng.shuffle(pairs)
    for callee, caller in pairs:
        t1 = op_mutate_return(callee, _parse_node(callee), rng)
        if t1 is None:
            continue
        new_files = _splice(graph, files, callee, t1)
        g2 = RepoGraph.from_files(new_files)
        caller2 = g2.nodes[caller.id]
        for op in (op_off_by_one, op_wrong_arith, op_flip_comparison):
            t2 = op(caller2, ast.parse(caller2.source), rng)
            if t2 is not None:
                new_files = _splice(g2, new_files, caller2, t2)
                return MutationResult(op="inconsistent_pair",
                                      changed_nodes=sorted([callee.id, caller.id]),
                                      files=new_files)
    return None


MULTI_NODE_OPS = {
    "add_param_partial": op_add_param_partial,
    "inconsistent_pair": op_inconsistent_pair,
}

ALL_OPS = list(SINGLE_NODE_OPS) + ["const_value", "swap_call"] + list(MULTI_NODE_OPS)


# ----------------------------------------------------------------- injection

def inject(graph: RepoGraph, files: dict[str, str], rng: random.Random,
           allowed_ops: list[str] | None = None,
           max_tries: int = 30) -> MutationResult | None:
    """Apply one applicable operator; returns None if none applied."""
    ops = list(allowed_ops or ALL_OPS)
    code_nodes = graph.code_nodes()
    for _ in range(max_tries):
        op = rng.choice(ops)
        if op in MULTI_NODE_OPS:
            res = MULTI_NODE_OPS[op](graph, files, rng)
            if res:
                return res
            continue
        if op == "const_value":
            consts = [n for n in code_nodes if n.kind == "const"]
            if not consts:
                continue
            n = rng.choice(consts)
            new_src = op_const_value(n, rng)
            if new_src is None:
                continue
            return MutationResult(op=op, changed_nodes=[n.id],
                                  files=graph.replace_node_source(files, n.id, new_src))
        # function/method single-node ops
        fns = [n for n in code_nodes if n.kind in ("function", "method")]
        if not fns:
            continue
        n = rng.choice(fns)
        tree = _parse_node(n)
        if op == "swap_call":
            new_tree = op_swap_call(graph, n, copy.deepcopy(tree), rng)
        else:
            new_tree = SINGLE_NODE_OPS[op](n, copy.deepcopy(tree), rng)
        if new_tree is None:
            continue
        if ast.dump(new_tree) == ast.dump(tree):
            continue
        return MutationResult(op=op, changed_nodes=[n.id],
                              files=_splice(graph, files, n, new_tree))
    return None
