"""Metrics for Exp1 (reconstruction) and Exp2 (repair ladder), plus gates.

Unsupported-edit accounting is AST-level: a node is "changed" if its AST dump
differs between the mutated (input) repo and the final repo, or if it exists
on only one side; changed nodes outside the injected fault region are
unsupported. This catches collateral rewrites that token-level diffing under
canvas padding would miss.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

from ..synrepo.episodes import Episode
from ..synrepo.graph import RepoGraph
from ..utils import bootstrap_ci
from .staticcheck import check_repo


def _node_dumps(files: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        g = RepoGraph.from_files(files)
    except SyntaxError:
        # fall back per-file: unparseable files contribute a sentinel node
        for path, src in files.items():
            try:
                ast.parse(src)
            except SyntaxError:
                out[f"{path}::<unparseable>"] = "SYNTAX_ERROR"
        return out
    for nid, n in g.nodes.items():
        if n.kind == "class":
            continue
        try:
            out[nid] = ast.dump(ast.parse(n.source))
        except SyntaxError:
            out[nid] = "SYNTAX_ERROR"
    return out


def changed_nodes_between(files_a: dict[str, str],
                          files_b: dict[str, str]) -> list[str]:
    da, db = _node_dumps(files_a), _node_dumps(files_b)
    changed = {nid for nid in set(da) | set(db)
               if da.get(nid) != db.get(nid)}
    return sorted(changed)


@dataclass
class EpisodeMetrics:
    episode_id: str
    arm: str
    success: bool
    rounds_to_fix: int | None
    regression_final: bool
    nfe: int
    tokens_remasked: int
    loc_hit1: bool
    loc_hit3: bool
    n_changed: int
    n_unsupported: int
    touched_truth: bool
    consistency_errors: int
    cross_file: bool
    op: str
    failure_type: str


def score_episode(ep: Episode, result) -> EpisodeMetrics:
    truth = set(ep.changed_nodes)
    changed = changed_nodes_between(ep.files_bug, result.final_files)
    unsupported = [c for c in changed if c not in truth]
    r1 = result.round1_blocks
    return EpisodeMetrics(
        episode_id=ep.episode_id, arm=result.arm, success=result.success,
        rounds_to_fix=result.rounds_to_fix,
        regression_final=result.regression_final,
        nfe=result.nfe_total, tokens_remasked=result.tokens_remasked_total,
        loc_hit1=any(t in r1[:1] for t in truth),
        loc_hit3=any(t in r1[:3] for t in truth),
        n_changed=len(changed), n_unsupported=len(unsupported),
        touched_truth=any(c in truth for c in changed),
        consistency_errors=len(check_repo(result.final_files)),
        cross_file=ep.cross_file, op=ep.op, failure_type=ep.failure_type)


def aggregate_arm(rows: list[EpisodeMetrics], seed: int = 0) -> dict:
    if not rows:
        return {}
    succ = [1.0 if r.success else 0.0 for r in rows]
    m, lo, hi = bootstrap_ci(succ, seed=seed)
    fixes = [r.rounds_to_fix for r in rows if r.rounds_to_fix is not None]
    unsup_rate = [1.0 if r.n_unsupported > 0 else 0.0 for r in rows]
    um, ulo, uhi = bootstrap_ci(unsup_rate, seed=seed)
    out = {
        "n": len(rows),
        "pass_at_budget": m, "pass_ci": [lo, hi],
        "median_rounds_to_fix": (sorted(fixes)[len(fixes) // 2]
                                 if fixes else None),
        "regression_rate": sum(r.regression_final for r in rows) / len(rows),
        "unsupported_edit_rate": um, "unsupported_ci": [ulo, uhi],
        "mean_unsupported_edits": sum(r.n_unsupported for r in rows) / len(rows),
        "mean_tokens_remasked": sum(r.tokens_remasked for r in rows) / len(rows),
        "mean_nfe": sum(r.nfe for r in rows) / len(rows),
        "loc_top1": sum(r.loc_hit1 for r in rows) / len(rows),
        "loc_top3": sum(r.loc_hit3 for r in rows) / len(rows),
        "mean_consistency_errors": sum(r.consistency_errors for r in rows)
        / len(rows),
    }
    for stratum in ("cross_file", "single_file"):
        sel = [r for r in rows if r.cross_file == (stratum == "cross_file")]
        if sel:
            out[f"pass_{stratum}"] = sum(r.success for r in sel) / len(sel)
            out[f"n_{stratum}"] = len(sel)
    return out


def evaluate_gates(agg: dict[str, dict]) -> dict:
    """G2: oracle beats full-regen by >=10 pts. G3: (d) or (e) recovers >=50%
    of the (a)->(f) gap AND beats (c) AND beats (g)."""
    out = {}
    a = agg.get("a_full", {}).get("pass_at_budget")
    f = agg.get("f_oracle", {}).get("pass_at_budget")
    if a is not None and f is not None:
        out["G2_oracle_minus_full"] = f - a
        out["G2_pass"] = (f - a) >= 0.10
        for arm in ("d_heuristic", "e_learned"):
            x = agg.get(arm, {}).get("pass_at_budget")
            if x is None:
                continue
            gap = (x - a) / (f - a) if (f - a) > 1e-9 else 0.0
            c_val = agg.get("c_confidence", {}).get("pass_at_budget")
            g_val = agg.get("g_ar_heuristic", {}).get("pass_at_budget")
            beats_c = None if c_val is None else x > c_val
            beats_g = None if g_val is None else x > g_val
            clauses = [gap >= 0.5] + [v for v in (beats_c, beats_g)
                                      if v is not None]
            out[f"G3_{arm}"] = {"gap_recovered": gap, "beats_c": beats_c,
                                "beats_g": beats_g,
                                "clauses_unevaluated": [n for n, v in
                                    (("beats_c", beats_c), ("beats_g", beats_g))
                                    if v is None],
                                "pass": all(clauses)}
        out["G3_pass"] = any(v.get("pass") for k, v in out.items()
                             if k.startswith("G3_") and isinstance(v, dict))
    return out


# ------------------------------------------------------------ Exp1 metrics

@dataclass
class ReconMetrics:
    task_id: str
    model: str
    mode: str
    n_blocks: int
    exact_match: bool
    ast_match: bool
    tests_pass: bool
    consistency_errors: int
    coadapt_ok: bool | None      # signature co-adaptation probe (pairs only)


def ast_equal(src_a: str, src_b: str) -> bool:
    try:
        return ast.dump(ast.parse(src_a)) == ast.dump(ast.parse(src_b))
    except SyntaxError:
        return False


def coadaptation_ok(files: dict[str, str], caller_id: str,
                    callee_id: str) -> bool | None:
    """Does the regenerated caller's call match the regenerated callee's
    signature (name + positional arity)?"""
    try:
        g = RepoGraph.from_files(files)
    except SyntaxError:
        return False
    if callee_id not in g.nodes or caller_id not in g.nodes:
        return False
    callee = g.nodes[callee_id]
    try:
        ctree = ast.parse(g.nodes[caller_id].source)
    except SyntaxError:
        return False
    n_params = len([p for p in callee.params if p != "self"])
    found = False
    for call in ast.walk(ctree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) \
                and call.func.id == callee.name:
            found = True
            if len(call.args) + len(call.keywords) != n_params:
                return False
    return found
