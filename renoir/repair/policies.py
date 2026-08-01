"""Repair-policy ladder — arms (a)-(g) of Exp2 (§4.5).

A policy maps the current evidence to a re-mask plan:
  RemaskPlan(block_ids, rho, family)
    block_ids: which blocks to reopen (ordered by priority)
    rho:       fraction of each block's canvas to re-noise (1.0 = full)
    family:    'diffusion' or 'ar' (arm (g) is AR)

Selective arms (b)-(f) share the same k (blocks_per_round) so masked-token
budgets are matched; (a) reopens the whole implicated region by design; (g)
uses arm (d)'s localization with the AR generator — the confound control
that separates "better localization" from "diffusion re-masking".
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..controller.localizer import heuristic_scores, rank_nodes
from ..controller.scorer import LearnedScorer
from ..synrepo.graph import RepoGraph
from ..synrepo.harness import (ExecResult, frames_to_nodes, import_error_nodes,
                               node_coverage_sets)

ARMS = ["a_full", "b_random", "c_confidence", "d_heuristic", "e_learned",
        "f_oracle", "g_ar_heuristic"]


@dataclass
class RemaskPlan:
    block_ids: list[str]
    rho: float = 1.0
    family: str = "diffusion"
    scores: dict[str, float] = field(default_factory=dict)


def implicated_region(graph: RepoGraph, res: ExecResult) -> list[str]:
    """All code nodes touched by failing evidence (arm (a)'s region)."""
    out: set[str] = set()
    cov = node_coverage_sets(graph, res)
    for nid, per in cov.items():
        if any(per.get(t) for t in res.failing_names()):
            out.add(nid)
    for t in res.failing:
        out.update(n for n in frames_to_nodes(graph, t)
                   if graph.nodes[n].kind != "test")
    out.update(import_error_nodes(graph, res))
    code = {n.id for n in graph.code_nodes()}
    region = sorted(out & code)
    return region or sorted(code)


def make_plan(arm: str, graph: RepoGraph, res: ExecResult, *,
              truth: list[str] | None = None,
              scorer: LearnedScorer | None = None,
              conf_by_block: dict[str, float] | None = None,
              changed_last_round: set[str] | None = None,
              rng: random.Random | None = None,
              k: int = 2, rho: float = 1.0) -> RemaskPlan:
    rng = rng or random.Random(0)
    code_ids = [n.id for n in graph.code_nodes()]

    if arm == "a_full":
        return RemaskPlan(block_ids=implicated_region(graph, res), rho=1.0)
    if arm == "b_random":
        ids = list(code_ids)
        rng.shuffle(ids)
        return RemaskPlan(block_ids=ids[:k], rho=rho)
    if arm == "c_confidence":
        assert conf_by_block is not None, "arm (c) needs per-block confidences"
        order = sorted(conf_by_block, key=lambda b: conf_by_block[b])
        return RemaskPlan(block_ids=order[:k], rho=rho,
                          scores={b: -c for b, c in conf_by_block.items()})
    if arm in ("d_heuristic", "g_ar_heuristic"):
        s = heuristic_scores(graph, res, changed_last_round)
        order = [n for n in rank_nodes(s) if n in code_ids]
        return RemaskPlan(block_ids=order[:k], rho=rho, scores=s,
                          family="ar" if arm == "g_ar_heuristic" else "diffusion")
    if arm == "e_learned":
        assert scorer is not None, "arm (e) needs a trained scorer"
        s = scorer.score_nodes(graph, res, changed_last_round)
        order = [n for n in rank_nodes(s) if n in code_ids]
        return RemaskPlan(block_ids=order[:k], rho=rho, scores=s)
    if arm == "f_oracle":
        assert truth is not None
        return RemaskPlan(block_ids=[t for t in truth if t in code_ids] or
                          code_ids[:1], rho=rho)
    raise ValueError(arm)


def positions_for_plan(plan: RemaskPlan, enc, tokenizer, rng: random.Random,
                       conf_positions: dict[int, float] | None = None,
                       ) -> dict[str, list[int]]:
    """Turn a plan into absolute canvas positions to re-noise.
    rho < 1: arm (c) drops the lowest-confidence rho fraction; others random."""
    out: dict[str, list[int]] = {}
    for bid in plan.block_ids:
        if bid not in enc.block_spans:
            continue
        s, e = enc.block_spans[bid]
        pos = list(range(s, e))
        if plan.rho >= 1.0:
            out[bid] = pos
            continue
        n = max(1, int(round(plan.rho * len(pos))))
        if conf_positions:
            pos = sorted(pos, key=lambda p: conf_positions.get(p, 1.0))
            out[bid] = sorted(pos[:n])
        else:
            out[bid] = sorted(rng.sample(pos, n))
    return out
