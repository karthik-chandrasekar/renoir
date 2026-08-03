"""The repair loop (Exp2 episode runner).

Round k: run tests -> extract evidence -> policy plan -> serialize current
repo with the chosen blocks as canvases -> decode (diffusion or AR) ->
splice -> repeat. Stops on success (all originally-failing tests pass, no
originally-passing test broken) or when the round budget is exhausted.

Budget ledger per episode: rounds, harness runs, NFEs, tokens re-masked,
wall time. All arms share max_rounds and decode_steps; selective arms share
k; arm (a)'s larger masked-token count is the point and is reported.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..controller.scorer import LearnedScorer
from ..data.serialize import (SerializeConfig, decode_canvas, serialize_task,
                              splice_block)
from ..modeling.ar import ar_generate_blocks
from ..modeling.attention_masks import build_attention_mask
from ..modeling.diffusion import diffusion_decode, score_token_confidence
from ..synrepo.episodes import Episode
from ..synrepo.graph import RepoGraph
from ..synrepo.harness import run_repo
from ..utils import rng_from
from .policies import RemaskPlan, make_plan, positions_for_plan


@dataclass
class LoopConfig:
    arm: str = "d_heuristic"
    max_rounds: int = 4
    k: int = 2
    rho: float = 1.0
    decode_steps: int = 16
    decode_mode: str = "joint"
    max_len: int = 1536
    gate_distance: int = 1
    per_test_timeout: int = 5
    harness_timeout: int = 45
    device: str = "cpu"
    shift: bool = True
    attention_mode: str = "bsem"      # bsem | bfix (diffusion arms)


@dataclass
class RoundRecord:
    round: int
    plan_blocks: list[str]
    tokens_remasked: int
    nfe: int
    failing_after: list[str]
    syntax_error: bool


@dataclass
class EpisodeResult:
    episode_id: str
    arm: str
    success: bool
    rounds_used: int
    rounds_to_fix: int | None
    regression_final: bool
    nfe_total: int
    tokens_remasked_total: int
    harness_runs: int
    wall_time: float
    final_files: dict[str, str]
    round1_blocks: list[str]
    rounds: list[RoundRecord] = field(default_factory=list)


def _success(res, ep: Episode) -> tuple[bool, bool]:
    """(fixed, regression): originally-failing all pass; originally-passing
    still pass."""
    now_pass = res.passing_names()
    now_fail = res.failing_names()
    fixed = all(t in now_pass for t in ep.failing_tests) and not res.import_errors
    regression = any(t in now_fail for t in ep.passing_tests)
    return fixed and not regression, regression


def _apply_block_edits(graph: RepoGraph, files: dict[str, str],
                       edits: dict[str, str]) -> tuple[dict[str, str], int]:
    """Splice decoded block texts. Bottom-up per file (so earlier line spans
    stay valid), with a syntax guard: a proposal that leaves its file
    unparseable is rejected — the round's budget is still charged, but broken
    text never enters the repo (identical filter for all arms).
    Returns (new_files, n_rejected)."""
    import ast as _ast
    order = sorted(edits, key=lambda b: (graph.nodes[b].file,
                                         -graph.nodes[b].lineno))
    cur = files
    rejected = 0
    for bid in order:
        cand = splice_block(graph, cur, bid, edits[bid])
        try:
            _ast.parse(cand[graph.nodes[bid].file])
            cur = cand
        except SyntaxError:
            rejected += 1
    return cur, rejected


def run_episode(ep: Episode, cfg: LoopConfig, model, tokenizer, *,
                scorer: LearnedScorer | None = None,
                seed: int = 0) -> EpisodeResult:
    t_start = time.time()
    files = dict(ep.files_bug)
    scfg = SerializeConfig(max_len=cfg.max_len, gate_distance=cfg.gate_distance)
    nfe_total = 0
    tokens_total = 0
    harness_runs = 0
    rounds: list[RoundRecord] = []
    round1_blocks: list[str] = []
    changed_last: set[str] = set()
    success = False
    rounds_to_fix = None
    regression_final = False

    for rnd in range(1, cfg.max_rounds + 1):
        res = run_repo(files, timeout=cfg.harness_timeout,
                       per_test_timeout=cfg.per_test_timeout)
        harness_runs += 1
        ok, regression = _success(res, ep)
        if ok:
            success = True
            rounds_to_fix = rnd - 1
            regression_final = False
            break
        regression_final = regression
        graph = RepoGraph.from_files(files)

        # --- arm (c) extra evidence: per-block self-confidence (1 NFE)
        conf_by_block = None
        conf_positions = None
        if cfg.arm == "c_confidence":
            probe_blocks = [n.id for n in graph.code_nodes()]
            probe = None
            while probe_blocks:
                probe = serialize_task(graph, files, probe_blocks, tokenizer,
                                       scfg, layout="diffusion",
                                       failure_text="")
                if probe is not None:
                    break
                probe_blocks = sorted(
                    probe_blocks,
                    key=lambda b: -(graph.nodes[b].end_lineno
                                    - graph.nodes[b].lineno))[1:]
            if probe is not None:
                T = ((len(probe.input_ids) + 63) // 64) * 64
                attn = build_attention_mask(probe, None, T,
                                            mode=cfg.attention_mode)
                pos = [p for s, e in probe.block_spans.values()
                       for p in range(s, e)]
                conf_positions = score_token_confidence(
                    model, tokenizer, probe.input_ids, attn, pos,
                    shift=cfg.shift, device=cfg.device)
                nfe_total += 1
                conf_by_block = {}
                for bid, (s, e) in probe.block_spans.items():
                    vals = [conf_positions[p] for p in range(s, e)
                            if p in conf_positions]
                    conf_by_block[bid] = sum(vals) / max(1, len(vals))
            else:
                # cannot fit any probe: degrade to random selection
                conf_by_block = {n.id: 0.0 for n in graph.code_nodes()}

        rng = rng_from("loop", ep.episode_id, cfg.arm, seed, rnd)
        plan = make_plan(cfg.arm, graph, res, truth=ep.changed_nodes,
                         scorer=scorer, conf_by_block=conf_by_block,
                         changed_last_round=changed_last, rng=rng,
                         k=cfg.k, rho=cfg.rho)
        if rnd == 1:
            round1_blocks = list(plan.block_ids)

        # --- serialize with the chosen blocks as canvases (shrink to fit)
        blocks = [b for b in plan.block_ids if b in graph.nodes]
        enc = None
        while blocks:
            enc = serialize_task(graph, files, blocks, tokenizer, scfg,
                                 layout="ar" if plan.family == "ar"
                                 else "diffusion", failure_text=None,
                                 slack_override={b: 40 for b in blocks})
            if enc is not None:
                break
            blocks = blocks[:-1]
        if enc is None:
            rounds.append(RoundRecord(rnd, [], 0, 0,
                                      sorted(res.failing_names()), False))
            continue

        # --- generate
        syntax_error = False
        if plan.family == "ar":
            gen = ar_generate_blocks(model, tokenizer, enc, device=cfg.device)
            nfe_total += gen.n_forward
            tokens_total += gen.tokens_written
            files, n_rej = _apply_block_edits(graph, files, gen.block_texts)
            syntax_error = n_rej > 0
            n_remasked = gen.tokens_written
        else:
            mask_pos = positions_for_plan(plan, enc, tokenizer, rng,
                                          conf_positions=conf_positions)
            n_remasked = sum(len(v) for v in mask_pos.values())
            tokens_total += n_remasked
            T = ((len(enc.input_ids) + 63) // 64) * 64
            attn = build_attention_mask(enc, None, T, mode=cfg.attention_mode)
            dr = diffusion_decode(model, tokenizer, enc, mask_pos,
                                  steps=cfg.decode_steps,
                                  mode=cfg.decode_mode, attn_mask=attn,
                                  graph=graph, shift=cfg.shift,
                                  device=cfg.device)
            nfe_total += dr.n_forward
            edits = {}
            for bid in mask_pos:
                s, e = enc.block_spans[bid]
                edits[bid] = decode_canvas(tokenizer, dr.ids[s:e])
            files, n_rej = _apply_block_edits(graph, files, edits)
            syntax_error = n_rej > 0
        changed_last = set(blocks)

        rounds.append(RoundRecord(rnd, blocks, n_remasked, nfe_total,
                                  sorted(res.failing_names()), syntax_error))

    if not success:
        res = run_repo(files, timeout=cfg.harness_timeout,
                       per_test_timeout=cfg.per_test_timeout)
        harness_runs += 1
        success, regression_final = _success(res, ep)
        if success:
            rounds_to_fix = cfg.max_rounds

    return EpisodeResult(
        episode_id=ep.episode_id, arm=cfg.arm, success=success,
        rounds_used=len(rounds), rounds_to_fix=rounds_to_fix,
        regression_final=regression_final, nfe_total=nfe_total,
        tokens_remasked_total=tokens_total, harness_runs=harness_runs,
        wall_time=time.time() - t_start, final_files=files,
        round1_blocks=round1_blocks, rounds=rounds)
