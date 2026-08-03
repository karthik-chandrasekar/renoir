#!/usr/bin/env python3
"""Exp1 (C1/C2): reconstruction ablations on held-out repos.
Blocks: semantic (B-sem) vs fixed windows (B-fix); denoising: joint vs
independent vs sequential; AR baseline; signature co-adaptation probe."""
import argparse, sys, random
sys.path.insert(0, ".")
import torch
from renoir.synrepo.generator import GenConfig, generate_repo
from renoir.synrepo.graph import RepoGraph, CONTRACT_EDGES
from renoir.synrepo.harness import run_repo
from renoir.data.serialize import (SerializeConfig, get_tokenizer,
                                   serialize_task, decode_canvas, splice_block,
                                   fixed_windows)
from renoir.modeling.backbone import BackboneConfig, build_backbone
from renoir.modeling.attention_masks import build_attention_mask
from renoir.modeling.diffusion import diffusion_decode
from renoir.modeling.ar import ar_generate_blocks
from renoir.eval.metrics import ReconMetrics, ast_equal, coadaptation_ok
from renoir.eval.staticcheck import check_repo
from renoir.utils import load_yaml, write_jsonl, rng_from, to_jsonable


def load_model(path, kind, tokenizer, device):
    if path:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(path,
                                                 attn_implementation="eager")
    else:
        m = build_backbone(BackboneConfig(kind=kind), tokenizer)
    m.to(device); m.eval(); return m


def run_task(model, tokenizer, graph, files, targets, mode, attention_mode,
             scfg, steps, device, family):
    layout = "ar" if family == "bar" else "diffusion"
    enc = serialize_task(graph, files, targets, tokenizer, scfg, layout=layout,
                         slack_override={t: 40 for t in targets})
    if enc is None:
        return None, None
    if family == "bar":
        gen = ar_generate_blocks(model, tokenizer, enc, device=device)
        out_files = files
        for bid, text in gen.block_texts.items():
            out_files = splice_block(graph, out_files, bid, text)
        return enc, out_files
    T = ((len(enc.input_ids) + 63) // 64) * 64
    attn = build_attention_mask(enc, None, T, mode=attention_mode)
    spans = enc.block_spans
    if family == "bfix":
        spans = fixed_windows(enc.block_spans, window=128)
    mask_pos = {b: list(range(s, e)) for b, (s, e) in spans.items()}
    dr = diffusion_decode(model, tokenizer, enc, mask_pos, steps=steps,
                          mode=mode, attn_mask=attn, graph=graph,
                          device=device)
    out_files = files
    for bid, (s, e) in enc.block_spans.items():
        out_files = splice_block(graph, out_files, bid,
                                 decode_canvas(tokenizer, dr.ids[s:e]))
    return enc, out_files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1.yaml")
    ap.add_argument("--out", default="results/exp1.jsonl")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer(cfg.get("tokenizer", "smollm2"))
    scfg = SerializeConfig(**cfg.get("serialize", {}))
    gcfg = GenConfig(**cfg.get("generator", {}))
    steps = cfg.get("decode_steps", 16)
    models = {}
    for fam in ("bsem", "bfix", "bar"):
        if fam in cfg.get("models", {}):
            models[fam] = load_model(cfg["models"][fam],
                                     cfg.get("backbone_kind", "smollm2"),
                                     tokenizer, device)
    rows = []
    seeds = list(range(cfg["seed_lo"], cfg["seed_hi"]))
    for seed in seeds:
        repo = generate_repo(gcfg, seed)
        graph = RepoGraph.from_files(repo.files)
        rng = rng_from("exp1", seed)
        fns = [n.id for n in graph.code_nodes()
               if n.kind in ("function", "method")]
        if not fns:
            continue
        tasks = [("single", [rng.choice(fns)])]
        pairs = [(a, b) for a, b, t in graph.edges if t == "CALLS"
                 and a in fns and b in fns]
        if pairs:
            a, b = rng.choice(pairs)
            tasks.append(("pair", sorted({a, b})))
        for tkind, targets in tasks:
            for fam, model in models.items():
                modes = (["joint", "independent", "sequential"]
                         if fam == "bsem" and tkind == "pair" else ["joint"])
                for mode in modes:
                    enc, out_files = run_task(
                        model, tokenizer, graph, repo.files, targets, mode,
                        "bfix" if fam == "bfix" else "bsem",
                        scfg, steps, device, fam)
                    if out_files is None:
                        continue
                    g2ok = True
                    exact = all(out_files[f] == repo.files[f]
                                for f in repo.files)
                    astm = all(ast_equal(out_files.get(f, ""), repo.files[f])
                               for f in {graph.nodes[t].file for t in targets})
                    res = run_repo(out_files)
                    coad = None
                    if tkind == "pair":
                        caller, callee = (targets[0], targets[1])
                        # orient by CALLS direction
                        for a2, b2, t2 in graph.edges:
                            if t2 == "CALLS" and {a2, b2} == set(targets):
                                caller, callee = a2, b2
                        coad = coadaptation_ok(out_files, caller, callee)
                    rows.append(ReconMetrics(
                        task_id=f"{repo.repo_id}_{tkind}",
                        model=fam, mode=mode, n_blocks=len(targets),
                        exact_match=exact, ast_match=astm,
                        tests_pass=res.ok,
                        consistency_errors=len(check_repo(out_files)),
                        coadapt_ok=coad))
    write_jsonl(args.out, [to_jsonable(r) for r in rows])
    print(f"wrote {len(rows)} rows -> {args.out}")
