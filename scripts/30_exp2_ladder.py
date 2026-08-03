#!/usr/bin/env python3
"""Exp2: the seven-arm repair-policy ladder over test episodes.
Trains the arm-(e) scorer on train episodes (train operator classes only)."""
import argparse, sys
sys.path.insert(0, ".")
import torch
from renoir.synrepo.episodes import Episode
from renoir.controller.scorer import LearnedScorer, episodes_to_xy
from renoir.repair.loop import LoopConfig, run_episode
from renoir.repair.policies import ARMS
from renoir.eval.metrics import score_episode
from renoir.data.serialize import get_tokenizer
from renoir.utils import load_yaml, read_jsonl, write_jsonl, write_json, to_jsonable

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp2.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer(cfg.get("tokenizer", "smollm2"))

    test_eps = [Episode(**r) for r in read_jsonl(cfg["episodes_test"])]
    if args.limit:
        test_eps = test_eps[:args.limit]

    scorer = None
    if "episodes_train" in cfg:
        train_eps = [Episode(**r) for r in read_jsonl(cfg["episodes_train"])]
        scorer = LearnedScorer(cfg.get("scorer_kind", "logreg"),
                               seed=args.seed).fit(episodes_to_xy(train_eps))

    from transformers import AutoModelForCausalLM
    def load(p):
        m = AutoModelForCausalLM.from_pretrained(p, attn_implementation="eager")
        m.to(device); m.eval(); return m
    for k in cfg["models"]:
        cfg["models"][k] = cfg["models"][k].format(seed=args.seed)
    m_sem = load(cfg["models"]["bsem"])
    m_ar = load(cfg["models"]["bar"]) if "bar" in cfg["models"] else None

    arms = args.arms or cfg.get("arms", ARMS)
    all_rows = []
    for arm in arms:
        lcfg = LoopConfig(arm=arm, device=device, **cfg.get("loop", {}))
        model = m_ar if arm == "g_ar_heuristic" else m_sem
        if model is None:
            continue
        rows = []
        for ep in test_eps:
            r = run_episode(ep, lcfg, model, tokenizer, scorer=scorer,
                            seed=args.seed)
            m = score_episode(ep, r)
            rows.append(m)
            all_rows.append(m)
        write_jsonl(f"results/exp2_{arm}_s{args.seed}.jsonl",
                    [to_jsonable(r) for r in rows])
        n_ok = sum(r.success for r in rows)
        print(f"[{arm}] pass@budget {n_ok}/{len(rows)}")
    write_jsonl(f"results/exp2_all_s{args.seed}.jsonl",
                [to_jsonable(r) for r in all_rows])
