#!/usr/bin/env python3
"""Train one backbone family (bsem | bfix | bar) from a YAML config."""
import argparse, sys
sys.path.insert(0, ".")
from renoir.modeling.train import TrainConfig, train
from renoir.modeling.backbone import BackboneConfig
from renoir.synrepo.generator import GenConfig
from renoir.data.serialize import SerializeConfig
from renoir.utils import load_yaml

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    tcfg = TrainConfig(**cfg["train"])
    if args.seed is not None:
        tcfg.seed = args.seed
        tcfg.out_dir = f"{tcfg.out_dir}_s{args.seed}"
    bcfg = BackboneConfig(**cfg.get("backbone", {}))
    gcfg = GenConfig(**cfg.get("generator", {}))
    scfg = SerializeConfig(**cfg.get("serialize", {}))
    import pickle, hashlib, os
    from renoir.modeling.train import build_task_pool
    from renoir.data.serialize import get_tokenizer
    key = hashlib.md5(str(("v2-slackjitter", tcfg.family == "bar",
                           tuple(tcfg.train_seeds), tcfg.tasks_per_repo,
                           tcfg.tokenizer)).encode()).hexdigest()[:8]
    cache = f"data/pool_{key}.pkl"
    if os.path.exists(cache):
        print(f"[pool] loading cache {cache}", flush=True)
        pool = pickle.load(open(cache, "rb"))
    else:
        pool = build_task_pool(tcfg, gcfg, scfg, get_tokenizer(tcfg.tokenizer))
        os.makedirs("data", exist_ok=True)
        pickle.dump(pool, open(cache, "wb"))
        print(f"[pool] cached {len(pool)} tasks -> {cache}", flush=True)
    train(tcfg, bcfg, gcfg, scfg, pool=pool)
