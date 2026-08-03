#!/usr/bin/env python3
"""Build the training task pool on CPU and cache it (v2 key)."""
import argparse, hashlib, os, pickle, sys
sys.path.insert(0, ".")
from renoir.modeling.train import TrainConfig, build_task_pool
from renoir.synrepo.generator import GenConfig
from renoir.data.serialize import SerializeConfig, get_tokenizer
from renoir.utils import load_yaml

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    tcfg = TrainConfig(**cfg["train"])
    key = hashlib.md5(str(("v2-slackjitter", tcfg.family == "bar",
                           tuple(tcfg.train_seeds), tcfg.tasks_per_repo,
                           tcfg.tokenizer)).encode()).hexdigest()[:8]
    cache = f"data/pool_{key}.pkl"
    pool = build_task_pool(tcfg, GenConfig(**cfg.get("generator", {})),
                           SerializeConfig(**cfg.get("serialize", {})),
                           get_tokenizer(tcfg.tokenizer))
    os.makedirs("data", exist_ok=True)
    pickle.dump(pool, open(cache, "wb"))
    print(f"cached {len(pool)} tasks -> {cache}")
