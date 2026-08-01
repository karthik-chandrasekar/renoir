#!/usr/bin/env python3
"""Phase 0 data: build episode manifests (scorer-train + exp2-test) and report
clean-pass / kill statistics. CPU-only, ~$0."""
import argparse, sys
sys.path.insert(0, ".")
from renoir.synrepo.generator import GenConfig
from renoir.synrepo.episodes import build_episodes
from renoir.utils import load_yaml, write_jsonl, write_json, to_jsonable

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synrepo.yaml")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    g = GenConfig(**cfg.get("generator", {}))
    for split, sc in cfg["splits"].items():
        gsplit = GenConfig(**{**cfg.get("generator", {}),
                              **sc.get("generator_overrides", {})})
        eps, stats = build_episodes(
            gsplit, seeds=list(range(sc["seed_lo"], sc["seed_hi"])),
            allowed_ops=sc.get("ops"), per_repo=sc.get("per_repo", 2))
        write_jsonl(f"{args.out}/episodes_{split}.jsonl",
                    [to_jsonable(e) for e in eps])
        write_json(f"{args.out}/stats_{split}.json", stats)
        print(f"[{split}] kept={stats['kept']} repos={stats['repos']} "
              f"clean_fail={stats['clean_fail']} not_killed={stats['not_killed']}")
