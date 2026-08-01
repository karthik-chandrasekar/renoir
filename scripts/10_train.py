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
    train(tcfg, bcfg, gcfg, scfg)
