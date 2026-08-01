#!/bin/sh
# Full pilot on one GPU box (4090/A40). Order matters; gates are checkpoints.
set -e
python3 scripts/00_make_data.py --config configs/synrepo.yaml --out data
python3 scripts/01_gate_g0.py --episodes data/episodes_test.jsonl --out results/gate_g0.json
for seed in 0 1 2; do
  python3 scripts/10_train.py --config configs/train_bsem.yaml --seed $seed
  python3 scripts/10_train.py --config configs/train_bfix.yaml --seed $seed
  python3 scripts/10_train.py --config configs/train_bar.yaml  --seed $seed
done
python3 scripts/20_exp1_generation.py --config configs/exp1.yaml --out results/exp1.jsonl
for seed in 0 1 2; do
  python3 scripts/30_exp2_ladder.py --config configs/exp2.yaml --seed $seed
done
python3 scripts/40_report.py
