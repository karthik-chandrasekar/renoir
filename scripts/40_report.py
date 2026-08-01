#!/usr/bin/env python3
"""Aggregate Exp1/Exp2 results, evaluate gates G2/G3, emit report.json."""
import argparse, sys, glob
sys.path.insert(0, ".")
from collections import defaultdict
from renoir.eval.metrics import EpisodeMetrics, aggregate_arm, evaluate_gates
from renoir.utils import read_jsonl, write_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp2-glob", default="results/exp2_all_s*.jsonl")
    ap.add_argument("--exp1", default="results/exp1.jsonl")
    ap.add_argument("--out", default="results/report.json")
    args = ap.parse_args()
    by_arm = defaultdict(list)
    for path in sorted(glob.glob(args.exp2_glob)):
        for r in read_jsonl(path):
            by_arm[r["arm"]].append(EpisodeMetrics(**r))
    agg = {arm: aggregate_arm(rows) for arm, rows in sorted(by_arm.items())}
    gates = evaluate_gates(agg)
    exp1 = defaultdict(lambda: defaultdict(list))
    try:
        for r in read_jsonl(args.exp1):
            key = f"{r['model']}/{r['mode']}/{'multi' if r['n_blocks'] > 1 else 'single'}"
            exp1[key]["tests_pass"].append(1.0 if r["tests_pass"] else 0.0)
            exp1[key]["ast_match"].append(1.0 if r["ast_match"] else 0.0)
            if r.get("coadapt_ok") is not None:
                exp1[key]["coadapt"].append(1.0 if r["coadapt_ok"] else 0.0)
    except FileNotFoundError:
        pass
    exp1_agg = {k: {m: sum(v) / len(v) for m, v in d.items() if v}
                for k, d in sorted(exp1.items())}
    rep = {"exp2": agg, "gates": gates, "exp1": exp1_agg}
    write_json(args.out, rep)
    print("gates:", gates)
    for arm, a in agg.items():
        if a:
            print(f"{arm:16s} pass {a['pass_at_budget']:.3f} "
                  f"[{a['pass_ci'][0]:.3f},{a['pass_ci'][1]:.3f}] "
                  f"unsup {a['unsupported_edit_rate']:.3f} "
                  f"tok {a['mean_tokens_remasked']:.0f}")
