#!/usr/bin/env python3
"""Gate G0: trace-heuristic localization on the exp2-test episodes.
PASS requires top-1 >= 0.60 and top-3 >= 0.85 (preregistered)."""
import argparse, sys
sys.path.insert(0, ".")
from renoir.synrepo.episodes import Episode
from renoir.synrepo.graph import RepoGraph
from renoir.synrepo.harness import run_repo
from renoir.controller.localizer import heuristic_scores, rank_nodes, topk_hit
from renoir.utils import read_jsonl, write_json, bootstrap_ci
from collections import defaultdict

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="data/episodes_test.jsonl")
    ap.add_argument("--out", default="results/gate_g0.json")
    args = ap.parse_args()
    rows = [Episode(**r) for r in read_jsonl(args.episodes)]
    h1, h3 = [], []
    by = defaultdict(lambda: [0, 0, 0])
    for ep in rows:
        g = RepoGraph.from_files(ep.files_bug)
        res = run_repo(ep.files_bug)
        r = rank_nodes(heuristic_scores(g, res))
        a, b = topk_hit(r, ep.changed_nodes, 1), topk_hit(r, ep.changed_nodes, 3)
        h1.append(float(a)); h3.append(float(b))
        by[ep.op][0] += 1; by[ep.op][1] += a; by[ep.op][2] += b
    m1, lo1, hi1 = bootstrap_ci(h1); m3, lo3, hi3 = bootstrap_ci(h3)
    rep = {"n": len(rows), "top1": m1, "top1_ci": [lo1, hi1],
           "top3": m3, "top3_ci": [lo3, hi3],
           "G0_pass": bool(m1 >= 0.60 and m3 >= 0.85),
           "by_op": {k: {"n": v[0], "top1": v[1] / v[0], "top3": v[2] / v[0]}
                     for k, v in sorted(by.items())}}
    write_json(args.out, rep)
    print(f"G0: top-1 {m1:.3f} [{lo1:.3f},{hi1:.3f}]  "
          f"top-3 {m3:.3f} [{lo3:.3f},{hi3:.3f}]  PASS={rep['G0_pass']}")
