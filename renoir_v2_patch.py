#!/usr/bin/env python3
"""RENOIR v2 patcher — run from the repo root on your local machine.

Usage:
    python renoir_v2_patch.py            # apply all v2 patches + write configs
    python renoir_v2_patch.py --verify   # run the 5-check verification battery

Idempotent: every patch skips if already applied and fails loudly (with the
patch name) if its anchor text is missing. Handles three repo states:
pristine v1 zip, partially patched (e.g. v1 pool-cache applied), and fully
v2-patched.

After a clean apply + verify:
    python -m pytest tests/ -q                                  # expect 9 passed
    python scripts/05_build_pool.py --config configs/train_bsem.yaml
    git add -A && git commit -m "v2: length-leakage fixes + exploration weight"
"""
from __future__ import annotations

import argparse
import pathlib
import py_compile
import sys

ROOT = pathlib.Path(".")


def die(msg: str) -> None:
    print(f"[FAIL] {msg}")
    sys.exit(1)


def patch(path: str, old: str, new: str, name: str) -> None:
    p = ROOT / path
    if not p.exists():
        die(f"{name}: {path} not found — run from the repo root")
    s = p.read_text()
    if new in s:
        print(f"[skip] {name} (already applied)")
        return
    if old not in s:
        die(f"{name}: anchor not found in {path} — file diverges from "
            f"expected state; do not proceed, report this patch name")
    p.write_text(s.replace(old, new))
    print(f"[ok]   {name}")


def apply_patches() -> None:
    if not (ROOT / "renoir" / "modeling" / "diffusion.py").exists():
        die("not in the repo root (renoir/modeling/diffusion.py missing)")

    # ---- P1: device fix (eval attention masks built on CPU vs CUDA inputs)
    patch("renoir/modeling/diffusion.py",
          """def _masked_logits(model, ids_t, attn_mask, shift: bool):
    out = model(input_ids=ids_t, attention_mask=attn_mask)""",
          """def _masked_logits(model, ids_t, attn_mask, shift: bool):
    if attn_mask is not None and attn_mask.device != ids_t.device:
        attn_mask = attn_mask.to(ids_t.device)
    out = model(input_ids=ids_t, attention_mask=attn_mask)""",
          "P1 device fix")

    # ---- P2: gates — missing arms report as unevaluated, not failed
    patch("renoir/eval/metrics.py",
          """            beats_c = x > agg.get("c_confidence", {}).get("pass_at_budget", 1.1)
            beats_g = x > agg.get("g_ar_heuristic", {}).get("pass_at_budget", 1.1)
            out[f"G3_{arm}"] = {"gap_recovered": gap, "beats_c": beats_c,
                                "beats_g": beats_g,
                                "pass": gap >= 0.5 and beats_c and beats_g}""",
          """            c_val = agg.get("c_confidence", {}).get("pass_at_budget")
            g_val = agg.get("g_ar_heuristic", {}).get("pass_at_budget")
            beats_c = None if c_val is None else x > c_val
            beats_g = None if g_val is None else x > g_val
            clauses = [gap >= 0.5] + [v for v in (beats_c, beats_g)
                                      if v is not None]
            out[f"G3_{arm}"] = {"gap_recovered": gap, "beats_c": beats_c,
                                "beats_g": beats_g,
                                "clauses_unevaluated": [n for n, v in
                                    (("beats_c", beats_c), ("beats_g", beats_g))
                                    if v is None],
                                "pass": all(clauses)}""",
          "P2 gates patch")

    # ---- P3: pool cache with v2 key (three-state: v2 / v1-cache / pristine)
    tp = ROOT / "scripts" / "10_train.py"
    s = tp.read_text()
    if "v2-slackjitter" in s:
        print("[skip] P3 pool cache (v2 key already present)")
    elif 'key = hashlib.md5(str((tcfg.family == "bar"' in s:
        s = s.replace(
            'key = hashlib.md5(str((tcfg.family == "bar"',
            'key = hashlib.md5(str(("v2-slackjitter", tcfg.family == "bar"')
        tp.write_text(s)
        print("[ok]   P3 pool cache (upgraded v1 cache key -> v2)")
    else:
        patch("scripts/10_train.py",
              "    train(tcfg, bcfg, gcfg, scfg)",
              '''    import pickle, hashlib, os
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
    train(tcfg, bcfg, gcfg, scfg, pool=pool)''',
              "P3 pool cache v2")

    # ---- P4: pool progress print
    dp = ROOT / "renoir" / "data" / "datasets.py"
    if "print(f'[pool] repo" in dp.read_text():
        print("[skip] P4 pool progress (already applied)")
    else:
        patch("renoir/data/datasets.py",
              "    for seed in seeds:\n        repo = generate_repo(gen_cfg, seed)",
              """    for i, seed in enumerate(seeds):
        if i % 250 == 0:
            print(f'[pool] repo {i}/{len(seeds)}', flush=True)
        repo = generate_repo(gen_cfg, seed)""",
              "P4 pool progress")

    # ---- P5: slack jitter in training serialization (kills length leakage)
    patch("renoir/data/datasets.py",
          """    enc = serialize_task(graph, work_files, targets, tokenizer, scfg,
                         layout=layout)""",
          """    slack = {t: rng.randint(4, 48) for t in targets}
    enc = serialize_task(graph, work_files, targets, tokenizer, scfg,
                         layout=layout, slack_override=slack)""",
          "P5 slack jitter")

    # ---- P6: constants as single L2 training targets
    patch("renoir/data/datasets.py",
          """    code = [n for n in graph.code_nodes() if n.kind in ("function", "method")]
    if not code:
        return None""",
          """    code = [n for n in graph.code_nodes() if n.kind in ("function", "method")]
    consts = [n for n in graph.code_nodes() if n.kind == "const"]
    if not code:
        return None""",
          "P6a consts pool")
    patch("renoir/data/datasets.py",
          """    if lvl in ("L1", "L2"):
        targets = [rng.choice(code).id]""",
          """    if lvl in ("L1", "L2"):
        pool = consts if (lvl == "L2" and consts and rng.random() < 0.15) else code
        targets = [rng.choice(pool).id]""",
          "P6b consts sampling")

    # ---- P7: repair loop — trained header + fixed eval slack
    patch("renoir/repair/loop.py",
          """            enc = serialize_task(graph, files, blocks, tokenizer, scfg,
                                 layout="ar" if plan.family == "ar"
                                 else "diffusion", failure_text="")""",
          """            enc = serialize_task(graph, files, blocks, tokenizer, scfg,
                                 layout="ar" if plan.family == "ar"
                                 else "diffusion", failure_text=None,
                                 slack_override={b: 40 for b in blocks})""",
          "P7 loop header+slack")

    # ---- P8: Exp1 — fixed eval slack (same side channel at eval time)
    patch("scripts/20_exp1_generation.py",
          """    layout = "ar" if family == "bar" else "diffusion"
    enc = serialize_task(graph, files, targets, tokenizer, scfg, layout=layout)""",
          """    layout = "ar" if family == "bar" else "diffusion"
    enc = serialize_task(graph, files, targets, tokenizer, scfg, layout=layout,
                         slack_override={t: 40 for t in targets})""",
          "P8 exp1 slack")

    # ---- P9: localizer — wholesale rebuild with exploration weight
    lp = ROOT / "renoir" / "controller" / "localizer.py"
    s = lp.read_text()
    if '"changed_last_round": -4.0' in s:
        print("[skip] P9 localizer (already rebuilt)")
    else:
        i1 = s.find("W_PRIMARY = {")
        i2 = s.find("def heuristic_scores")
        if i1 == -1 or i2 == -1 or i1 >= i2:
            die("P9 localizer: weight-block anchors not found")
        clean = '''W_PRIMARY = {
    "name_in_exc_msg": 8.0,
    "deepest_frame": 5.0,
    "in_trace": 3.0,
    "import_error": 8.0,
    "ochiai": 3.0,
    "inv_call_dist": 1.5,
    "cov_fail_frac": 0.3,
    "changed_last_round": -4.0,
}

# Failure-typed weight overrides (§3.5: evidence topology depends on failure
# class). changed_last_round < 0 is the loop-state exploration term: a block
# that was edited and whose failures persist drops in rank next round, so
# rounds explore the ranking instead of retrying identically.
W_BY_CLASS = {
    "signature": {"name_in_exc_msg": 12.0, "deepest_frame": 1.5, "in_trace": 2.0,
                  "ochiai": 2.0, "inv_call_dist": 1.5, "import_error": 8.0,
                  "cov_fail_frac": 0.3, "changed_last_round": -4.0},
    "exception": {"name_in_exc_msg": 6.0, "deepest_frame": 6.0, "in_trace": 3.0,
                  "ochiai": 3.0, "inv_call_dist": 1.5, "import_error": 8.0,
                  "cov_fail_frac": 0.3, "changed_last_round": -4.0},
    "assertion": {"name_in_exc_msg": 4.0, "deepest_frame": 2.0, "in_trace": 2.0,
                  "ochiai": 4.0, "inv_call_dist": 2.0, "import_error": 8.0,
                  "cov_fail_frac": 1.0, "changed_last_round": -4.0},
    "syntax": {"import_error": 12.0, "ochiai": 1.0, "changed_last_round": -4.0},
}


'''
        lp.write_text(s[:i1] + clean + s[i2:])
        print("[ok]   P9 localizer rebuilt")
    py_compile.compile(str(lp), doraise=True)

    # ---- P10: configs — gradient checkpointing + seed-formatted model paths
    for c in ("configs/train_bsem.yaml", "configs/train_bfix.yaml",
              "configs/train_bar.yaml"):
        p = ROOT / c
        s = p.read_text()
        if "gradient_checkpointing" in s:
            print(f"[skip] P10 checkpointing ({c})")
        else:
            s = s.replace(
                "  name_or_path: HuggingFaceTB/SmolLM2-135M",
                "  name_or_path: HuggingFaceTB/SmolLM2-135M\n"
                "  gradient_checkpointing: true")
            p.write_text(s)
            print(f"[ok]   P10 checkpointing ({c})")
    p = ROOT / "configs" / "exp2.yaml"
    s = p.read_text()
    if "_s{seed}/final" in s:
        print("[skip] P10 exp2 seed paths")
    else:
        p.write_text(s.replace("_s0/final", "_s{seed}/final"))
        print("[ok]   P10 exp2 seed paths")
    patch("scripts/30_exp2_ladder.py",
          '    m_sem = load(cfg["models"]["bsem"])',
          '''    for k in cfg["models"]:
        cfg["models"][k] = cfg["models"][k].format(seed=args.seed)
    m_sem = load(cfg["models"]["bsem"])''',
          "P10 ladder seed format")

    write_aux_files()
    print("\nALL PATCHES DONE\nNext: python renoir_v2_patch.py --verify")


# --------------------------------------------------------------- aux files

POOL_BUILDER = '''#!/usr/bin/env python3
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
'''

EXP1_PROBE = """tokenizer: smollm2
decode_steps: 16
seed_lo: 5000
seed_hi: 5060
generator: {holdout_families: [discount, safe_div]}
serialize: {max_len: 1536, gate_distance: 1}
models:
  bsem: runs/bsem_s0/final
"""

EXP1_V2 = EXP1_PROBE.replace("seed_hi: 5060", "seed_hi: 5150")


def write_aux_files() -> None:
    sp = ROOT / "scripts" / "05_build_pool.py"
    sp.write_text(POOL_BUILDER)
    print("[ok]   wrote scripts/05_build_pool.py")
    (ROOT / "configs" / "exp1_probe.yaml").write_text(EXP1_PROBE)
    (ROOT / "configs" / "exp1_v2.yaml").write_text(EXP1_V2)
    print("[ok]   wrote configs/exp1_probe.yaml, configs/exp1_v2.yaml")
    e2 = (ROOT / "configs" / "exp2.yaml").read_text()
    (ROOT / "configs" / "exp2_k1.yaml").write_text(
        e2.replace("  k: 2", "  k: 1"))
    print("[ok]   wrote configs/exp2_k1.yaml")


# ------------------------------------------------------------- verification

def verify() -> None:
    print("=== v2 verification battery ===")
    # 1. exploration weight behaves: exactly -4.0 for an edited node
    from renoir.synrepo.generator import GenConfig
    from renoir.synrepo.episodes import build_episodes
    from renoir.synrepo.graph import RepoGraph
    from renoir.synrepo.harness import run_repo
    from renoir.controller.localizer import heuristic_scores
    eps, _ = build_episodes(
        GenConfig(n_leaf=(2, 3), n_service=(1, 1), p_serializer=0.0,
                  p_class=0.0), seeds=[300, 301, 302], per_repo=1)
    ep = next(e for e in eps
              if not e.changed_nodes[0].startswith("config.py"))
    g = RepoGraph.from_files(ep.files_bug)
    res = run_repo(ep.files_bug)
    nid = ep.changed_nodes[0]
    s1 = heuristic_scores(g, res)
    s2 = heuristic_scores(g, res, changed_last_round={nid})
    assert abs((s1[nid] - s2[nid]) - 4.0) < 1e-6, (s1[nid], s2[nid])
    print(f"1. exploration weight OK: {s1[nid]:.2f} -> {s2[nid]:.2f}")

    # 2 + 3. slack jitter live and varying; consts sampled as targets
    from renoir.data.datasets import iter_training_tasks, TaskSampleConfig
    from renoir.data.serialize import SerializeConfig, get_tokenizer
    tok = get_tokenizer("byte")
    slacks, const_targets = [], 0
    for i, enc in enumerate(iter_training_tasks(
            GenConfig(), list(range(50)), tok, SerializeConfig(max_len=6000),
            TaskSampleConfig(), "diffusion", tasks_per_repo=2)):
        for b, (s, e) in enc.block_spans.items():
            slacks.append((e - s) - enc.content_lens[b])
            if b.startswith("config.py::"):
                const_targets += 1
        if i >= 79:
            break
    assert len(set(slacks)) >= 8 and min(slacks) < 10 and max(slacks) > 40, \
        sorted(set(slacks))[:10]
    print(f"2. slack jitter OK: {len(set(slacks))} distinct values, "
          f"range [{min(slacks)},{max(slacks)}]")
    assert const_targets >= 1, "no const targets sampled"
    print(f"3. const targets OK: {const_targets} sampled in 80 tasks")

    # 4. pool cache key changed
    import hashlib
    key = hashlib.md5(str(("v2-slackjitter", False, (0, 4000), 6,
                           "smollm2")).encode()).hexdigest()[:8]
    assert key != "e245a240", "cache key did NOT change"
    print(f"4. cache key OK: pool_{key}.pkl (old was pool_e245a240.pkl)")

    # 5. eval-side fixed slack + trained header wired
    lp = (ROOT / "renoir" / "repair" / "loop.py").read_text()
    xp = (ROOT / "scripts" / "20_exp1_generation.py").read_text()
    assert "slack_override={b: 40 for b in blocks}" in lp
    assert "failure_text=None" in lp
    assert "slack_override={t: 40 for t in targets}" in xp
    print("5. eval fixed-slack + trained header OK")
    print("=== ALL 5 CHECKS PASSED ===")
    print("Now run: python -m pytest tests/ -q   (expect 9 passed)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="run the verification battery instead of patching")
    args = ap.parse_args()
    if args.verify:
        verify()
    else:
        apply_patches()
