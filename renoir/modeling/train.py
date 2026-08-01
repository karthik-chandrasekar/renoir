"""Shared training loop for the three matched backbones.

The model family determines layout, objective, and attention:
  bsem: diffusion layout, masked-diffusion loss, graph-gated bidirectional
  bfix: diffusion layout, masked-diffusion loss, dense bidirectional
  bar : ar layout, causal loss on tail canvases, causal attention

Token accounting (for the matched-budget claim) is logged every step:
tokens_seen counts non-pad input tokens consumed.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..data.datasets import (TaskSampleConfig, apply_diffusion_noise, ar_labels,
                             collate, iter_training_tasks)
from ..data.serialize import SerializeConfig, get_tokenizer
from ..synrepo.generator import GenConfig
from ..utils import ensure_dir, rng_from, seed_everything
from .attention_masks import build_attention_mask
from .backbone import BackboneConfig, build_backbone


@dataclass
class TrainConfig:
    family: str = "bsem"                 # bsem | bfix | bar
    seed: int = 0
    steps: int = 3000
    batch_size: int = 8
    lr: float = 3e-4
    warmup_frac: float = 0.03
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    shift: bool = True
    keep_shell_line_for_L1: bool = True
    device: str = "cuda"
    bf16: bool = True
    log_every: int = 25
    save_every: int = 1000
    out_dir: str = "runs/bsem"
    # data
    tokenizer: str = "smollm2"           # smollm2 | byte
    train_seeds: tuple[int, int] = (0, 4000)
    tasks_per_repo: int = 6
    max_pool: int = 40000
    gate_distance: int = 1


def build_task_pool(tcfg: TrainConfig, gen_cfg: GenConfig,
                    scfg: SerializeConfig, tokenizer):
    layout = "ar" if tcfg.family == "bar" else "diffusion"
    pool = []
    seeds = list(range(*tcfg.train_seeds))
    for enc in iter_training_tasks(gen_cfg, seeds, tokenizer, scfg,
                                   TaskSampleConfig(), layout,
                                   tasks_per_repo=tcfg.tasks_per_repo):
        pool.append(enc)
        if len(pool) >= tcfg.max_pool:
            break
    return pool


def train(tcfg: TrainConfig, bcfg: BackboneConfig, gen_cfg: GenConfig,
          scfg: SerializeConfig, pool=None):
    import torch
    seed_everything(tcfg.seed)
    tokenizer = get_tokenizer(tcfg.tokenizer)
    model = build_backbone(bcfg, tokenizer)
    device = tcfg.device if torch.cuda.is_available() or tcfg.device == "cpu" \
        else "cpu"
    model.to(device)
    if pool is None:
        pool = build_task_pool(tcfg, gen_cfg, scfg, tokenizer)
    assert pool, "empty task pool"
    out_dir = ensure_dir(tcfg.out_dir)
    log_f = open(out_dir / "train_log.jsonl", "a")

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr,
                            weight_decay=tcfg.weight_decay, betas=(0.9, 0.95))
    warmup = max(1, int(tcfg.steps * tcfg.warmup_frac))

    def lr_at(step):
        if step < warmup:
            return tcfg.lr * step / warmup
        p = (step - warmup) / max(1, tcfg.steps - warmup)
        return tcfg.lr * 0.5 * (1 + math.cos(math.pi * p))

    rng = rng_from("train", tcfg.family, tcfg.seed)
    tokens_seen, t0 = 0, time.time()
    model.train()
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) \
        if (tcfg.bf16 and device == "cuda") else None

    for step in range(1, tcfg.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        encs = [pool[rng.randrange(len(pool))] for _ in range(tcfg.batch_size)]
        rows, masks = [], []
        T = min(scfg.max_len, max(len(e.input_ids) for e in encs))
        T = ((T + 63) // 64) * 64
        for enc in encs:
            if tcfg.family == "bar":
                rows.append((enc.input_ids, ar_labels(enc), 1.0))
                masks.append(None)
            else:
                keep_shell = tcfg.keep_shell_line_for_L1 and \
                    enc.meta.get("level") == "L1"
                ids, labels, t = apply_diffusion_noise(
                    enc, tokenizer, rng, keep_shell_line=keep_shell)
                rows.append((ids, labels, t))
                masks.append(build_attention_mask(
                    enc, None, T,
                    mode="bsem" if tcfg.family == "bsem" else "bfix"))
        batch = collate(rows, pad_to=T, pad_token_id=tokenizer.pad_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        attn = None
        if tcfg.family != "bar":
            attn = torch.cat(masks, dim=0).to(device)

        def compute():
            if tcfg.family == "bar":
                from .ar import ar_loss
                return ar_loss(model, batch)
            from .diffusion import diffusion_loss
            return diffusion_loss(model, batch, attn_mask=attn,
                                  shift=tcfg.shift)

        if autocast:
            with autocast:
                loss = compute()
        else:
            loss = compute()
        if loss is None:
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()
        tokens_seen += int(batch["lengths"].sum())

        if step % tcfg.log_every == 0 or step == tcfg.steps:
            rec = {"step": step, "loss": float(loss.detach()),
                   "lr": lr_at(step), "tokens_seen": tokens_seen,
                   "sec": round(time.time() - t0, 1)}
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
        if step % tcfg.save_every == 0 or step == tcfg.steps:
            model.save_pretrained(out_dir / f"ckpt_{step}")
    model.save_pretrained(out_dir / "final")
    log_f.close()
    return model, tokenizer
