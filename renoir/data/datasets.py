"""Training task sampling (L1/L2/L3) and batch collation.

L1: one block, interior masked (shell/def line visible).
L2: one block fully masked including the signature (callers + tests visible).
L3: a connected multi-block set (2-3) fully masked, joint denoising.

`p_corrupt_context`: with this probability, 1-2 *non-target* blocks are
replaced by mutated versions (labels unchanged) — robustness to buggy
context, which is the regime the repair loop operates in.

Diffusion examples carry (input_ids, noisy mask over canvases, labels, t);
AR examples carry (input_ids, loss mask over the tail canvases).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..synrepo.generator import GenConfig, generate_repo
from ..synrepo.graph import CONTRACT_EDGES, RepoGraph
from ..synrepo.mutations import inject
from ..utils import rng_from
from .serialize import SerializeConfig, TaskEncoding, serialize_task


@dataclass
class TaskSampleConfig:
    level_weights: dict[str, float] = field(default_factory=lambda: {
        "L1": 0.35, "L2": 0.4, "L3": 0.25})
    p_corrupt_context: float = 0.2
    l3_sizes: tuple[int, ...] = (2, 3)


def sample_task(graph: RepoGraph, files: dict[str, str], rng: random.Random,
                tcfg: TaskSampleConfig, scfg: SerializeConfig, tokenizer,
                layout: str) -> tuple[TaskEncoding, str] | None:
    code = [n for n in graph.code_nodes() if n.kind in ("function", "method")]
    consts = [n for n in graph.code_nodes() if n.kind == "const"]
    if not code:
        return None
    lvl = rng.choices(list(tcfg.level_weights),
                      weights=list(tcfg.level_weights.values()))[0]
    if lvl == "L3":
        sets = graph.connected_block_sets(sizes=tcfg.l3_sizes,
                                          types=CONTRACT_EDGES, rng=rng)
        sets = [s for s in sets
                if all(graph.nodes[i].kind in ("function", "method", "const")
                       for i in s)]
        if not sets:
            lvl = "L2"
        else:
            targets = list(rng.choice(sets))
    if lvl in ("L1", "L2"):
        pool = consts if (lvl == "L2" and consts and rng.random() < 0.15) else code
        targets = [rng.choice(pool).id]

    work_files = files
    if rng.random() < tcfg.p_corrupt_context:
        mut = inject(graph, files, rng)
        if mut is not None and not (set(mut.changed_nodes) & set(targets)):
            work_files = mut.files
            # spans/line-numbers may shift: rebuild graph, keep same targets
            g2 = RepoGraph.from_files(work_files)
            if all(t in g2.nodes for t in targets):
                graph = g2
            else:
                work_files = files
    slack = {t: rng.randint(4, 48) for t in targets}
    enc = serialize_task(graph, work_files, targets, tokenizer, scfg,
                         layout=layout, slack_override=slack)
    if enc is None:
        return None
    enc.meta["level"] = lvl
    return enc, lvl


def iter_training_tasks(gen_cfg: GenConfig, seeds: list[int], tokenizer,
                        scfg: SerializeConfig, tcfg: TaskSampleConfig,
                        layout: str, tasks_per_repo: int = 6,
                        salt: str = "train"):
    for i, seed in enumerate(seeds):
        if i % 250 == 0:
            print(f'[pool] repo {i}/{len(seeds)}', flush=True)
        repo = generate_repo(gen_cfg, seed)
        graph = RepoGraph.from_files(repo.files)
        for k in range(tasks_per_repo):
            rng = rng_from(salt, seed, k)
            out = sample_task(graph, repo.files, rng, tcfg, scfg, tokenizer,
                              layout)
            if out is not None:
                yield out[0]


# ------------------------------------------------------------------ masking

def apply_diffusion_noise(enc: TaskEncoding, tokenizer, rng: random.Random,
                          t: float | None = None,
                          keep_shell_line: bool = False):
    """Mask canvas positions i.i.d. w.p. t. Returns (noisy_ids, labels, t).
    labels[i] = original id at masked positions else -100."""
    if t is None:
        t = min(1.0, max(0.05, rng.random()))
    ids = list(enc.input_ids)
    labels = [-100] * len(ids)
    for bid, (s, e) in enc.block_spans.items():
        start = s
        if keep_shell_line:
            # leave the first source line of the block visible (L1 semantics)
            text_ids = enc.input_ids[s:e]
            nl = tokenizer.encode("\n")
            # find first newline token boundary heuristically via decode
            plain = tokenizer.decode(
                [i for i in text_ids if i != tokenizer.pad_id])
            first = plain.split("\n", 1)[0] + "\n"
            start = s + len(tokenizer.encode(first))
            start = min(start, e)
        for i in range(start, e):
            if rng.random() < t:
                labels[i] = ids[i]
                ids[i] = tokenizer.mask_id
    return ids, labels, t


def ar_labels(enc: TaskEncoding):
    """Loss over the tail canvases only (AR layout)."""
    labels = [-100] * len(enc.input_ids)
    for _, (s, e) in enc.block_spans.items():
        for i in range(s, e):
            labels[i] = enc.input_ids[i]
    return labels


def collate(batch: list[tuple[list[int], list[int], float]], pad_to: int,
            pad_token_id: int):
    import torch
    B = len(batch)
    T = pad_to
    x = torch.full((B, T), pad_token_id, dtype=torch.long)
    y = torch.full((B, T), -100, dtype=torch.long)
    w = torch.ones(B)
    lens = []
    for b, (ids, labels, t) in enumerate(batch):
        L = min(len(ids), T)
        x[b, :L] = torch.tensor(ids[:L])
        y[b, :L] = torch.tensor(labels[:L])
        w[b] = 1.0 / max(t, 0.05)
        lens.append(L)
    return {"input_ids": x, "labels": y, "loss_weight": w,
            "lengths": torch.tensor(lens)}
