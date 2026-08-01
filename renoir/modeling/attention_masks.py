"""Attention-mask construction (the pilot's graph conditioning, §3.3-lite).

B-sem: context tokens are a hub (context <-> everything, context <-> context
dense); canvas tokens attend within their own block and to canvases of
graph-gated neighbor blocks (hop distance <= gate_distance over
CALLS/TESTS/READS/CONSTRUCTS); everything is bidirectional.

B-fix: dense bidirectional (no structural gating) — isolates the value of
program-aligned blocks + gating.

B-ar: standard causal (handled by HF; no custom mask needed).

Masks are additive 4D float tensors (B, 1, T, T): 0 = allowed,
finfo.min = blocked, consumed by eager attention in HF Llama.
"""
from __future__ import annotations

from ..synrepo.graph import CONTRACT_EDGES, RepoGraph
from ..data.serialize import TaskEncoding


def block_neighbor_sets(graph: RepoGraph, block_ids: list[str],
                        gate_distance: int = 1) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for a in block_ids:
        allowed = {a}
        for b in block_ids:
            if b == a:
                continue
            d = graph.distance(a, b, CONTRACT_EDGES, max_d=gate_distance + 1)
            if d <= gate_distance:
                allowed.add(b)
        out[a] = allowed
    return out


def build_attention_mask(enc: TaskEncoding, graph: RepoGraph | None,
                         seq_len: int, mode: str, gate_distance: int = 1,
                         dtype=None, device=None):
    """mode: 'bsem' (graph-gated), 'bfix' (dense bidirectional).
    Returns (1, 1, T, T) additive float mask (broadcastable over batch)."""
    import torch
    dtype = dtype or torch.float32
    T = seq_len
    allow = torch.zeros(T, T, dtype=torch.bool)
    spans = {b: (s, min(e, T)) for b, (s, e) in enc.block_spans.items() if s < T}
    is_canvas = torch.zeros(T, dtype=torch.bool)
    owner = torch.full((T,), -1, dtype=torch.long)
    ids = sorted(spans)
    for k, b in enumerate(ids):
        s, e = spans[b]
        is_canvas[s:e] = True
        owner[s:e] = k

    ctx = ~is_canvas
    # Context is *read-only conditioning*: every token reads context, but
    # context rows read only context. (If context rows could read canvases,
    # two attention layers create a canvas->context->canvas path that leaks
    # information across non-adjacent blocks — caught by the gating unit test.)
    allow[:, ctx] = True

    if mode == "bfix":
        allow[:, :] = True
    else:
        if graph is not None:
            nbrs = block_neighbor_sets(graph, ids, gate_distance)
        elif "nbrs" in enc.meta:
            nbrs = {b: set(v) & set(ids) | {b}
                    for b, v in enc.meta["nbrs"].items() if b in ids}
            for b in ids:
                nbrs.setdefault(b, {b})
        else:
            raise ValueError(
                "bsem attention needs a graph or enc.meta['nbrs'] — refusing "
                "to silently fall back to dense attention")
        idx = {b: k for k, b in enumerate(ids)}
        for a in ids:
            sa, ea = spans[a]
            for b in nbrs[a]:
                sb, eb = spans[b]
                allow[sa:ea, sb:eb] = True

    mask = torch.zeros(T, T, dtype=dtype)
    mask[~allow] = torch.finfo(dtype).min
    if device is not None:
        mask = mask.to(device)
    return mask.unsqueeze(0).unsqueeze(0)
