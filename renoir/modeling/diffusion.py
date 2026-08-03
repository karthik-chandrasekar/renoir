"""Masked-diffusion training objective and iterative decode.

Objective: LLaDA/MDLM-style masked cross-entropy with 1/t weighting; the
prediction head is *shifted* by default (logits at i-1 supervise token i) to
stay close to the AR init, following the DiffuGPT/DiffuLLaMA and Dream
adaptation recipes. `shift=False` gives the unshifted LLaDA-style head.

Decode: confidence-ordered iterative unmasking with a linear unmask budget.
Modes: joint (one confidence pool across all blocks), independent (each
block decoded in its own pass, other target blocks stay masked), sequential
(callee-first topological order, previously decoded blocks become visible).
Returns NFE counts for the budget ledger.
"""
from __future__ import annotations

from dataclasses import dataclass


def diffusion_loss(model, batch, attn_mask=None, shift: bool = True):
    import torch
    import torch.nn.functional as F
    x = batch["input_ids"]
    y = batch["labels"]
    w = batch["loss_weight"]
    out = model(input_ids=x, attention_mask=attn_mask)
    logits = out.logits
    if shift:
        logits = logits[:, :-1]
        y = y[:, 1:]
    B = x.shape[0]
    losses = []
    for b in range(B):
        m = y[b] != -100
        if m.sum() == 0:
            continue
        ce = F.cross_entropy(logits[b][m], y[b][m], reduction="mean")
        losses.append(w[b] * ce)
    if not losses:
        return None
    return torch.stack(losses).mean()


@dataclass
class DecodeResult:
    ids: list[int]
    n_forward: int
    tokens_written: int
    conf_trace: dict[int, float]     # position -> confidence when committed


def _masked_logits(model, ids_t, attn_mask, shift: bool):
    if attn_mask is not None and attn_mask.device != ids_t.device:
        attn_mask = attn_mask.to(ids_t.device)
    out = model(input_ids=ids_t, attention_mask=attn_mask)
    logits = out.logits[0]
    if shift:
        # distribution for position i lives at logits[i-1]
        import torch
        logits = torch.cat([logits[:1] * 0 - 1e9, logits[:-1]], dim=0)
    return logits


def _iterative_fill(model, tokenizer, ids: list[int], positions: list[int],
                    steps: int, attn_mask, shift: bool, device,
                    temperature: float = 0.0,
                    ban_ids: tuple = ()) -> DecodeResult:
    import torch
    ids = list(ids)
    if attn_mask is not None and attn_mask.shape[-1] > len(ids):
        ids = ids + [tokenizer.pad_id] * (attn_mask.shape[-1] - len(ids))
    remaining = [p for p in positions]
    for p in remaining:
        ids[p] = tokenizer.mask_id
    n_forward = 0
    conf_trace: dict[int, float] = {}
    steps = max(1, min(steps, len(remaining) or 1))
    for s in range(steps):
        if not remaining:
            break
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        logits = _masked_logits(model, ids_t, attn_mask, shift)
        n_forward += 1
        probs = torch.softmax(logits.float(), dim=-1)
        for bid in ban_ids:
            probs[:, bid] = 0.0
        conf, pred = probs.max(dim=-1)
        k = -(-len(remaining) // (steps - s))          # ceil split of budget
        order = sorted(remaining, key=lambda p: -float(conf[p]))
        commit = order[:k]
        for p in commit:
            ids[p] = int(pred[p])
            conf_trace[p] = float(conf[p])
            remaining.remove(p)
    return DecodeResult(ids=ids, n_forward=n_forward,
                        tokens_written=len(conf_trace), conf_trace=conf_trace)


def diffusion_decode(model, tokenizer, enc, mask_positions: dict[str, list[int]],
                     steps: int, mode: str, attn_mask, graph=None,
                     shift: bool = True, device="cpu",
                     temperature: float = 0.0) -> DecodeResult:
    """mask_positions: block_id -> absolute positions to (re)generate."""
    import torch
    from ..data.serialize import topo_order
    model.eval()
    all_pos = sorted(p for ps in mask_positions.values() for p in ps)
    with torch.no_grad():
        if mode == "joint":
            return _iterative_fill(model, tokenizer, enc.input_ids, all_pos,
                                   steps, attn_mask, shift, device,
                                   temperature)
        if mode == "independent":
            base = list(enc.input_ids)
            for p in all_pos:
                base[p] = tokenizer.mask_id
            merged = list(enc.input_ids)
            nf, tw, trace = 0, 0, {}
            for bid, ps in sorted(mask_positions.items()):
                r = _iterative_fill(model, tokenizer, base, ps, steps,
                                    attn_mask, shift, device, temperature)
                nf += r.n_forward
                tw += r.tokens_written
                trace.update(r.conf_trace)
                for p in ps:
                    merged[p] = r.ids[p]
            return DecodeResult(ids=merged, n_forward=nf, tokens_written=tw,
                                conf_trace=trace)
        if mode == "sequential":
            order = topo_order(graph, list(mask_positions)) if graph else \
                sorted(mask_positions)
            cur = list(enc.input_ids)
            for p in all_pos:
                cur[p] = tokenizer.mask_id
            nf, tw, trace = 0, 0, {}
            for bid in order:
                ps = mask_positions[bid]
                r = _iterative_fill(model, tokenizer, cur, ps, steps,
                                    attn_mask, shift, device, temperature)
                nf += r.n_forward
                tw += r.tokens_written
                trace.update(r.conf_trace)
                cur = r.ids
            return DecodeResult(ids=cur, n_forward=nf, tokens_written=tw,
                                conf_trace=trace)
    raise ValueError(mode)


def score_token_confidence(model, tokenizer, ids: list[int], attn_mask,
                           positions: list[int], shift: bool = True,
                           device="cpu") -> dict[int, float]:
    """P(current token | rest) at each position — the *intrinsic* signal the
    confidence-remask arm (c) uses. One NFE."""
    import torch
    model.eval()
    ids = list(ids)
    if attn_mask is not None and attn_mask.shape[-1] > len(ids):
        ids = ids + [tokenizer.pad_id] * (attn_mask.shape[-1] - len(ids))
    with torch.no_grad():
        ids_t = torch.tensor([ids], dtype=torch.long, device=device)
        logits = _masked_logits(model, ids_t, attn_mask, shift)
        probs = torch.softmax(logits.float(), dim=-1)
        return {p: float(probs[p, ids[p]]) for p in positions}
