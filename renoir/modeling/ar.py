"""AR baseline (B-ar): causal LM on the same serialized tasks.

Training uses the "ar" layout (context with holes, block contents at the
tail in callee-first order); loss covers the tail canvases only, so the AR
model spends its token budget on exactly the same supervision targets as the
diffusion models. Generation is greedy left-to-right per block with the
<|renoirpad|> token as the stop signal — the "prompted rewrite" arm (g).
"""
from __future__ import annotations

from dataclasses import dataclass


def ar_loss(model, batch):
    x = batch["input_ids"]
    y = batch["labels"]
    out = model(input_ids=x, labels=y)   # HF shifts internally
    return out.loss


@dataclass
class ARGenResult:
    block_texts: dict[str, str]
    n_forward: int
    tokens_written: int


def ar_generate_blocks(model, tokenizer, enc, device="cpu",
                       max_extra: int = 0, temperature: float = 0.0
                       ) -> ARGenResult:
    """Regenerate every target block of an 'ar'-layout encoding, in the
    tail order the encoding was built with. Greedy; stops per block at
    <|renoirpad|> or the canvas budget (+max_extra)."""
    import torch
    from ..data.serialize import decode_canvas
    model.eval()
    spans = sorted(enc.block_spans.items(), key=lambda kv: kv[1][0])
    ids = list(enc.input_ids[:spans[0][1][0]])
    prev_end = spans[0][1][0]
    out_texts: dict[str, str] = {}
    n_forward = 0
    written = 0
    with torch.no_grad():
        for k, (bid, (s, e)) in enumerate(spans):
            # header tokens between previous canvas and this one
            if s > prev_end:
                ids.extend(enc.input_ids[prev_end:s])
            budget = (e - s) + max_extra
            gen: list[int] = []
            for _ in range(budget):
                ids_t = torch.tensor([ids], dtype=torch.long, device=device)
                logits = model(input_ids=ids_t).logits[0, -1]
                n_forward += 1
                if temperature > 0:
                    probs = torch.softmax(logits / temperature, dim=-1)
                    nxt = int(torch.multinomial(probs, 1))
                else:
                    nxt = int(logits.argmax())
                if nxt == tokenizer.mask_id:
                    nxt = tokenizer.pad_id
                gen.append(nxt)
                ids.append(nxt)
                written += 1
                if nxt == tokenizer.pad_id:
                    break
            out_texts[bid] = decode_canvas(tokenizer, gen)
            prev_end = e
    return ARGenResult(block_texts=out_texts, n_forward=n_forward,
                       tokens_written=written)
