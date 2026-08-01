"""Attention-mask semantics: bidirectional flow, exact gating, decode modes."""
import random
import torch
from renoir.synrepo.generator import GenConfig, generate_repo
from renoir.synrepo.graph import RepoGraph
from renoir.data.serialize import SerializeConfig, get_tokenizer, serialize_task
from renoir.data.datasets import apply_diffusion_noise, collate
from renoir.modeling.backbone import BackboneConfig, build_backbone
from renoir.modeling.attention_masks import build_attention_mask
from renoir.modeling.diffusion import diffusion_loss, diffusion_decode


def _setup():
    tok = get_tokenizer("byte")
    repo = generate_repo(GenConfig(), 7)
    g = RepoGraph.from_files(repo.files)
    fns = [n.id for n in g.code_nodes() if n.kind == "function"][:2]
    enc = serialize_task(g, repo.files, fns, tok,
                         SerializeConfig(max_len=4096), layout="diffusion")
    model = build_backbone(BackboneConfig(kind="tiny", max_len=4096), tok)
    return tok, g, fns, enc, model


def test_noncausal_and_gating():
    tok, g, fns, enc, model = _setup()
    ids, labels, t = apply_diffusion_noise(enc, tok, random.Random(0))
    T = ((len(ids) + 63) // 64) * 64
    batch = collate([(ids, labels, t)], pad_to=T, pad_token_id=tok.pad_id)
    x = batch["input_ids"]
    attn = build_attention_mask(enc, None, T, mode="bsem")
    pos = [p for p, l in enumerate(labels) if l != -100][0]
    with torch.no_grad():
        l1 = model(input_ids=x, attention_mask=attn).logits[0, pos - 1].clone()
        x2 = x.clone(); j = len(ids) - 5
        x2[0, j] = (x2[0, j] + 1) % 256
        l2 = model(input_ids=x2, attention_mask=attn).logits[0, pos - 1]
    assert float((l1 - l2).abs().max()) > 0          # future info flows

    enc.meta["nbrs"] = {fns[0]: [fns[0]], fns[1]: [fns[1]]}
    attn_g = build_attention_mask(enc, None, T, mode="bsem")
    s0, _ = enc.block_spans[fns[0]]; s1, _ = enc.block_spans[fns[1]]
    with torch.no_grad():
        la = model(input_ids=x, attention_mask=attn_g).logits[0, s0 + 2].clone()
        x3 = x.clone(); x3[0, s1 + 1] = (x3[0, s1 + 1] + 1) % 256
        lb = model(input_ids=x3, attention_mask=attn_g).logits[0, s0 + 2]
    assert float((la - lb).abs().max()) == 0.0       # gated: zero leakage


def test_loss_and_decode_modes():
    tok, g, fns, enc, model = _setup()
    ids, labels, t = apply_diffusion_noise(enc, tok, random.Random(1))
    T = ((len(ids) + 63) // 64) * 64
    batch = collate([(ids, labels, t)], pad_to=T, pad_token_id=tok.pad_id)
    attn = build_attention_mask(enc, None, T, mode="bsem")
    loss = diffusion_loss(model, batch, attn_mask=attn, shift=True)
    assert loss is not None and torch.isfinite(loss)
    mask_pos = {b: list(range(*enc.block_spans[b])) for b in fns}
    for mode in ("joint", "independent", "sequential"):
        dr = diffusion_decode(model, tok, enc, mask_pos, steps=3, mode=mode,
                              attn_mask=attn, graph=g, device="cpu")
        assert dr.tokens_written == sum(len(v) for v in mask_pos.values())
