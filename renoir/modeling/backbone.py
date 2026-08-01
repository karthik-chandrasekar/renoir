"""Backbone construction.

Two paths:
  * "smollm2": load HuggingFaceTB/SmolLM2-135M (AR init), add <|mask|> and
    <|renoirpad|> to the tokenizer, resize embeddings (new rows = mean init).
    Requires network/HF cache — this is the real-run path.
  * "tiny": random-init LlamaConfig for offline unit tests and machinery
    dry-runs (pairs with the byte tokenizer).

All three backbones (B-sem, B-fix, B-ar) share this constructor; they differ
only in attention masks and objectives (see attention_masks / diffusion / ar).
`attn_implementation="eager"` is forced so custom 4D attention masks are
respected; a unit test asserts non-causal information flow.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BackboneConfig:
    kind: str = "smollm2"            # smollm2 | tiny
    name_or_path: str = "HuggingFaceTB/SmolLM2-135M"
    tiny_hidden: int = 64
    tiny_layers: int = 2
    tiny_heads: int = 4
    max_len: int = 1536
    gradient_checkpointing: bool = False


def build_backbone(cfg: BackboneConfig, tokenizer):
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    if cfg.kind == "tiny":
        conf = LlamaConfig(
            vocab_size=tokenizer.vocab_size,
            hidden_size=cfg.tiny_hidden,
            intermediate_size=cfg.tiny_hidden * 4,
            num_hidden_layers=cfg.tiny_layers,
            num_attention_heads=cfg.tiny_heads,
            num_key_value_heads=cfg.tiny_heads,
            max_position_embeddings=cfg.max_len,
            attn_implementation="eager",
        )
        model = LlamaForCausalLM(conf)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.name_or_path, attn_implementation="eager",
            torch_dtype=torch.float32)
        # tokenizer gained <|mask|> / <|renoirpad|>
        if model.get_input_embeddings().weight.shape[0] < tokenizer.vocab_size:
            old = model.get_input_embeddings().weight.data
            mean = old.mean(dim=0, keepdim=True)
            model.resize_token_embeddings(tokenizer.vocab_size)
            new = model.get_input_embeddings().weight.data
            new[old.shape[0]:] = mean
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    return model
