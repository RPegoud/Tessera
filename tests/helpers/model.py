"""Factories for small model instances and batches, for fast CPU tests.

Full-size configs are for the slow parity tests; everything else should use
`tiny_config` so the suite stays fast and fits in memory.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from tessera.model.model import Qwen3Config, Qwen3Model
from tessera.utils.seed import make_generator, seed_everything


def tiny_config(**overrides) -> Qwen3Config:
    """A tiny Qwen3 config: 2 layers, hidden 64, 4 Q heads / 2 KV heads, vocab 1000.

    Overrides use dataclass field names, e.g. tiny_config(num_hidden_layers=4).
    """
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
        vocab_size=1000,
        max_position_embeddings=64,
        torch_dtype="float32",  # CPU tests: avoid bf16 kernel-support issues
    )
    return replace(cfg, **overrides)


def make_tiny_model(seed: int = 0, **cfg_overrides) -> Qwen3Model:
    """A tiny model in eval mode, with reproducible init."""
    seed_everything(seed)
    cfg = tiny_config(**cfg_overrides)
    return Qwen3Model(cfg, pad_token_id=0).eval()


def make_batch(vocab_size: int, batch_size: int = 2, seq_len: int = 8, seed: int = 0) -> torch.Tensor:
    """Random token ids from a private RNG stream, so tests don't shift each other's randomness."""
    g = make_generator(seed)
    return torch.randint(0, vocab_size, (batch_size, seq_len), generator=g)
