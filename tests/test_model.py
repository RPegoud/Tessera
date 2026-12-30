"""Single-device smoke tests for the plain model.

These only check structure (shapes, finiteness) — they are examples you can
adapt. Correctness against HF lives in test_hf_parity.py, with tolerances
stated and justified there.
"""

from __future__ import annotations

import torch

from tests.helpers.model import make_batch, make_tiny_model


def test_forward_output_shape() -> None:
    model = make_tiny_model()
    x = make_batch(vocab_size=model.vocab_size)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (x.shape[0], x.shape[1], model.vocab_size)


def test_causal_loss_is_finite_scalar() -> None:
    model = make_tiny_model()
    batch = make_batch(vocab_size=model.vocab_size)
    loss = model.get_causal_loss(batch)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
