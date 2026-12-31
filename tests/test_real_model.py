"""Tests for the check with a real model. They use random inputs and need no download."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from benchmarks.masks import causal_share, window_mask
from benchmarks.real_model import EntropyMeter, masked_attention, methods_for
from benchmarks.small_llama import dense_attention
from kernels.hads.hads_pattern import compute_attention_entropy


def _inputs(tokens=256):
    torch.manual_seed(0)
    return [torch.randn(1, 3, tokens, 16) for _ in range(3)]


def test_entropy_is_the_one_of_hads():
    q, k, v = _inputs()
    scores = q @ k.transpose(-1, -2) / 4
    weights = scores.masked_fill(~torch.ones(256, 256, dtype=torch.bool).tril(), -torch.inf)
    expected = compute_attention_entropy(weights.softmax(-1).numpy())

    meter = EntropyMeter(layers=2, heads=3)
    for _ in range(2):   # the mean of two equal books
        out = meter(1, q, k, v, step=100)
    assert torch.equal(out, dense_attention(1, q, k, v))
    assert np.allclose(meter.mean()[1], expected, atol=1e-4)
    # only the last 64 of the 256 queries have the first block outside of their window
    share = weights.softmax(-1)[0, :, 192:, :64].sum(-1).mean(-1)
    assert np.allclose(meter.mean_first_block()[1], share, atol=1e-4)


def test_masked_attention():
    q, k, v = _inputs(512)
    everything = np.tri(8, dtype=bool)[None].repeat(3, 0)
    dense = dense_attention(0, q, k, v)
    assert torch.allclose(masked_attention([everything])(0, q, k, v), dense, atol=1e-5)

    attend = masked_attention([window_mask(3, 512, keep_first=False)])
    before = attend(0, q, k, v)
    k[:, :, :64] = 9   # the first block, which only the first three blocks can see
    after = attend(0, q, k, v)
    assert torch.equal(before[:, :, 192:], after[:, :, 192:])
    assert not torch.allclose(before[:, :, :192], after[:, :, :192])


def test_hads_and_the_fixed_mask_keep_the_same_share():
    entropies = np.random.default_rng(0).uniform(0.5, 5, (4, 9)).tolist()
    shares = {}
    for name, level, masks in methods_for(entropies, 4096):
        assert len(masks) == 4
        shares[name, level] = causal_share(masks)
    for (name, level), share in shares.items():
        if name.startswith("HADS"):
            assert shares[name.replace("HADS", "fixed"), level] == pytest.approx(share, abs=0.01)
