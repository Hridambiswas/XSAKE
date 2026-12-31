"""The block masks that the benchmarks use."""

from __future__ import annotations

import numpy as np

from kernels.hads.hads_pattern import (
    _build_head_mask, dummy_hads_profile, profile_from_entropies,
)

BLOCK_SIZE = 64

# (lowest, highest) share of the long range blocks that a head skips. Nearby
# blocks are always kept, so the real share is measured and logged.
SPARSITY_LEVELS = {"light": (0.10, 0.50), "medium": (0.10, 0.90), "heavy": (0.80, 0.98)}


def hads_mask(heads, seq, level):
    """HADS masks from a synthetic profile, not from a model."""
    profile = dummy_hads_profile(heads, seq, BLOCK_SIZE, *SPARSITY_LEVELS[level])
    return np.array(profile.block_masks)


def fixed_mask(heads, seq, level):
    """The usual fixed pattern: one mask for all heads, with the mean sparsity."""
    low, high = SPARSITY_LEVELS[level]
    mask = _build_head_mask((low + high) / 2, seq // BLOCK_SIZE, window_size=2, seed=0)
    return np.broadcast_to(mask, (heads, *mask.shape))


# Masks for a causal language model. They have the shape [heads, blocks, blocks].

def model_masks(entropies, seq, level, keep_first):
    """HADS masks from the measured entropies of a model, [layers][heads]. One per layer."""
    return [np.array(profile_from_entropies(
        np.array(layer), seq, BLOCK_SIZE, *SPARSITY_LEVELS[level],
        causal=True, keep_first=keep_first,
    ).block_masks) for layer in entropies]


def window_mask(heads, seq, keep_first):
    """Only the nearby blocks, which HADS always keeps."""
    blocks = np.arange(seq // BLOCK_SIZE)
    distance = blocks[:, None] - blocks
    mask = (distance >= 0) & (distance <= 2)
    if keep_first:
        mask[:, 0] = True
    return np.broadcast_to(mask, (heads, *mask.shape))


def causal_share(masks):
    """The share of the blocks that are kept, of those that don't lie in the future."""
    masks = np.asarray(masks)
    return float(masks.sum() / (np.tri(masks.shape[-1]).sum() * masks[..., 0, 0].size))


def fixed_mask_with_share(heads, seq, share, keep_first):
    """One random mask for all heads that keeps about this share of the blocks."""
    options = [
        _build_head_mask(sparsity, seq // BLOCK_SIZE, window_size=2, seed=0,
                         causal=True, keep_first=keep_first)
        for sparsity in np.linspace(0, 1, 101)
    ]
    mask = min(options, key=lambda mask: abs(causal_share(mask) - share))
    return np.broadcast_to(mask, (heads, *mask.shape))
