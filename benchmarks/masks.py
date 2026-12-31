"""The block masks that the benchmarks use."""

from __future__ import annotations

import numpy as np

from kernels.hads.hads_pattern import _build_head_mask, dummy_hads_profile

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
