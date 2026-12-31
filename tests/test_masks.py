"""Tests for the masks of the benchmarks."""

import numpy as np
import pytest

from benchmarks.masks import (
    causal_share, fixed_mask_with_share, model_masks, window_mask,
)

ENTROPIES = [[0.5, 2.0, 1.0], [3.0, 1.0, 2.0]]


def test_model_masks_follow_the_entropy_of_each_head():
    masks = model_masks(ENTROPIES, 4096, "medium", keep_first=True)
    assert [mask.shape for mask in masks] == [(3, 64, 64)] * 2
    for entropies, mask in zip(ENTROPIES, masks):
        assert not np.triu(mask, k=1).any()
        kept = [causal_share(head) for head in mask]
        assert np.argsort(kept).tolist() == np.argsort(entropies).tolist()


def test_causal_share():
    everything = np.tri(8, dtype=bool)
    assert causal_share(everything) == 1
    assert causal_share([[everything] * 3] * 2) == 1
    assert causal_share(np.eye(8, dtype=bool)) == pytest.approx(8 / 36)


@pytest.mark.parametrize("keep_first", [False, True])
def test_the_fixed_mask_hits_the_share(keep_first):
    mask = fixed_mask_with_share(3, 4096, 0.5, keep_first)
    assert mask.shape == (3, 64, 64)
    assert causal_share(mask) == pytest.approx(0.5, abs=0.02)
    assert mask[:, :, 0].all() == keep_first


def test_window():
    mask = window_mask(2, 512, keep_first=False)
    assert mask[0, 5].tolist() == [False] * 3 + [True] * 3 + [False] * 2
    assert window_mask(2, 512, keep_first=True)[:, :, 0].all()
