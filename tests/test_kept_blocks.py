"""Tests for the list of kept blocks that the CUDA kernel works from."""

import numpy as np
import pytest

from kernels.cuda.kept_blocks import list_kept_blocks


def test_small_example():
    mask = [[[1, 0, 1], [0, 0, 0], [0, 1, 0]],
            [[0, 0, 1], [1, 1, 1], [0, 0, 0]]]
    kept = list_kept_blocks(mask, heads=2)
    assert kept.row_start.tolist() == [0, 2, 2, 3, 4, 7, 7]
    assert kept.kv_index.tolist() == [0, 2, 1, 2, 0, 1, 2]
    assert kept.kept_fraction == 7 / 18


def test_list_rebuilds_the_mask():
    mask = np.random.default_rng(0).random((3, 8, 8)) < 0.4
    kept = list_kept_blocks(mask, heads=3)
    rebuilt = np.zeros((24, 8), dtype=bool)
    for row in range(24):
        rebuilt[row, kept.kv_index[kept.row_start[row]:kept.row_start[row + 1]]] = True
    np.testing.assert_array_equal(rebuilt.reshape(3, 8, 8), mask)


def test_one_mask_is_shared_by_all_heads():
    mask = np.tril(np.ones((4, 4), dtype=bool))
    shared = list_kept_blocks(mask, heads=2)
    repeated = list_kept_blocks(np.stack([mask, mask]), heads=2)
    np.testing.assert_array_equal(shared.row_start, repeated.row_start)
    np.testing.assert_array_equal(shared.kv_index, repeated.kv_index)


@pytest.mark.parametrize("shape", [(4,), (3, 4, 4), (2, 4, 5), (1, 2, 4, 4)])
def test_wrong_shapes_are_refused(shape):
    with pytest.raises(ValueError, match="block_mask must be"):
        list_kept_blocks(np.ones(shape), heads=2)
