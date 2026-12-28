"""
Turn a block mask into a list of the blocks to compute.

A mask says yes or no for every block, so a kernel that reads it has to visit
them all. The CUDA kernel gets this list instead and never sees a skipped block.
"""

from __future__ import annotations
from typing import NamedTuple

import numpy as np


class KeptBlocks(NamedTuple):
    """
    The key blocks that each row of query blocks needs, in the CSR layout.

    Row r = head * blocks + query_block needs the key blocks
    kv_index[row_start[r]], ..., kv_index[row_start[r + 1] - 1].
    """
    row_start: np.ndarray   # int32 [heads * blocks + 1]
    kv_index:  np.ndarray   # int32 [number of kept blocks]
    heads:     int
    blocks:    int          # blocks per sequence

    @property
    def kept_fraction(self) -> float:
        return len(self.kv_index) / (self.heads * self.blocks ** 2)


def list_kept_blocks(block_mask, heads: int) -> KeptBlocks:
    """
    Args:
        block_mask: bool [blocks, blocks], the same for every head,
                    or [heads, blocks, blocks]
        heads:      number of attention heads
    """
    mask = np.asarray(block_mask, dtype=bool)
    if mask.ndim == 2:
        mask = np.broadcast_to(mask, (heads, *mask.shape))
    if mask.ndim != 3 or mask.shape[0] != heads or mask.shape[1] != mask.shape[2]:
        raise ValueError(
            f"block_mask must be [blocks, blocks] or [{heads}, blocks, blocks], "
            f"got {np.shape(block_mask)}"
        )
    blocks = mask.shape[1]
    rows = mask.reshape(heads * blocks, blocks)
    row_start = np.concatenate([[0], np.cumsum(rows.sum(axis=1))]).astype(np.int32)
    # nonzero goes row by row, so the key blocks come out in the order of the rows
    kv_index = np.nonzero(rows)[1].astype(np.int32)
    return KeptBlocks(row_start, kv_index, heads, blocks)
