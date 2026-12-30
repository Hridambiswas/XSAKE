"""
Block-sparse attention for PyTorch.

    from kernels.cuda.attention import BlockSparseAttention

    attend = BlockSparseAttention(block_mask, heads=12, block_size=64)
    out = attend(q, k, v)        # q, k, v: [batch, heads, seq, dim]

The inputs are float32 or float16, and the output has the same type. float16 is faster
on the GPU, as it runs on the tensor cores.

GPU tensors go to the CUDA kernel, CPU tensors to the slow C++ reference.
Build the extension first with `python kernels/cuda/build.py`.
"""

from __future__ import annotations
from typing import Optional

import numpy as np
import torch

from kernels.cuda.kept_blocks import list_kept_blocks

try:
    from kernels.cuda import _C
except ImportError as error:
    raise ImportError(
        "The extension is missing or was built for another PyTorch. "
        "Run: python kernels/cuda/build.py"
    ) from error

ALL_STEPS = 3


class BlockSparseAttention:
    """
    Attention that only computes the blocks each head keeps. Forward pass only.

    Args:
        block_mask: bool [blocks, blocks] or [heads, blocks, blocks]. True means the
                    queries in block i may look at the keys in block j.
        heads:      number of attention heads
        block_size: tokens per block. On the GPU a multiple of 32.
        causal:     also hide every key that comes after the query
    """

    def __init__(self, block_mask, heads: int, block_size: int, causal: bool = False):
        if isinstance(block_mask, torch.Tensor):
            block_mask = block_mask.cpu().numpy()
        # The list is made once here, as a mask is used for many batches.
        self.kept = list_kept_blocks(block_mask, heads)
        self.block_size = block_size
        self.causal = causal
        mask = np.broadcast_to(
            np.asarray(block_mask, dtype=np.uint8), (heads, self.kept.blocks, self.kept.blocks)
        )
        self._mask = torch.from_numpy(mask.copy())
        # Only for timing on the GPU: 0 loads, 1 also scores, 2 also weighs, 3 does it all.
        # With less than all steps the output is wrong.
        self.last_step = ALL_STEPS
        self._lists = {}   # one copy of the kept list per GPU

    def __call__(self, q, k, v, scale: Optional[float] = None) -> torch.Tensor:
        if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
            raise NotImplementedError(
                "There is no backward pass yet. Call this under torch.no_grad()."
            )
        expected = (self.kept.heads, self.kept.blocks * self.block_size)
        if q.dim() != 4 or tuple(q.shape[1:3]) != expected:
            raise ValueError(
                f"q must be [batch, {expected[0]}, {expected[1]}, dim], got {tuple(q.shape)}"
            )
        scale = q.shape[-1] ** -0.5 if scale is None else scale
        q, k, v = (x.contiguous() for x in (q, k, v))
        if q.is_cuda:
            row_start, kv_index = self._lists_on(q.device)
            return _C.forward_cuda(
                q, k, v, row_start, kv_index, self.block_size, scale, self.causal,
                self.last_step,
            )
        if q.dtype == k.dtype == v.dtype == torch.float16:
            # the reference only knows float32
            q, k, v = q.float(), k.float(), v.float()
            return self(q, k, v, scale).half()
        return _C.forward_cpu(q, k, v, self._mask, self.block_size, scale, self.causal)

    def _lists_on(self, device):
        if device not in self._lists:
            self._lists[device] = tuple(
                torch.from_numpy(x).to(device)
                for x in (self.kept.row_start, self.kept.kv_index)
            )
        return self._lists[device]
