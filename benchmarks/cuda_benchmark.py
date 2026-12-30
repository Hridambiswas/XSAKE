"""
Time the CUDA block-sparse kernel against PyTorch's attention on one GPU.

    python kernels/cuda/build.py
    python -m benchmarks.cuda_benchmark --out logs

It writes one JSON line per measurement, with every single timing, and draws no
conclusion. benchmarks/cuda_summary.py turns the lines into a table.

The inputs are random and the HADS masks come from the synthetic profile in
hads_pattern.py. So the distance from dense attention shows how much of the
attention was dropped here. It says nothing about the quality of a real model.
"""

from __future__ import annotations
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from kernels.cuda.attention import BlockSparseAttention
from kernels.hads.hads_pattern import _build_head_mask, dummy_hads_profile

HEADS = 12
DIM = 64
BLOCK_SIZE = 64

# (lowest, highest) share of the long range blocks that a head skips. Nearby
# blocks are always kept, so the real share is measured and logged.
SPARSITY_LEVELS = {"light": (0.10, 0.50), "medium": (0.10, 0.90), "heavy": (0.80, 0.98)}


def hads_mask(seq, level):
    low, high = SPARSITY_LEVELS[level]
    profile = dummy_hads_profile(HEADS, seq, BLOCK_SIZE, low, high)
    return np.array(profile.block_masks)


def fixed_mask(seq, level):
    """The usual fixed pattern: one mask for all heads, with the mean sparsity."""
    low, high = SPARSITY_LEVELS[level]
    mask = _build_head_mask((low + high) / 2, seq // BLOCK_SIZE, window_size=2, seed=0)
    return np.broadcast_to(mask, (HEADS, *mask.shape))


def torch_attention(dtype=torch.float32, mask=None):
    """PyTorch's own attention. It picks its fastest backend by itself."""
    if mask is not None:
        tokens = torch.from_numpy(mask.copy()).cuda()
        mask = tokens.repeat_interleave(BLOCK_SIZE, 1).repeat_interleave(BLOCK_SIZE, 2)
    return lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=mask), dtype


def our_attention(mask, dtype=torch.float32):
    return BlockSparseAttention(mask, HEADS, BLOCK_SIZE), dtype


def methods_for(seq):
    """Yield (name, sparsity level, block mask or None, function that sets it up)."""
    half = torch.float16
    everything = np.ones((HEADS, seq // BLOCK_SIZE, seq // BLOCK_SIZE), dtype=bool)
    yield "torch dense fp32", None, None, lambda: torch_attention()
    yield "torch dense fp16", None, None, lambda: torch_attention(half)
    yield "ours, nothing skipped", None, everything, lambda: our_attention(everything)
    yield "ours fp16, nothing skipped", None, everything, lambda: our_attention(everything, half)
    for level in SPARSITY_LEVELS:
        hads, fixed = hads_mask(seq, level), fixed_mask(seq, level)
        yield "torch with HADS mask", level, hads, lambda m=hads: torch_attention(mask=m)
        yield "torch fp16 with HADS mask", level, hads, lambda m=hads: torch_attention(half, m)
        yield "ours, HADS mask", level, hads, lambda m=hads: our_attention(m)
        yield "ours fp16, HADS mask", level, hads, lambda m=hads: our_attention(m, half)
        yield "ours, fixed mask", level, fixed, lambda m=fixed: our_attention(m)
        yield "ours fp16, fixed mask", level, fixed, lambda m=fixed: our_attention(m, half)


def measure(setup, inputs, warmup, runs):
    """Return the output, all timings, and the extra peak memory in bytes."""
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    attend, dtype = setup()   # memory for a mask counts too
    q, k, v = (x.to(dtype) for x in inputs)
    # .to() makes no copy for fp32. Copies for fp16 are inputs, so they don't count.
    if dtype != inputs[0].dtype:
        before += sum(x.numel() * x.element_size() for x in (q, k, v))
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        attend(q, k, v)
    milliseconds = []
    for _ in range(runs):
        # The GPU works in the background, so wait for it before each clock reading.
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = attend(q, k, v)
        torch.cuda.synchronize()
        milliseconds.append((time.perf_counter() - start) * 1000)
        if len(milliseconds) < runs:
            del out   # so that no run holds the output of the run before it
    return out.float(), milliseconds, torch.cuda.max_memory_allocated() - before


def relative_difference(actual, expected):
    return float((actual - expected).norm() / expected.norm())


def environment():
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm",
         "--format=csv,noheader"], capture_output=True, text=True,
    ).stdout.splitlines()
    return {
        "kind": "environment", "gpu": torch.cuda.get_device_name(0), "nvidia_smi": smi[:1],
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, required=True, help="folder for the logs")
    parser.add_argument("--seq", type=int, nargs="+", default=[1024, 2048, 4096, 8192, 16384])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with open(args.out / "cuda_benchmark.jsonl", "w") as log:
        def write(record):
            log.write(json.dumps(record) + "\n")
            log.flush()

        write(environment())
        for seq in args.seq:
            torch.manual_seed(0)
            inputs = [torch.randn(1, HEADS, seq, DIM, device="cuda") for _ in range(3)]
            dense = None   # output of dense attention
            masked = {}    # output of PyTorch in fp32 with the same HADS mask, per level
            for name, level, mask, setup in methods_for(seq):
                record = {
                    "kind": "measurement", "method": name, "level": level, "seq": seq,
                    "batch": 1, "heads": HEADS, "dim": DIM, "block_size": BLOCK_SIZE,
                    "kept_blocks": 1.0 if mask is None else float(mask.mean()),
                    "warmup": args.warmup,
                }
                try:
                    out, record["ms"], record["peak_bytes"] = measure(
                        setup, inputs, args.warmup, args.runs
                    )
                except torch.cuda.OutOfMemoryError:
                    record["error"] = "out of memory"
                else:
                    if name == "torch dense fp32":
                        dense = out
                    if name == "torch with HADS mask":
                        masked[level] = out
                    if dense is not None:
                        record["difference_from_dense"] = relative_difference(out, dense)
                    if "HADS mask" in name and level in masked:
                        # the same mask on both sides, so this is the kernel's own error,
                        # and for fp16 also the rounding of the inputs
                        record["difference_from_torch_same_mask"] = relative_difference(
                            out, masked[level]
                        )
                    del out
                write(record)
                shown = f"{np.median(record['ms']):9.2f} ms" if "ms" in record else record["error"]
                print(f"{seq:6d}  {name:26s} {level or '-':7s} {shown}", flush=True)


if __name__ == "__main__":
    main()
