"""
Time the attention of a whole language model on one GPU, with the masks measured on it.

    python kernels/cuda/build.py
    python -m benchmarks.cuda_real_masks --entropies <folder>/entropies.json --out logs

benchmarks/real_model.py measured the entropies on SmolLM2-135M: 30 layers with 9 heads
of width 64. Every layer gets its own mask here, and attention is causal, so a token
only looks back. The inputs are random, as the time doesn't depend on them.

It writes one JSON line per method and length, with every single timing of every layer.
benchmarks/cuda_real_masks_summary.py turns the lines into a table.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.cuda_benchmark import environment, measure, relative_difference
from benchmarks.masks import (
    BLOCK_SIZE, SPARSITY_LEVELS, causal_share, model_masks, window_mask,
)
from kernels.cuda.attention import BlockSparseAttention

DIM = 64


def torch_dense(_):
    return lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)


def torch_masked(mask):
    tokens = torch.from_numpy(mask.copy()).cuda()
    tokens = tokens.repeat_interleave(BLOCK_SIZE, 1).repeat_interleave(BLOCK_SIZE, 2).tril()
    return lambda q, k, v: F.scaled_dot_product_attention(q, k, v, attn_mask=tokens)


def ours(mask):
    return BlockSparseAttention(mask, len(mask), BLOCK_SIZE, causal=True)


def methods_for(entropies, seq):
    """
    Yield (name, sparsity level, masks, function that sets up the attention for a mask).

    There is one mask per layer, or only one if all layers take the same time. That
    includes PyTorch with a mask, as it computes every score and hides some of them.
    """
    layers, heads = len(entropies), len(entropies[0])
    everything = np.tri(seq // BLOCK_SIZE, dtype=bool)[None].repeat(heads, 0)
    yield "torch dense", None, [everything], torch_dense
    yield "ours, nothing skipped", None, [everything], ours
    yield "ours, window + first block", None, [window_mask(heads, seq, True)], ours
    for level in SPARSITY_LEVELS:
        masks = model_masks(entropies, seq, level, keep_first=True)
        yield "torch, HADS + first block", level, masks[:1], torch_masked
        yield "ours, HADS + first block", level, masks, ours


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--entropies", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="folder for the logs")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    measured = json.loads(args.entropies.read_text())

    with open(args.out / "cuda_real_masks.jsonl", "w") as log:
        def write(record):
            log.write(json.dumps(record) + "\n")
            log.flush()

        write({**environment(), "model": measured["model"]})
        for seq, entropies in measured["entropies"].items():
            seq, layers, heads = int(seq), len(entropies), len(entropies[0])
            torch.manual_seed(0)
            inputs = [torch.randn(1, heads, seq, DIM, device="cuda") for _ in range(3)]
            for dtype in (torch.float16, torch.float32):
                expected = {}   # output of PyTorch for the first layer, per level
                for name, level, masks, attention in methods_for(entropies, seq):
                    record = {
                        "kind": "measurement", "method": name, "level": level, "seq": seq,
                        "dtype": str(dtype).removeprefix("torch."), "layers": layers,
                        "heads": heads, "dim": DIM, "block_size": BLOCK_SIZE,
                        "warmup": args.warmup, "kept": causal_share(masks), "ms": [],
                    }
                    try:
                        for layer, mask in enumerate(masks):
                            out, ms, record["peak_bytes"] = measure(
                                lambda: (attention(mask), dtype), inputs, args.warmup, args.runs
                            )
                            record["ms"].append(ms)
                            if layer > 0:
                                continue
                            same = "dense" if name == "ours, nothing skipped" else level
                            if name.startswith("torch"):
                                expected[level or "dense"] = out
                            elif same in expected:
                                record["difference_from_torch_same_mask"] = relative_difference(
                                    out, expected[same])
                    except torch.cuda.OutOfMemoryError:
                        record["error"] = "out of memory"
                        shown = record["error"]
                    else:
                        total = np.median(record["ms"], axis=1).mean() * layers
                        shown = f"{total:9.2f} ms"
                    write(record)
                    print(f"{seq:6d}  {record['dtype']}  {name:27s} {level or '-':7s} {shown}",
                          flush=True)


if __name__ == "__main__":
    main()
