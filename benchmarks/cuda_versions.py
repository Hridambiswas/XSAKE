"""
Time one version of the CUDA kernel, to compare it with other versions.

    cd <folder with that version of kernels/, built>
    python -m benchmarks.cuda_versions --label "2x2 scores" --out versions.jsonl

It adds JSON lines to the file, so several versions can write to the same one.
scripts/kaggle/on_gpu.py does this for the commits named in gpu_run_request.txt.
benchmarks/cuda_versions_summary.py turns the lines into tables.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmarks.cuda_benchmark import (
    DIM, HEADS, measure, our_attention, relative_difference, torch_attention,
)
from benchmarks.masks import BLOCK_SIZE, hads_mask

STEPS = ["load", "score", "weigh", "add"]


def stop_after(attention, step):
    attention.last_step = step
    return attention


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seq", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    parser.add_argument("--steps-seq", type=int, default=8192)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)

    with open(args.out, "a") as log:
        def write(**record):
            log.write(json.dumps({"label": args.label, **record}) + "\n")
            log.flush()
            print(f"{args.label:20s} {record['seq']:6d} {record['mask']:7s} "
                  f"{record['last_step']:6s} {np.median(record['ms']):9.2f} ms", flush=True)

        for seq in args.seq:
            torch.manual_seed(0)
            inputs = [torch.randn(1, HEADS, seq, DIM, device="cuda") for _ in range(3)]
            everything = np.ones((HEADS, seq // BLOCK_SIZE, seq // BLOCK_SIZE), dtype=bool)
            dense, ms, _ = measure(lambda: torch_attention(dtype), inputs, args.warmup, args.runs)
            write(seq=seq, mask="none", last_step="torch", ms=ms)

            for name, mask in [("none", everything), ("heavy", hads_mask(HEADS, seq, "heavy"))]:
                out, ms, _ = measure(
                    lambda: our_attention(mask, dtype), inputs, args.warmup, args.runs
                )
                # only the kernel that skips nothing must agree with dense attention
                extra = {} if name == "heavy" else {
                    "difference_from_dense": relative_difference(out, dense)
                }
                write(seq=seq, mask=name, last_step="add", ms=ms, **extra)

            if seq == args.steps_seq:
                for step, name in enumerate(STEPS[:-1]):
                    def setup():
                        attention, _ = our_attention(everything, dtype)
                        return stop_after(attention, step), dtype
                    _, ms, _ = measure(setup, inputs, args.warmup, args.runs)
                    write(seq=seq, mask="none", last_step=name, ms=ms)


if __name__ == "__main__":
    main()
