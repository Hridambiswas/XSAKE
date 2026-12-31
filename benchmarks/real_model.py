"""
Do the HADS masks keep a real language model working?

    pip install huggingface_hub tokenizers safetensors pyarrow
    python -m benchmarks.real_model --out logs

It has two parts, and needs the internet but no GPU:

1. Calibration. It runs SmolLM2-135M on a few books and measures the entropy of each
   head. entropies.json holds the result. The GPU benchmark needs only this file to
   build the same masks, so it needs neither the model nor the internet.
2. Quality. It runs the model on other books, once with dense attention and once with
   each mask, and logs the mean loss per book: how badly it predicts the next token.

Dense attention with a mask gives the same output as the CUDA kernel with this mask.
That is what the tests of the kernel check, so this script can run without the kernel.
"""

from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from benchmarks.masks import (
    BLOCK_SIZE, SPARSITY_LEVELS, causal_share, fixed_mask_with_share, model_masks, window_mask,
)
from benchmarks.small_llama import SmallLlama, dense_attention

# Fixed versions, so the files can't change between two runs.
MODEL = "HuggingFaceTB/SmolLM2-135M"
MODEL_VERSION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
BOOKS = "emozilla/pg19-test"   # the test set of PG-19, old books from Project Gutenberg
BOOKS_VERSION = "c5e39bf32e33f9111323aa68d7d9000d22722035"
BOOKS_FILE = "data/test-00000-of-00001-29a571947c0b5ccc.parquet"
SKIP = 20_000   # characters, to get past the title pages and the table of contents


def load_books():
    """Return the tokens of all books, without their beginnings."""
    import pyarrow.parquet
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(
        hf_hub_download(MODEL, "tokenizer.json", revision=MODEL_VERSION))
    table = pyarrow.parquet.read_table(hf_hub_download(
        BOOKS, BOOKS_FILE, repo_type="dataset", revision=BOOKS_VERSION))
    for row in table.select(["short_book_title", "text"]).to_pylist():
        text = row["text"][SKIP:SKIP + 100_000]
        yield row["short_book_title"], torch.tensor(tokenizer.encode(text).ids)


class EntropyMeter:
    """
    Dense attention that also measures two things for each head: its entropy, and how much
    of its attention goes to the first block, for the queries that have it outside of
    their window.
    """

    def __init__(self, layers, heads):
        self.sum = torch.zeros(layers, heads)
        self.queries = torch.zeros(layers, 1)
        self.first_sum = torch.zeros(layers, heads)
        self.first_queries = torch.zeros(layers, 1)

    def __call__(self, layer, q, k, v, step=256):
        # A few queries at a time, or the weights would fill the memory.
        for start in range(0, q.shape[2], step):
            some = q[:, :, start:start + step]
            seen = k[:, :, :start + step]
            scores = some @ seen.transpose(-1, -2) * q.shape[-1] ** -0.5
            visible = torch.ones(scores.shape[-2:], dtype=torch.bool).tril(start)
            p = scores.masked_fill(~visible, -torch.inf).softmax(-1)
            self.sum[layer] -= torch.xlogy(p, p).sum(dim=(0, 2, 3))
            far = p[:, :, max(0, 3 * BLOCK_SIZE - start):, :BLOCK_SIZE]
            self.first_sum[layer] += far.sum(dim=(0, 2, 3))
            self.first_queries[layer] += far.shape[2]
        self.queries[layer] += q.shape[2]
        return dense_attention(layer, q, k, v)

    def mean(self):
        return self.sum / self.queries

    def mean_first_block(self):
        return self.first_sum / self.first_queries


def masked_attention(masks):
    """Dense attention that only sees the kept blocks. masks: one per layer."""
    def attend(layer, q, k, v):
        mask = torch.from_numpy(masks[layer].copy())
        tokens = mask.repeat_interleave(BLOCK_SIZE, 1).repeat_interleave(BLOCK_SIZE, 2).tril()
        return F.scaled_dot_product_attention(q, k, v, attn_mask=tokens)
    return attend


def methods_for(entropies, seq):
    """Yield (name, sparsity level, one mask per layer)."""
    layers, heads = len(entropies), len(entropies[0])
    for keep_first in (False, True):
        ending = " + first block" if keep_first else ""
        yield "window" + ending, None, [window_mask(heads, seq, keep_first)] * layers
        for level in SPARSITY_LEVELS:
            masks = model_masks(entropies, seq, level, keep_first)
            yield "HADS" + ending, level, masks
            # the same number of blocks, but the same ones for every head
            fixed = fixed_mask_with_share(heads, seq, causal_share(masks), keep_first)
            yield "fixed" + ending, level, [fixed] * layers


def loss(model, tokens, attend):
    return F.cross_entropy(model(tokens, attend)[:-1], tokens[1:]).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibrate", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--quality", type=int, nargs="*", default=[1024, 2048, 4096],
                        help="lengths, none to skip this part")
    parser.add_argument("--calibration-books", type=int, default=4)
    parser.add_argument("--books", type=int, default=16)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = SmallLlama.download(MODEL, MODEL_VERSION)
    longest = max(args.calibrate)
    books = [book for book in load_books() if len(book[1]) >= longest]
    calibration = books[:args.calibration_books]
    held_out = books[args.calibration_books:][:args.books]

    def rounded(means):
        return [[round(x, 4) for x in layer] for layer in means.tolist()]

    entropies, first_block = {}, {}
    for seq in args.calibrate:
        meter = EntropyMeter(model.layers, model.heads)
        for _, tokens in calibration:
            model(tokens[:seq], meter)
        entropies[seq] = rounded(meter.mean())
        first_block[seq] = rounded(meter.mean_first_block())
        print(f"calibrated {seq}", flush=True)
    (args.out / "entropies.json").write_text(json.dumps({
        "model": MODEL, "model_version": MODEL_VERSION, "books": BOOKS,
        "books_version": BOOKS_VERSION, "calibration_books": [name for name, _ in calibration],
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "entropies": entropies,   # [layers][heads] for each length
        "first_block": first_block,   # share of the attention, the same layout
    }) + "\n")

    with open(args.out / "quality.jsonl", "w") as log:
        for seq in args.quality:
            methods = [("dense", None, None), *methods_for(entropies[seq], seq)]
            for name, level, masks in methods:
                attend = dense_attention if masks is None else masked_attention(masks)
                record = {
                    "seq": seq, "method": name, "level": level,
                    "kept": 1.0 if masks is None else causal_share(masks),
                    "loss": {book: loss(model, tokens[:seq], attend)
                             for book, tokens in held_out},
                }
                log.write(json.dumps(record) + "\n")
                log.flush()
                mean = sum(record["loss"].values()) / len(held_out)
                print(f"{seq:5d}  {name:20s} {level or '-':7s} {record['kept']:4.0%} {mean:.3f}",
                      flush=True)


if __name__ == "__main__":
    main()
