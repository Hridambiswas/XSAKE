"""
Turn the lines of benchmarks/cuda_versions.py into Markdown tables.

    python -m benchmarks.cuda_versions_summary logs/versions.jsonl
"""

from __future__ import annotations
import argparse
import json

import numpy as np

STEPS = ["load", "score", "weigh", "add"]


def _table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def summarize(lines) -> str:
    """Two tables: the time of each version, and the share of each step in it."""
    timings = {}   # (label, seq, mask, last step) -> all timings, from every round
    for line in lines:
        if line.strip():
            r = json.loads(line)
            key = (r["label"], r["seq"], r["mask"], r["last_step"])
            timings.setdefault(key, []).extend(r["ms"])
    median = {key: float(np.median(ms)) for key, ms in timings.items()}
    labels = list(dict.fromkeys(key[0] for key in median))
    lengths = sorted({key[1] for key in median})

    def cell(*key):
        return f"{median[key]:.2f}" if key in median else ""

    cases = [(seq, mask) for mask in ("none", "heavy") for seq in lengths]
    # PyTorch is timed next to every version, as a check that the GPU ran the same
    whole = _table(
        ["Median ms"] + [f"{seq}, {'nothing skipped' if mask == 'none' else mask}"
                         for seq, mask in cases] + [f"torch dense, {lengths[-1]}"],
        [[label] + [cell(label, seq, mask, "add") for seq, mask in cases]
         + [cell(label, lengths[-1], "none", "torch")] for label in labels],
    )
    step_seqs = sorted({key[1] for key in median if key[3] == "load"})
    parts = [whole]
    for seq in step_seqs:
        rows = []
        for label in labels:
            ends = [median.get((label, seq, "none", step)) for step in STEPS]
            if None in ends:
                continue
            # each time covers all steps up to that one, so take the differences
            shares = np.diff([0.0, *ends])
            rows.append([label, *(f"{ms:.2f}" for ms in shares), f"{ends[-1]:.2f}"])
        parts.append(_table(
            [f"Added ms, {seq} tokens, nothing skipped", *STEPS, "all"], rows
        ))
    return "\n\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("log")
    with open(parser.parse_args().log) as log:
        print(summarize(log))
