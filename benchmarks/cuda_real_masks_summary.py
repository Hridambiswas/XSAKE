"""
Turn the raw lines of benchmarks/cuda_real_masks.py into a Markdown table.

    python -m benchmarks.cuda_real_masks_summary logs/cuda_real_masks.jsonl
"""

from __future__ import annotations
import argparse
import json

import numpy as np


def whole_model(record):
    """The time of all layers: the sum of their medians. One mask can stand for all."""
    return np.median(record["ms"], axis=1).mean() * record["layers"]


def summarize(lines) -> str:
    rows = [json.loads(line) for line in lines if line.strip()]
    rows = [r for r in rows if r["kind"] == "measurement"]
    dense = {(r["seq"], r["dtype"]): whole_model(r) for r in rows
             if r["method"] == "torch dense" and "error" not in r}
    table = [
        "| Tokens | Type | Method | Blocks kept | All layers, ms | Time vs torch dense "
        "| Extra memory, MB |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        name = r["method"] + (f" ({r['level']})" if r["level"] else "")
        start = f"| {r['seq']} | {r['dtype']} | {name} | {r['kept']:.0%} "
        if "error" in r:
            table.append(start + f"| {r['error']} | | |")
            continue
        total, base = whole_model(r), dense.get((r["seq"], r["dtype"]))
        ratio = f"{total / base:.2f}x" if base else ""
        table.append(start + f"| {total:.1f} | {ratio} | {r['peak_bytes'] / 2**20:.0f} |")
    return "\n".join(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("log")
    with open(parser.parse_args().log) as log:
        print(summarize(log))
