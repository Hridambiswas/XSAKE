"""
Turn the raw lines of benchmarks/cuda_benchmark.py into a Markdown table.

    python -m benchmarks.cuda_summary logs/cuda_benchmark.jsonl
"""

from __future__ import annotations
import argparse
import json

import numpy as np


def summarize(lines) -> str:
    records = [json.loads(line) for line in lines if line.strip()]
    rows = [r for r in records if r["kind"] == "measurement"]
    dense = {r["seq"]: np.median(r["ms"]) for r in rows
             if r["method"] == "torch dense fp32" and "ms" in r}
    table = [
        "| Tokens | Method | Blocks kept | Median ms | Middle half, ms | Time vs torch dense fp32 "
        "| Extra memory, MB | Difference from dense |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        name = r["method"] + (f" ({r['level']})" if r["level"] else "")
        start = f"| {r['seq']} | {name} | {r['kept_blocks']:.0%} "
        if "error" in r:
            table.append(start + f"| {r['error']} | | | | |")
            continue
        low, middle, high = np.percentile(r["ms"], [25, 50, 75])
        ratio = f"{middle / dense[r['seq']]:.2f}x" if r["seq"] in dense else ""
        difference = r.get("difference_from_dense")
        table.append(
            start + f"| {middle:.2f} | {low:.2f} to {high:.2f} | {ratio} "
            f"| {r['peak_bytes'] / 2**20:.0f} "
            f"| {'' if difference is None else format(difference, '.1e')} |"
        )
    return "\n".join(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("log")
    with open(parser.parse_args().log) as log:
        print(summarize(log))
