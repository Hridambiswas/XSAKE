"""
Turn the raw lines of benchmarks/real_model.py into a Markdown table.

    python -m benchmarks.real_model_summary logs/quality.jsonl
"""

from __future__ import annotations
import argparse
import json

import numpy as np


def mean_with_interval(values, draws=10_000):
    """The mean and its 95% interval, from a bootstrap: average random picks of the books."""
    values = np.asarray(values)
    picks = np.random.default_rng(0).integers(len(values), size=(draws, len(values)))
    return values.mean(), *np.percentile(values[picks].mean(axis=1), [2.5, 97.5])


def summarize(lines) -> str:
    rows = [json.loads(line) for line in lines if line.strip()]
    dense = {r["seq"]: r["loss"] for r in rows if r["method"] == "dense"}
    table = [
        "| Tokens | Mask | Blocks kept | Loss | Added to dense attention (95% interval) "
        "| Perplexity |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        name = r["method"] + (f" ({r['level']})" if r["level"] else "")
        loss = np.mean(list(r["loss"].values()))
        # compared book by book, as some books are harder than others
        added = [r["loss"][book] - dense[r["seq"]][book] for book in r["loss"]]
        mean, low, high = mean_with_interval(added)
        change = "" if name == "dense" else f"{mean:.3f} ({low:.3f} to {high:.3f})"
        table.append(f"| {r['seq']} | {name} | {r['kept']:.0%} | {loss:.3f} | {change} "
                     f"| {np.exp(loss):.1f} |")
    return "\n".join(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("log")
    with open(parser.parse_args().log) as log:
        print(summarize(log))
