"""Tests for the benchmark with measured masks. They need no GPU."""

import json

import numpy as np
import pytest

from benchmarks.cuda_real_masks_summary import summarize


def _line(method, ms, level=None, **values):
    return json.dumps({"kind": "measurement", "method": method, "level": level, "seq": 1024,
                       "dtype": "float16", "layers": 3, "kept": 0.5, "ms": ms,
                       "peak_bytes": 2**20, **values})


def test_table_adds_up_the_layers():
    table = summarize([
        json.dumps({"kind": "environment"}),
        _line("torch dense", [[2.0, 2.0, 9.0]]),   # one mask stands for 3 layers
        _line("ours, HADS + first block", [[1.0], [2.0], [6.0]], "heavy"),
        _line("torch, HADS + first block", [], "heavy", error="out of memory"),
    ]).splitlines()
    assert table[2] == "| 1024 | float16 | torch dense | 50% | 6.0 | 1.00x | 1 |"
    assert "| 9.0 | 1.50x | 1 |" in table[3]
    assert "out of memory" in table[4]
    assert len({row.count("|") for row in table}) == 1


def test_our_kernel_gets_one_mask_per_layer():
    pytest.importorskip("torch")
    pytest.importorskip("kernels.cuda.attention", reason="needs the built extension",
                        exc_type=ImportError)
    from benchmarks.cuda_real_masks import methods_for, ours

    entropies = np.random.default_rng(0).uniform(0.5, 5, (4, 9)).tolist()
    counts = {}
    for name, level, masks, setup in methods_for(entropies, 1024):
        counts[name, level] = len(masks)
        if setup is ours:
            assert all(ours(mask).kept.heads == 9 for mask in masks)
    assert counts["ours, HADS + first block", "heavy"] == 4
    assert counts["torch, HADS + first block", "heavy"] == 1
