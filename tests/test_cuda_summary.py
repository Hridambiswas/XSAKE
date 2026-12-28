"""Tests for the table made from the raw benchmark lines."""

import json

from benchmarks.cuda_summary import summarize


def _line(method, level=None, **values):
    return json.dumps({"kind": "measurement", "method": method, "level": level,
                       "seq": 1024, "kept_blocks": 0.5, **values})


def test_table():
    table = summarize([
        json.dumps({"kind": "environment", "gpu": "none"}),
        _line("torch dense fp32", ms=[1, 2, 2, 3, 90], peak_bytes=2**20,
              difference_from_dense=0.0),
        _line("ours, HADS mask", "medium", ms=[3.0] * 5, peak_bytes=2**21,
              difference_from_dense=0.25),
        _line("torch with HADS mask", "medium", error="out of memory"),
    ]).splitlines()
    assert len(table) == 5
    assert table[2] == ("| 1024 | torch dense fp32 | 50% | 2.00 | 2.00 to 3.00 "
                        "| 1.00x | 1 | 0.0e+00 |")
    assert "| 3.00 | 3.00 to 3.00 | 1.50x | 2 | 2.5e-01 |" in table[3]
    assert "out of memory" in table[4]
    assert len({row.count("|") for row in table}) == 1
