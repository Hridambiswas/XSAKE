"""Tests for the table made from the losses of the real model."""

import json

import pytest

from benchmarks.real_model_summary import mean_with_interval, summarize


def _line(method, losses, level=None, kept=0.5):
    return json.dumps({"seq": 1024, "method": method, "level": level, "kept": kept,
                       "loss": dict(zip("abc", losses))})


def test_books_are_compared_one_by_one():
    table = summarize([
        _line("dense", [1.0, 2.0, 3.0], kept=1.0),
        _line("HADS", [1.5, 2.5, 3.5], "heavy"),
    ]).splitlines()
    assert table[2] == "| 1024 | dense | 100% | 2.000 |  | 7.4 |"
    # the same step up in every book leaves no doubt about it
    assert table[3] == "| 1024 | HADS (heavy) | 50% | 2.500 | 0.500 (0.500 to 0.500) | 12.2 |"


def test_the_interval_gets_wider_with_the_spread():
    mean, low, high = mean_with_interval([0.0, 1.0] * 50)
    assert mean == 0.5
    # 1.96 standard errors of 0.05
    assert (low, high) == pytest.approx((0.4, 0.6), abs=0.02)
