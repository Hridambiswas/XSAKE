"""Tests for the comparison of kernel versions. They need no GPU."""

import json

from benchmarks.cuda_versions_summary import summarize


def _line(label, last_step, ms, seq=8192, mask="none"):
    return json.dumps({"label": label, "seq": seq, "mask": mask, "last_step": last_step, "ms": ms})


def test_steps_are_the_differences_between_the_times():
    lines = [_line("old", step, [ms]) for step, ms in
             [("add", 100.0), ("load", 10.0), ("score", 60.0), ("weigh", 65.0)]]
    assert "| old | 10.00 | 50.00 | 5.00 | 35.00 | 100.00 |" in summarize(lines)


def test_rounds_of_one_version_are_put_together():
    lines = [_line("new", "add", [1.0, 2.0]), _line("new", "add", [9.0]),
             _line("new", "add", [4.0], mask="heavy"), _line("new", "torch", [3.0])]
    assert "| new | 2.00 | 4.00 | 3.00 |" in summarize(lines)


def test_a_version_without_step_times_is_left_out_of_the_second_table():
    lines = [_line("a", step, [1.0]) for step in ("load", "score", "weigh", "add")]
    lines.append(_line("b", "add", [7.0]))
    whole, steps = summarize(lines).split("\n\n")
    assert "| b | 7.00 |" in whole
    assert "| b |" not in steps
