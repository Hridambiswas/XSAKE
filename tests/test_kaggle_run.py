"""Tests for the part of the Kaggle run that needs no Kaggle account."""

import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "scripts/kaggle/run.py"
spec = importlib.util.spec_from_file_location("kaggle_run", SCRIPT)
kaggle_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kaggle_run)


def test_versions_are_read_from_the_request():
    request = (
        'A line "compare <commit> <label>" also times the kernel of that commit.\n'
        "compare abc1234 before\n"
        "compare16 def5678 sums in registers \n"
        "done 1234567 an older one\n"
        "Run 2: compare several versions\n"
    )
    assert kaggle_run.versions_to_compare(request) == [
        ("abc1234", "before", "float32"), ("def5678", "sums in registers", "float16"),
    ]


def test_no_versions_is_fine():
    assert kaggle_run.versions_to_compare("Run 1: first test\n") == []


def test_the_script_gets_the_code_and_the_versions(tmp_path, monkeypatch):
    monkeypatch.setattr(kaggle_run, "versions_to_compare", lambda _: [("HEAD", "it's new", "float16")])
    kaggle_run.write_kernel(tmp_path, "someone")
    script = (tmp_path / "on_gpu.py").read_text()
    compile(script, "on_gpu.py", "exec")
    values = {}
    for line in script.splitlines():
        if line.startswith(("ARCHIVE = ", "COMMIT = ", "VERSIONS = ")):
            exec(line, values)
    assert len(values["COMMIT"]) == 40
    assert values["ARCHIVE"]
    [(commit, label, dtype, archive)] = values["VERSIONS"]
    assert (commit, label, dtype) == ("HEAD", "it's new", "float16") and archive


def test_the_measured_entropies_are_in_the_repository():
    [line] = [line for line in (SCRIPT.parent / "on_gpu.py").read_text().splitlines()
              if line.startswith("ENTROPIES = ")]
    values = {}
    exec(line, values)
    measured = json.loads((SCRIPT.parents[2] / values["ENTROPIES"]).read_text())
    assert all(np.shape(layers) == (30, 9) for layers in measured["entropies"].values())
