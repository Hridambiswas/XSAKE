"""
Runs on Kaggle: build the CUDA extension, test it, then benchmark it.

scripts/kaggle/run.py puts the code of one commit into ARCHIVE below, so the
Kaggle side needs no internet and no access to GitHub. Everything written to
/kaggle/working is downloaded again by run.py.

If gpu_run_request.txt names older commits, their kernels are built as well and
timed one after the other, before the full benchmark.
"""

import base64
import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ARCHIVE = ""
COMMIT = ""
VERSIONS = []   # (commit, label, dtype, archive of kernels/) for each version to compare

LOGS = Path("/kaggle/working/logs")
CODE = Path("/kaggle/tmp/xsake")
ENTROPIES = "benchmarks/results/real_model_2026-12-31/entropies.json"   # of a real model
ROUNDS = 2   # time all versions twice, so a GPU that slows down over time shows up


def run(log_name, *command, folder=CODE, stop=True):
    """Run a command, show its output and keep it as a log. Return if it worked."""
    print("$", " ".join(command), flush=True)
    with open(LOGS / log_name, "a") as log:
        process = subprocess.Popen(
            command, cwd=folder, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
    worked = process.wait() == 0
    if stop and not worked:
        sys.exit(f"failed: {' '.join(command)}")
    return worked


def unpack(archive, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(archive))) as files:
        files.extractall(folder, filter="data")


def compare_versions():
    """Every version has its own CUDA kernel, but the benchmark and the masks are today's."""
    folders = []
    for commit, label, dtype, archive in VERSIONS:
        folder = CODE.parent / f"version_{commit}"
        unpack(archive, folder)
        shutil.copytree(CODE / "benchmarks", folder / "benchmarks")
        shutil.copytree(CODE / "kernels/hads", folder / "kernels/hads", dirs_exist_ok=True)
        run("versions_build.txt", sys.executable, "kernels/cuda/build.py", folder=folder)
        folders.append((label, dtype, folder))
    for _ in range(ROUNDS):
        for label, dtype, folder in folders:
            run("versions.txt", sys.executable, "-m", "benchmarks.cuda_versions",
                "--label", label, "--dtype", dtype, "--out", str(LOGS / "versions.jsonl"),
                folder=folder)
    run("versions_summary.md", sys.executable, "-m", "benchmarks.cuda_versions_summary",
        str(LOGS / "versions.jsonl"))


LOGS.mkdir(parents=True, exist_ok=True)
unpack(ARCHIVE, CODE)
(LOGS / "commit.txt").write_text(COMMIT + "\n")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # Kaggle gives two T4s, use one
os.environ["JAX_PLATFORMS"] = "cpu"        # JAX only makes the masks
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"  # the T4
os.environ["PATH"] += ":/usr/local/cuda/bin"

run("nvidia_smi.txt", "nvidia-smi")
run("nvcc.txt", "nvcc", "--version")
run("build.txt", sys.executable, "kernels/cuda/build.py")
# A run waits about an hour in the queue, so a failed test doesn't stop the benchmark.
# The run still counts as failed at the end.
tests_passed = run(
    "tests.txt", sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider",
    "tests/test_cuda_torch.py", "tests/test_cuda_cpu.py", "tests/test_kept_blocks.py",
    stop=False,
)
if VERSIONS:
    compare_versions()
run("real_masks.txt", sys.executable, "-m", "benchmarks.cuda_real_masks",
    "--entropies", ENTROPIES, "--out", str(LOGS))
run("real_masks_summary.md", sys.executable, "-m", "benchmarks.cuda_real_masks_summary",
    str(LOGS / "cuda_real_masks.jsonl"))
run("benchmark.txt", sys.executable, "-m", "benchmarks.cuda_benchmark", "--out", str(LOGS))
run("summary.md", sys.executable, "-m", "benchmarks.cuda_summary",
    str(LOGS / "cuda_benchmark.jsonl"))
if not tests_passed:
    sys.exit("some tests failed, see tests.txt")
