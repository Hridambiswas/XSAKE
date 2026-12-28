"""
Runs on Kaggle: build the CUDA extension, test it, then benchmark it.

scripts/kaggle/run.py puts the code of one commit into ARCHIVE below, so the
Kaggle side needs no internet and no access to GitHub. Everything written to
/kaggle/working is downloaded again by run.py.
"""

import base64
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ARCHIVE = ""
COMMIT = ""

LOGS = Path("/kaggle/working/logs")
CODE = Path("/kaggle/tmp/xsake")


def run(log_name, *command):
    """Run a command, show its output and keep it as a log. Stop if it fails."""
    print("$", " ".join(command), flush=True)
    with open(LOGS / log_name, "w") as log:
        process = subprocess.Popen(
            command, cwd=CODE, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
    if process.wait() != 0:
        sys.exit(f"failed: {' '.join(command)}")


LOGS.mkdir(parents=True, exist_ok=True)
CODE.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ARCHIVE))) as archive:
    archive.extractall(CODE, filter="data")
(LOGS / "commit.txt").write_text(COMMIT + "\n")

os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # Kaggle gives two T4s, use one
os.environ["JAX_PLATFORMS"] = "cpu"        # JAX only makes the masks
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"  # the T4
os.environ["PATH"] += ":/usr/local/cuda/bin"

run("nvidia_smi.txt", "nvidia-smi")
run("nvcc.txt", "nvcc", "--version")
run("build.txt", sys.executable, "kernels/cuda/build.py")
run("tests.txt", sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider",
    "tests/test_cuda_torch.py", "tests/test_cuda_cpu.py", "tests/test_kept_blocks.py")
run("benchmark.txt", sys.executable, "-m", "benchmarks.cuda_benchmark", "--out", str(LOGS))
run("summary.md", sys.executable, "-m", "benchmarks.cuda_summary",
    str(LOGS / "cuda_benchmark.jsonl"))
