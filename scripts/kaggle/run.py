"""
Run scripts/kaggle/on_gpu.py on a free Kaggle T4 and download its logs.

    KAGGLE_TOKENS="$(printf '%s\n%s' "$FIRST" "$SECOND")" python scripts/kaggle/run.py --out logs

The tokens are tried in order. Neither a token nor the account name is printed.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUG = "xsake-cuda-benchmark"
CODE_FOLDERS = ["kernels", "benchmarks", "tests"]
REQUEST = ROOT / "scripts/kaggle/gpu_run_request.txt"


def sign_in():
    from kaggle.api.kaggle_api_extended import KaggleApi

    tokens = [t.strip() for t in os.environ.pop("KAGGLE_TOKENS", "").splitlines() if t.strip()]
    for number, token in enumerate(tokens, start=1):
        os.environ["KAGGLE_API_TOKEN"] = token
        api = KaggleApi()
        try:
            api.authenticate()
        except (Exception, SystemExit) as error:
            print(f"Token {number} was refused ({type(error).__name__}).")
            continue
        if api.config_values.get("username"):
            print(f"Token {number} works.")
            return api
        print(f"Token {number} was refused.")
    sys.exit(f"Kaggle refused all {len(tokens)} tokens.")


def pack(commit, folders):
    """These folders of a commit, as a tar file in base64."""
    code = subprocess.check_output(
        ["git", "archive", "--format=tar.gz", commit, *folders], cwd=ROOT
    )
    return base64.b64encode(code).decode()


def versions_to_compare(request):
    """
    The lines "compare <commit> <label>" of the request file, as (commit, label, dtype).
    A line that starts with "compare16" asks for float16.
    """
    dtypes = {"compare": "float32", "compare16": "float16"}
    lines = [line.split(maxsplit=2) for line in request.splitlines()]
    return [(words[1], words[2].strip(), dtypes[words[0]]) for words in lines
            if len(words) == 3 and words[0] in dtypes]


def write_kernel(folder, user):
    """Write the script, with the committed code inside, and its settings."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    versions = [(version, label, dtype, pack(version, ["kernels"]))
                for version, label, dtype in versions_to_compare(REQUEST.read_text())]
    script = (ROOT / "scripts/kaggle/on_gpu.py").read_text()
    script = script.replace('ARCHIVE = ""', f'ARCHIVE = "{pack("HEAD", CODE_FOLDERS)}"')
    script = script.replace('COMMIT = ""', f'COMMIT = "{commit}"')
    script = script.replace("VERSIONS = []", f"VERSIONS = {versions!r}")
    (folder / "on_gpu.py").write_text(script)
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{SLUG}",
        "title": SLUG,
        "code_file": "on_gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
    }))


def wait(api, kernel, minutes):
    """Wait for the run to end. Return its last status, like COMPLETE or ERROR."""
    deadline = time.time() + minutes * 60
    status = "UNKNOWN"
    while time.time() < deadline:
        time.sleep(30)
        try:
            status = api.kernels_status(kernel).status.name
        except Exception as error:   # a short network problem must not lose the run
            print(f"Could not read the status ({type(error).__name__}), trying again.")
            continue
        print(f"{time.strftime('%H:%M:%S')} {status}", flush=True)
        if status not in ("QUEUED", "RUNNING", "NEW_SCRIPT"):
            break
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--minutes", type=int, default=60, help="limit for the GPU run")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    api = sign_in()
    user = api.config_values["username"]
    print(f"::add-mask::{user}")   # GitHub replaces it with *** in the log
    with tempfile.TemporaryDirectory() as folder:
        write_kernel(Path(folder), user)
        response = api.kernels_push(folder, timeout=str(args.minutes * 60))
    if response.error:
        sys.exit(f"Kaggle did not start the run: {response.error}")

    kernel = f"{user}/{SLUG}"
    status = wait(api, kernel, args.minutes + 90)   # it can wait in a queue first
    api.kernels_output(kernel, path=str(args.out), force=True, quiet=True)
    print(f"Finished with status {status}.")
    if status != "COMPLETE":
        sys.exit(1)


if __name__ == "__main__":
    main()
