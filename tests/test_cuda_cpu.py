"""
CPU tests for the C++ side of the CUDA block-sparse attention.

The C++ code is compiled with g++ and called through ctypes, so no GPU is needed.
"""

import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from kernels.hads.hads_pattern import dummy_hads_profile
from kernels.pallas.sparse_attention import sparse_attention_reference

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")

FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C")
BYTES = np.ctypeslib.ndpointer(np.uint8, flags="C")


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    source = Path(__file__).with_name("cuda_cpu_library.cpp")
    target = tmp_path_factory.mktemp("cuda") / "xsake_cpu.so"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
         str(source), "-o", str(target)],
        check=True,
    )
    return ctypes.CDLL(str(target))


def _reference(library, q, k, v, mask, block_size, causal=False):
    batch, heads, seq, dim = q.shape
    out = np.empty_like(q)
    library.xsake_reference.argtypes = (
        [FLOATS] * 3 + [BYTES] + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, FLOATS]
    )
    library.xsake_reference.restype = None
    library.xsake_reference(
        q, k, v, mask.astype(np.uint8), batch, heads, seq, dim, block_size,
        dim ** -0.5, causal, out,
    )
    return out


def _inputs(batch=2, heads=4, seq=256, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    return tuple(
        rng.normal(size=(batch, heads, seq, dim)).astype(np.float32) for _ in range(3)
    )


def _hads_mask(heads, seq, block_size):
    profile = dummy_hads_profile(heads, seq, block_size, window_size=0)
    return np.array(profile.block_masks)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block_size", [32, 64])
def test_reference_matches_jax(library, block_size, causal):
    q, k, v = _inputs()
    mask = _hads_mask(4, 256, block_size)
    assert 0 < mask.mean() < 1
    expected, _ = sparse_attention_reference(
        q, k, v, mask, block_size=block_size, causal=causal
    )
    actual = _reference(library, q, k, v, mask, block_size, causal)
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_reference_survives_large_scores(library):
    """exp() of the raw scores would overflow here."""
    q, k, v = _inputs()
    mask = _hads_mask(4, 256, 64)
    expected, _ = sparse_attention_reference(q * 100, k, v, mask, block_size=64)
    actual = _reference(library, q * 100, k, v, mask, 64)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_reference_gives_zeros_when_nothing_is_kept(library):
    q, k, v = _inputs()
    mask = np.ones((4, 4, 4), dtype=bool)
    mask[1, 2] = False
    out = _reference(library, q, k, v, mask, 64)
    assert (out[:, 1, 128:192] == 0).all()
    assert (out[:, 0] != 0).any()
