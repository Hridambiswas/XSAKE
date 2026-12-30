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

from kernels.cuda.kept_blocks import list_kept_blocks
from kernels.hads.hads_pattern import dummy_hads_profile
from kernels.pallas.sparse_attention import sparse_attention_reference

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")

HALVES = np.ctypeslib.ndpointer(np.float16, flags="C")
FLOATS = np.ctypeslib.ndpointer(np.float32, flags="C")
INTS = np.ctypeslib.ndpointer(np.int32, flags="C")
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


def _tiles(library, q, k, v, mask, block_size, causal=False):
    """Run the steps of the CUDA kernel for this dtype, one thread after the other."""
    batch, heads, seq, dim = q.shape
    kept = list_kept_blocks(mask, heads)
    out = np.empty_like(q)
    if q.dtype == np.float16:
        run, numbers = library.xsake_half_tiles, HALVES
    else:
        run, numbers = library.xsake_tiles, FLOATS
    run.argtypes = (
        [numbers] * 3 + [INTS] * 2 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, numbers]
    )
    failed = run(
        q, k, v, kept.row_start, kept.kv_index, batch, heads, seq, dim, block_size,
        dim ** -0.5, causal, out,
    )
    assert not failed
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


# The steps of the CUDA kernel

@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("dim", [32, 64])
def test_tiles_match_the_reference(library, dim, block_size, causal):
    q, k, v = _inputs(seq=512, dim=dim)
    mask = _hads_mask(4, 512, block_size)
    expected = _reference(library, q, k, v, mask, block_size, causal)
    actual = _tiles(library, q, k, v, mask, block_size, causal)
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_tiles_survive_large_scores(library):
    q, k, v = _inputs()
    mask = _hads_mask(4, 256, 64)
    expected = _reference(library, q * 100, k, v, mask, 64)
    actual = _tiles(library, q * 100, k, v, mask, 64)
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_tiles_give_zeros_when_nothing_is_kept(library):
    q, k, v = _inputs()
    mask = np.ones((4, 4, 4), dtype=bool)
    mask[1, 2] = False
    out = _tiles(library, q, k, v, mask, 64)
    np.testing.assert_allclose(out, _reference(library, q, k, v, mask, 64), atol=2e-6)
    assert (out[:, 1, 128:192] == 0).all()


def test_skipped_blocks_are_never_read(library):
    """Compute and then mask would let the NaN through, as NaN * 0 is NaN."""
    q, k, v = _inputs()
    mask = _hads_mask(4, 256, 64)
    mask[:, :, 1] = False
    expected = _tiles(library, q, k, v, mask, 64)
    k[:, :, 64:128] = np.nan
    v[:, :, 64:128] = np.nan
    np.testing.assert_array_equal(_tiles(library, q, k, v, mask, 64), expected)


# The steps for float16 inputs. The reference gets the same rounded inputs in float32.

def _half_inputs(**sizes):
    return tuple(x.astype(np.float16) for x in _inputs(**sizes))


def _half_reference(library, q, k, v, *args):
    q, k, v = (x.astype(np.float32) for x in (q, k, v))
    return _reference(library, q, k, v, *args)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("dim", [32, 64])
def test_half_tiles_match_the_reference(library, dim, block_size, causal):
    q, k, v = _half_inputs(seq=512, dim=dim)
    mask = _hads_mask(4, 512, block_size)
    expected = _half_reference(library, q, k, v, mask, block_size, causal)
    actual = _tiles(library, q, k, v, mask, block_size, causal)
    # float16 has steps of 0.001 between 1 and 2, and the weights are rounded too
    np.testing.assert_allclose(actual, expected, atol=2e-3)


def test_half_tiles_survive_scores_too_large_for_float16(library):
    q, k, v = _half_inputs()
    q, k = q * np.float16(100), k * np.float16(100)
    largest = np.abs(np.einsum("bhid,bhjd->bhij", q.astype(np.float32), k.astype(np.float32))).max()
    assert largest > np.finfo(np.float16).max
    mask = _hads_mask(4, 256, 64)
    actual = _tiles(library, q, k, v, mask, 64)
    expected = _half_reference(library, q, k, v, mask, 64)
    np.testing.assert_allclose(actual, expected, atol=2e-3)


def test_half_tiles_stay_exact_for_long_inputs(library):
    """All weights are 1 here. A float16 total could not count further than 2048."""
    q, k, v = _half_inputs(batch=1, heads=1, seq=4096)
    q[:] = 0
    v[:] = 1
    mask = np.ones((1, 64, 64), dtype=bool)
    np.testing.assert_array_equal(_tiles(library, q, k, v, mask, 64), v)


def test_half_tiles_give_zeros_when_nothing_is_kept(library):
    q, k, v = _half_inputs()
    mask = np.ones((4, 4, 4), dtype=bool)
    mask[1, 2] = False
    out = _tiles(library, q, k, v, mask, 64)
    assert (out[:, 1, 128:192] == 0).all()
    assert (out[:, 0] != 0).any()


def test_half_tiles_never_read_skipped_blocks(library):
    q, k, v = _half_inputs()
    mask = _hads_mask(4, 256, 64)
    mask[:, :, 1] = False
    expected = _tiles(library, q, k, v, mask, 64)
    k[:, :, 64:128] = np.nan
    v[:, :, 64:128] = np.nan
    np.testing.assert_array_equal(_tiles(library, q, k, v, mask, 64), expected)
