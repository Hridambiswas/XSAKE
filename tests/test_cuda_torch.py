"""
Tests for the PyTorch extension.

They need the extension: python kernels/cuda/build.py
The tests marked with needs_gpu also need an NVIDIA GPU.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
try:
    from kernels.cuda.attention import BlockSparseAttention
except ImportError:
    pytest.skip("the extension is not built", allow_module_level=True)

from kernels.hads.hads_pattern import dummy_hads_profile

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_gpu)]
HEADS = 4


DTYPES = [torch.float32, torch.float16]


def _inputs(device="cpu", seq=512, dim=64, dtype=torch.float32):
    torch.manual_seed(0)
    return [torch.randn(2, HEADS, seq, dim, device=device).to(dtype) for _ in range(3)]


def _hads_mask(seq, block_size):
    return np.array(dummy_hads_profile(HEADS, seq, block_size, window_size=0).block_masks)


def _token_mask(mask, block_size, causal):
    tokens = torch.from_numpy(mask).repeat_interleave(block_size, 1)
    tokens = tokens.repeat_interleave(block_size, 2)
    return tokens.tril() if causal else tokens


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("dim", [32, 64])
def test_matches_pytorch_with_a_mask(device, dim, block_size, causal):
    q, k, v = _inputs(device, dim=dim)
    mask = _hads_mask(512, block_size)
    # causal attention needs its own block, or the first token sees nothing
    mask |= np.eye(mask.shape[-1], dtype=bool)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=_token_mask(mask, block_size, causal).to(device)
    )
    actual = BlockSparseAttention(mask, HEADS, block_size, causal)(q, k, v)
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("dim", [32, 64])
def test_float16_matches_pytorch_in_float32(device, dim, block_size, causal):
    q, k, v = _inputs(device, dim=dim, dtype=torch.float16)
    mask = _hads_mask(512, block_size)
    mask |= np.eye(mask.shape[-1], dtype=bool)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(),
        attn_mask=_token_mask(mask, block_size, causal).to(device),
    )
    actual = BlockSparseAttention(mask, HEADS, block_size, causal)(q, k, v)
    assert actual.dtype == torch.float16
    # float16 has steps of 0.001 between 1 and 2, and the weights are rounded too
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_float16_with_scores_too_large_for_float16(device):
    q, k, v = _inputs(device, dtype=torch.float16)
    q, k = q * 50, k * 50
    assert torch.isinf(q @ k.transpose(-1, -2)).any()
    mask = _hads_mask(512, 64)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.double(), k.double(), v.double(),
        attn_mask=_token_mask(mask, 64, causal=False).to(device),
    )
    actual = BlockSparseAttention(mask, HEADS, 64)(q, k, v)
    # At this size even float32 rounds the scores enough to move the output by 0.002.
    torch.testing.assert_close(actual.double(), expected, atol=5e-3, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_float16_from_any_address(device):
    """The GPU loads 16 bytes at once. A slice may start in the middle of them."""
    q, k, v = _inputs(device, dtype=torch.float16)
    attend = BlockSparseAttention(_hads_mask(512, 64), HEADS, 64)

    def shifted(x):
        longer = torch.zeros(x.numel() + 1, dtype=x.dtype, device=device)
        longer[1:] = x.flatten()
        return longer[1:].view(x.shape)

    moved = [shifted(x) for x in (q, k, v)]
    assert moved[0].data_ptr() % 16 != 0
    assert torch.equal(attend(*moved), attend(q, k, v))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_skipped_blocks_are_never_read(device, dtype):
    q, k, v = _inputs(device, dtype=dtype)
    mask = _hads_mask(512, 64)
    mask[:, :, 1] = False
    attend = BlockSparseAttention(mask, HEADS, 64)
    expected = attend(q, k, v)
    k[:, :, 64:128] = float("nan")
    v[:, :, 64:128] = float("nan")
    assert torch.equal(attend(q, k, v), expected)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_zeros_when_nothing_is_kept(device, dtype):
    q, k, v = _inputs(device, dtype=dtype)
    mask = np.ones((HEADS, 8, 8), dtype=bool)
    mask[1, 2] = False
    out = BlockSparseAttention(mask, HEADS, 64)(q, k, v)
    assert (out[:, 1, 128:192] == 0).all()
    assert torch.isfinite(out).all()


def test_transposed_inputs_are_accepted():
    """The usual view(...).transpose(1, 2) in a model isn't contiguous."""
    q, k, v = _inputs()
    attend = BlockSparseAttention(_hads_mask(512, 64), HEADS, 64)
    moved = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k, v)]
    assert not moved[0].is_contiguous()
    assert torch.equal(attend(*moved), attend(q, k, v))


def test_wrong_inputs_are_refused():
    q, k, v = _inputs()
    attend = BlockSparseAttention(_hads_mask(512, 64), HEADS, 64)
    with pytest.raises(ValueError, match="q must be"):
        attend(q[:, :, :256], k[:, :, :256], v[:, :, :256])
    with pytest.raises(RuntimeError, match="float32"):
        attend(q.double(), k.double(), v.double())
    with pytest.raises(RuntimeError, match="same dtype"):
        attend(q, k, v.half())
    with pytest.raises(RuntimeError, match="same shape"):
        attend(q, k, v[:1])
    with pytest.raises(NotImplementedError, match="no backward pass"):
        attend(q.requires_grad_(), k, v)


@needs_gpu
def test_gpu_limits_are_checked():
    q, k, v = _inputs("cuda", dim=48)
    with pytest.raises(RuntimeError, match="dim must be 32 or 64"):
        BlockSparseAttention(_hads_mask(512, 64), HEADS, 64)(q, k, v)
    q, k, v = _inputs("cuda")
    with pytest.raises(RuntimeError, match="multiple of 32"):
        BlockSparseAttention(_hads_mask(512, 16), HEADS, 16)(q, k, v)


@needs_gpu
@pytest.mark.parametrize("dtype", DTYPES)
def test_every_step_can_be_timed(dtype):
    """The output is only right with all steps, but the shorter kernels must run."""
    q, k, v = _inputs("cuda", dtype=dtype)
    attend = BlockSparseAttention(_hads_mask(512, 64), HEADS, 64)
    expected = attend(q, k, v)
    for last_step in range(3):
        attend.last_step = last_step
        assert (attend(q, k, v) == 0).all()   # nothing was added up
    attend.last_step = 3
    assert torch.equal(attend(q, k, v), expected)
    attend.last_step = 4
    with pytest.raises(RuntimeError, match="last_step"):
        attend(q, k, v)
