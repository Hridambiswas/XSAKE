"""Tests for the small Llama forward pass, with random weights. They need no download."""

import pytest

torch = pytest.importorskip("torch")

from benchmarks.small_llama import SmallLlama, dense_attention, rotary_angles, rotate

CONFIG = {
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
    "hidden_size": 32, "rms_norm_eps": 1e-5, "rope_theta": 10000,
}


@pytest.fixture
def model():
    torch.manual_seed(0)
    shapes = {"model.embed_tokens.weight": (50, 32), "model.norm.weight": (32,)}
    for layer in range(2):
        name = f"model.layers.{layer}."
        shapes |= {
            name + "input_layernorm.weight": (32,),
            name + "post_attention_layernorm.weight": (32,),
            name + "self_attn.q_proj.weight": (32, 32),
            name + "self_attn.k_proj.weight": (16, 32),
            name + "self_attn.v_proj.weight": (16, 32),
            name + "self_attn.o_proj.weight": (32, 32),
            name + "mlp.gate_proj.weight": (64, 32),
            name + "mlp.up_proj.weight": (64, 32),
            name + "mlp.down_proj.weight": (32, 64),
        }
    return SmallLlama(CONFIG, {name: torch.randn(shape) for name, shape in shapes.items()})


def test_later_tokens_change_nothing_before_them(model):
    tokens = torch.arange(12)
    changed = tokens.clone()
    changed[8:] = 40
    before, after = model(tokens), model(changed)
    assert before.shape == (12, 50)
    assert torch.allclose(before[:8], after[:8], atol=1e-4)
    assert not torch.allclose(before[8:], after[8:], atol=1e-1)


def test_attention_can_be_swapped(model):
    seen = []

    def attend(layer, q, k, v):
        seen.append((layer, *q.shape, *k.shape))
        return dense_attention(layer, q, k, v)

    tokens = torch.arange(10)
    assert torch.equal(model(tokens, attend), model(tokens))
    assert seen == [(layer, 1, 4, 10, 8, 1, 4, 10, 8) for layer in range(2)]


def test_rotation_only_depends_on_the_distance():
    torch.manual_seed(0)
    q, k = torch.randn(8), torch.randn(8)
    cos, sin = rotary_angles(30, 8, 10000)
    near, middle, far = (
        rotate(q, cos[i + 5], sin[i + 5]) @ rotate(k, cos[i], sin[i]) for i in (0, 7, 20)
    )
    assert torch.allclose(near, middle, atol=1e-4)
    assert torch.allclose(near, far, atol=1e-4)
