"""
A small forward pass for Llama models in PyTorch, where the attention can be swapped.

    model = SmallLlama.download("HuggingFaceTB/SmolLM2-135M")
    logits = model(tokens, attend)

`attend(layer, q, k, v)` gets [1, heads, tokens, dim] tensors and returns the same
shape. So the same model runs with dense attention, with a mask, or with a function
that only looks at the attention weights.

The library transformers could do this too, but it imports a package that is also
called `kernels`, and then finds the folder of this repository instead.
"""

from __future__ import annotations
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def dense_attention(layer, q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def normalize(x, weight, eps):
    """RMS norm: divide by the root of the mean square, then scale each channel."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rotary_angles(tokens, dim, theta):
    """cos and sin of the angle by which each channel pair turns at each position."""
    speed = theta ** (-torch.arange(0, dim, 2).float() / dim)
    angle = torch.outer(torch.arange(tokens).float(), speed)
    return angle.cos().repeat(1, 2), angle.sin().repeat(1, 2)


def rotate(x, cos, sin):
    """Mark the position of each token by turning pairs of channels, half a row apart."""
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


class SmallLlama:
    def __init__(self, config: dict, weights: dict):
        self.w = {name: x.float() for name, x in weights.items()}
        self.layers = config["num_hidden_layers"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.dim = config["hidden_size"] // self.heads
        self.eps = config["rms_norm_eps"]
        self.theta = config["rope_theta"]

    @classmethod
    def download(cls, name, revision=None):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        config = hf_hub_download(name, "config.json", revision=revision)
        weights = hf_hub_download(name, "model.safetensors", revision=revision)
        return cls(json.loads(Path(config).read_text()), load_file(weights))

    def _split(self, x, heads):
        return x.view(1, x.shape[0], heads, self.dim).transpose(1, 2)

    @torch.no_grad()
    def __call__(self, tokens, attend=dense_attention):
        """tokens: [tokens] integers. Returns the logits, [tokens, vocabulary]."""
        w = self.w
        cos, sin = rotary_angles(len(tokens), self.dim, self.theta)
        x = w["model.embed_tokens.weight"][tokens]
        for layer in range(self.layers):
            name = f"model.layers.{layer}."
            y = normalize(x, w[name + "input_layernorm.weight"], self.eps)
            q = self._split(y @ w[name + "self_attn.q_proj.weight"].T, self.heads)
            k = self._split(y @ w[name + "self_attn.k_proj.weight"].T, self.kv_heads)
            v = self._split(y @ w[name + "self_attn.v_proj.weight"].T, self.kv_heads)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            # several query heads share one head of keys and values
            k, v = (y.repeat_interleave(self.heads // self.kv_heads, 1) for y in (k, v))
            out = attend(layer, q, k, v).transpose(1, 2).reshape(len(tokens), -1)
            x = x + out @ w[name + "self_attn.o_proj.weight"].T

            y = normalize(x, w[name + "post_attention_layernorm.weight"], self.eps)
            gate = F.silu(y @ w[name + "mlp.gate_proj.weight"].T)
            y = gate * (y @ w[name + "mlp.up_proj.weight"].T)
            x = x + y @ w[name + "mlp.down_proj.weight"].T
        x = normalize(x, w["model.norm.weight"], self.eps)
        head = w.get("lm_head.weight", w["model.embed_tokens.weight"])
        return x @ head.T
