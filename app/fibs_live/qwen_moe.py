"""Qwen3.5 MoE from a GPTQ 4-bit checkpoint: experts stay packed on the GPU and are unpacked when used."""

from __future__ import annotations

import glob
import re

import torch
from torch import nn

GROUP = 128
PROJS = ("gate_proj", "up_proj", "down_proj")
_EXPERT = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(\w+)\.(\w+)")


def repack(q: torch.Tensor) -> torch.Tensor:
    """GPTQ's `(in / 8, out)` int32 words as `(in / 2, out)` bytes, even input rows in the low half."""
    return q[..., None].contiguous().view(torch.uint8).transpose(1, 2).reshape(-1, q.shape[1])


def unpack(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Transposed weights `(n, in, out)` in bf16 from symmetric 4-bit values.

    Args:
        q: `(n, in / 2, out)` bytes from `repack`.
        scales: `(n, in / 128, out)` step sizes.
    """
    n, half, out = q.shape
    v = torch.stack([q & 15, q >> 4], dim=2).view(torch.int8).sub_(8).view(n, scales.shape[1], GROUP, out)
    return v.to(scales.dtype).mul_(scales[:, :, None]).view(n, half * 2, out).to(torch.bfloat16)


#: One fused kernel, about 8 times faster on an A100. It compiles once per input size, hence COMPILED_SIZES.
_unpack_compiled = torch.compile(unpack, dynamic=False)
CHUNK = 16
COMPILED_SIZES = (8, CHUNK)


class Int4Experts(nn.Module):
    """Drop-in for transformers' `Qwen3_5MoeExperts`."""

    def __init__(self, n_experts: int, d: int, d_ff: int, act, device: str):
        super().__init__()
        self.act = act
        for name, (i, o) in zip(PROJS, ((d, d_ff), (d, d_ff), (d_ff, d)), strict=True):
            self.register_buffer(f"{name}_q", torch.empty(n_experts, i // 2, o, dtype=torch.uint8, device=device))
            self.register_buffer(f"{name}_s", torch.empty(n_experts, i // GROUP, o, dtype=torch.float16, device=device))

    def weights(self, idx: torch.Tensor) -> list[torch.Tensor]:
        """Unpacked, transposed gate, up and down weights of some experts."""
        f = _unpack_compiled if idx.is_cuda and len(idx) in COMPILED_SIZES else unpack
        return [f(getattr(self, f"{p}_q")[idx], getattr(self, f"{p}_s")[idx]) for p in PROJS]

    def forward(self, x: torch.Tensor, index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Weighted sum of each token's selected experts; `x` is `(tokens, d)`."""
        if len(x) <= 2:  # generation: one batched product instead of a loop over experts
            g, u, d = self.weights(index.flatten())
            h = x.repeat_interleave(index.shape[1], 0)[:, None]
            y = torch.bmm(self.act(torch.bmm(h, g)) * torch.bmm(h, u), d)
            return (y.view(*index.shape, -1) * weight[..., None]).sum(1)
        out = torch.zeros_like(x)
        for chunk in index.unique().split(CHUNK):
            for e, g, u, d in zip(chunk.tolist(), *self.weights(chunk), strict=True):
                tok, slot = (index == e).nonzero(as_tuple=True)
                h = x[tok]
                out.index_add_(0, tok, (self.act(h @ g) * (h @ u)) @ d * weight[tok, slot, None])
        return out


def load_int4(repo: str, revision: str, device: str):
    """The text model of a GPTQ Qwen3.5 MoE checkpoint. The vision tower and draft layer are not loaded."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.activations import ACT2FN
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m

    config = AutoConfig.from_pretrained(repo, revision=revision)
    quant = config.quantization_config
    quant = quant if isinstance(quant, dict) else quant.to_dict()
    if (quant["quant_method"], quant["bits"], quant["group_size"], quant["sym"]) != ("gptq", 4, GROUP, True):
        raise ValueError(f"Unsupported quantization: {quant}")
    if quant["desc_act"]:
        raise ValueError("Checkpoints with reordered activations (desc_act) are not supported.")
    text = config.text_config
    text._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = m.Qwen3_5MoeForCausalLM(text).to(torch.bfloat16)
    model.model.rotary_emb = m.Qwen3_5MoeTextRotaryEmbedding(text).to(device)
    for layer in model.model.layers:
        layer.mlp.experts = Int4Experts(
            text.num_experts, text.hidden_size, text.moe_intermediate_size, ACT2FN[text.hidden_act], device
        )
    loaded, slots = 0, {name: p for name, p in model.named_parameters()}
    folder = snapshot_download(repo, revision=revision, allow_patterns=["*.safetensors"])
    for path in sorted(glob.glob(folder + "/*.safetensors")):
        with safe_open(path, "pt", device=device) as f:
            for key in f.keys():
                if key.startswith(("mtp.", "model.visual.")):
                    continue
                name = key.replace("model.language_model.", "model.")
                if hit := _EXPERT.fullmatch(name):
                    layer, expert, proj, kind = hit.groups()
                    if kind in ("qweight", "scales"):
                        target = getattr(model.model.layers[int(layer)].mlp.experts, f"{proj}_{kind[0]}")
                        value = f.get_tensor(key)
                        target[int(expert)].copy_(repack(value) if kind == "qweight" else value)
                        loaded += 1
                    elif kind == "qzeros" and int(expert) == 0:
                        if not bool((f.get_tensor(key) == -0x77777778).all()):  # eight 4-bit eights
                            raise ValueError(f"{key}: the zero point is not 8.")
                    continue
                slot = slots.pop(name)
                parent, _, leaf = name.rpartition(".")
                # As transformers does, keep the few tensors stored in float32 at the model's dtype.
                value = f.get_tensor(key).to(torch.bfloat16)
                if value.shape != slot.shape:
                    raise ValueError(f"{name}: checkpoint has {tuple(value.shape)}, model wants {tuple(slot.shape)}.")
                setattr(model.get_submodule(parent), leaf, nn.Parameter(value, requires_grad=False))
    want = len(model.model.layers) * text.num_experts * len(PROJS) * 2
    unset = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if slots or unset or loaded != want:
        raise ValueError(f"Incomplete checkpoint: {loaded}/{want} expert tensors, missing {[*slots, *unset][:5]}.")
    return model
