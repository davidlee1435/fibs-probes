"""Incremental axial probe: scores new tokens without re-reading the window."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from probe_inference import TrainedProbe
from probe_inference.archs.axial import apply_rotary_emb

State = tuple[int, tuple[tuple[torch.Tensor, torch.Tensor], ...]]


class StreamingAxial:
    """KV-cached forward of an axial probe.

    A state is immutable: `step` returns a new one, so a caller can score a hypothetical token and
    keep the old state.
    """

    def __init__(self, trained: TrainedProbe):
        if trained.arch != "axial" or trained.module.sliding_window is not None:
            raise ValueError("StreamingAxial needs an axial probe without a sliding window.")
        self.layers = trained.layers
        self.probe = trained.module
        if self.probe.input_adapter_rank or self.probe.proj_adapter_rank:
            raise ValueError("Adapter ranks are not supported.")

    @property
    def device(self) -> torch.device:
        """Device the probe runs on."""
        return self.probe.input_scale.device

    @torch.inference_mode()
    def step(self, acts: torch.Tensor, state: State | None = None) -> tuple[torch.Tensor, State]:
        """Score `t` more window tokens.

        Args:
            acts: `(layers, t, d_model)` activations, in `self.layers` order.
            state: State after the preceding window tokens; None at the window's first token.

        Returns:
            `(t,)` logits, each what the probe says if the window ended at that token, and the new state.
        """
        p = self.probe
        start, cache = state if state is not None else (0, (None,) * len(p.blocks))
        x = p._maybe_standardize(acts[None].float().to(self.device))
        x = p.down_proj(x)
        t = x.shape[2]
        x = torch.cat([x, p.cls_token.expand(1, 1, t, -1)], dim=1)
        x = x + p.layer_embed.weight[None, :, None]
        new = []
        for block, kv in zip(p.blocks, cache, strict=True):
            x, kv = _block(block, x[0], kv, start)
            x = x[None]
            new.append(kv)
        logits = p.out_proj(p.final_norm(x[0, -1]))[:, 0]
        return 10.0 * torch.tanh(logits / 10.0), (start + t, tuple(new))


def _block(b, x: torch.Tensor, kv, start: int):
    """One axial block on `(layers, t, d)`; token attention reads the cached keys and values first."""
    n, t, d = x.shape
    h, hd = b.nhead, b.head_dim
    q, k, v = b.token_qkv(b.token_norm(x)).reshape(n, t, 3, h, hd).unbind(2)
    cos, sin = b.token_rope(start + t, x.device, x.dtype)
    cos, sin = cos[start:, None], sin[start:, None]
    q = apply_rotary_emb(b.token_q_norm(q), cos, sin).transpose(1, 2)
    k = apply_rotary_emb(b.token_k_norm(k), cos, sin).transpose(1, 2)
    v = v.transpose(1, 2)
    if kv is not None:
        k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
    mask = torch.ones(t, start + t, dtype=torch.bool, device=x.device).tril(start)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    x = x + b.token_out(out.transpose(1, 2).reshape(n, t, d))
    x = x + b.token_ff(b.token_ff_norm(x))

    y = x.transpose(0, 1)
    ql, kl, vl = b.layer_qkv(b.layer_norm(y)).reshape(t, n, 3, h, hd).permute(2, 0, 3, 1, 4).unbind(0)
    out = F.scaled_dot_product_attention(b.layer_q_norm(ql), b.layer_k_norm(kl), vl)
    y = y + b.layer_out(out.transpose(1, 2).reshape(t, n, d))
    y = y + b.layer_ff(b.layer_ff_norm(y))
    return y.transpose(0, 1), (k, v)
