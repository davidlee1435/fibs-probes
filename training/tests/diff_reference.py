"""Differential test (GPU): our V4.1 block against DeepSeek's reference `inference/model.py`.

Usage: python diff_reference.py META_DIR. Uses a small random bf16 model, so weight/activation quantization is off
on both sides (it has its own unit tests) and DeepSeek's compiled kernels are replaced by literal torch versions.
"""

import sys
import types

import torch

meta = sys.argv[1]
sys.path.insert(0, f"{meta}/inference")
k = types.ModuleType("kernel")


def _same(x, *_a, **_k):
    return x


def sparse_attn(q, kv, sink, idxs, scale):
    """Per-query gather over the listed positions, -1 skipped, plus the sink in the denominator."""
    b, m, h, _ = q.shape
    ok = idxs >= 0
    g = kv[torch.arange(b)[:, None, None], idxs.clamp_min(0).long()]  # b m t d
    s = torch.einsum("bmhd,bmtd->bmht", q.float(), g.float()) * scale
    s = s.masked_fill(~ok[:, :, None], -torch.inf)
    p = torch.cat([s, sink.float().view(1, 1, h, 1).expand(b, m, h, 1)], -1).softmax(-1)[..., :-1]
    return torch.einsum("bmht,bmtd->bmhd", p, g.float()).to(q.dtype)


def hc_split_sinkhorn(mixes, scale, base, hc=4, iters=20, eps=1e-6):
    """Transcribed from the kernel, loop by loop."""
    pre = torch.sigmoid(mixes[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = mixes.new_empty(*mixes.shape[:-1], hc, hc)
    for i in range(hc):
        for j in range(hc):
            n = i * hc + j + hc * 2
            comb[..., i, j] = mixes[..., n] * scale[2] + base[n]
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


k.act_quant = k.fp4_act_quant = _same
k.fp4_gemm = k.fp8_gemm = None
k.sparse_attn, k.hc_split_sinkhorn = sparse_attn, hc_split_sinkhorn
sys.modules["kernel"] = k
import model as ref  # noqa: E402
from fibs_training import capture_dsv41 as ours  # noqa: E402

ours.fq8 = _same
ours.fq4 = _same
torch.manual_seed(0)
torch.set_default_device("cuda")
torch.set_default_dtype(torch.bfloat16)
args = ref.ModelArgs(
    max_batch_size=2, max_seq_len=512, dtype="bf16", expert_dtype=None, dim=256, moe_inter_dim=128, n_layers=8,
    n_mtp_layers=0, n_heads=8, n_routed_experts=8, n_activated_experts=3, route_scale=1.5, swiglu_limit=10.0,
    q_lora_rank=64, head_dim=64, rope_head_dim=32, o_groups=4, o_lora_rank=32, window_size=16,
    compress_ratios=(0, 2, 2, 2, 1, 1, 1, 1), kv_source_layers=(1, 4), index_source_layers=(1, 3, 4, 6),
    compress_rope_theta=160000, original_seq_len=65536, rope_factor=16, index_n_heads=4, index_head_dim=32,
    index_topk=24, candidate_source_layer=4, candidate_topk_blocks=2048, candidate_block_size=8,
)  # fmt: skip
m = ref.Transformer(args)
for p in m.parameters():
    p.data.normal_(0, 0.5 if p.ndim < 2 else p.shape[-1] ** -0.5)
for name, p in m.named_parameters():
    if "norm" in name:
        p.data.fill_(1).add_(torch.randn_like(p) * 0.1)

b, n = 2, 200
h1 = torch.randn(b, n, args.hc_mult, args.dim)
h2, pre1 = h1.clone(), ref.make_identity_pre_mix(h1, args.hc_mult)
pre2, st = pre1.clone(), {}
valid = torch.ones(b, n, dtype=torch.bool)
worst = 0.0
with torch.inference_mode():
    for i, block in enumerate(m.layers):
        layer = object.__new__(ours.Layer)
        layer.i, layer.c, layer.w = i, args, dict(block.named_parameters())
        layer.ratio = args.compress_ratios[i]
        layer.kv_source, layer.index_source = i in args.kv_source_layers, i in args.index_source_layers
        x = ref.make_identity_pre_mix(h1, args.hc_mult)  # noqa: F841
        a1 = block.attn(block.attn_norm(block.hc_pre(h1, pre1)), 0)
        a2 = layer.attention(ours.rms(ours.hc_pre(h2, pre2), layer.w["attn_norm.weight"]), dict(st))
        r1, q1 = block(h1, 0, pre1, None)
        r2, q2 = layer.forward(h2, pre2, valid, st)

        def rel(u, v):
            """Relative L2 error."""
            return float((u.float() - v.float()).norm() / u.float().norm())

        e = rel(a1, a2), rel(r1, r2), rel(q1, q2)
        worst = max(worst, *e)
        print(f"layer {i} ratio {layer.ratio}: attention {e[0]:.4f} block {e[1]:.4f} mix {e[2]:.4f}")
        h1, pre1 = r1, q1
        h2, pre2 = r1.clone(), q1.clone()  # isolate each layer's own error
print("worst", worst)
assert worst < 0.03
