"""Capture DeepSeek-V4.1 read-window activations on one GPU by streaming the checkpoint layer by layer.

The forward pass follows DeepSeek's reference `inference/model.py` (every layer runs on every token), with the
sparse kernels replaced by dense masks and the FP8/FP4 kernels by exact dequantized weights plus the same
activation fake-quantization. Every shard holds one layer, so layer k needs one 7.4 GB download.

Captured at layer k: `hc_pre(h, pre_mix)` after block k, the collapse of the 4 hyper-connection copies that block
k+1 reads (the convention the FIBS paper uses for Kimi K3's attention residuals).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from fibs_training.store import ActStore

FRACTIONS = (0.3, 0.42, 0.55, 0.67, 0.8, 0.9)
BF16 = torch.bfloat16


# ---------------------------------------------------------------- fake quantization (inference/kernel.py)
def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    m, e = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), torch.where(m == 0.5, e - 1, e))


def fq8(x: torch.Tensor) -> torch.Tensor:
    """E4M3 with one power-of-2 scale per 32 values, dequantized to bf16."""
    v = x.float().unflatten(-1, (-1, 32))
    s = _pow2_ceil(v.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448.0)
    q = (v / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return (q * s).flatten(-2).to(BF16)


def _round_fp4(v: torch.Tensor) -> torch.Tensor:
    a = v.abs()
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.round(v / step) * step


def fq4(x: torch.Tensor, block: int, e4m3_scale: bool = False) -> torch.Tensor:
    """E2M1 with a power-of-2 (indexer) or E4M3 (compressed KV) scale per block, dequantized to bf16."""
    v = x.float().unflatten(-1, (-1, block))
    amax = v.abs().amax(-1, keepdim=True)
    if e4m3_scale:
        s = (amax.clamp_min(6 * 2.0**-9) / 6.0).to(torch.float8_e4m3fn).float()
    else:
        s = _pow2_ceil(amax.clamp_min(6 * 2.0**-126) / 6.0)
    return (_round_fp4((v / s).clamp(-6, 6)) * s).flatten(-2).to(BF16)


FP4_TABLE = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=BF16)


def dequant(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """FP8 (32x32 blocks) or packed FP4 (1x32 blocks) weight to bf16. Both are exact."""
    if w.dtype == torch.int8:
        b = w.view(torch.uint8)
        w = FP4_TABLE.to(w.device)[torch.stack([b & 15, b >> 4], -1).flatten(-2).int()]
        return w.unflatten(-1, (-1, 32)).mul_(scale.to(BF16).unsqueeze(-1)).flatten(-2)
    s = scale.to(BF16).repeat_interleave(32, 0)[: w.size(0)]
    return w.to(BF16).unflatten(-1, (-1, 32)).mul_(s.unsqueeze(-1)).flatten(-2)


# ---------------------------------------------------------------- model pieces (inference/model.py)
def rms(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    """RMSNorm in fp32."""
    v = x.float()
    return (weight.float() * v * torch.rsqrt(v.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def freqs(c: SimpleNamespace, compressed: bool, n: int) -> torch.Tensor:
    """Rotary frequencies; YaRN applies to layers with compressed KV only."""
    dim, base = c.rope_head_dim, c.compress_rope_theta if compressed else c.rope_theta
    f = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if compressed:

        def corr(rot: float) -> float:
            return dim * math.log(c.original_seq_len / (rot * 2 * math.pi)) / (2 * math.log(base))

        low, high = max(math.floor(corr(c.beta_fast)), 0), min(math.ceil(corr(c.beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        f = f / c.rope_factor * ramp + f * (1 - ramp)
    f = torch.outer(torch.arange(n), f)
    return torch.polar(torch.ones_like(f), f).cuda()


def rotate(x: torch.Tensor, fc: torch.Tensor, rd: int, inverse: bool = False) -> torch.Tensor:
    """Rotate the last `rd` dims of [B, S, (H,) D]."""
    t = torch.view_as_complex(x[..., -rd:].float().unflatten(-1, (-1, 2)))
    fc = fc.conj() if inverse else fc
    fc = fc.view(1, fc.size(0), *([1] * (t.ndim - 3)), fc.size(1))
    return torch.cat([x[..., :-rd], torch.view_as_real(t * fc).flatten(-2).to(x.dtype)], -1)


def hc_mixes(x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, c: SimpleNamespace):
    """Hyper-connection pre/post/comb coefficients; comb is made doubly stochastic by Sinkhorn."""
    hc, eps = c.hc_mult, c.hc_eps
    v = x.flatten(2).float()
    m = F.linear(v, fn) * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-20)
    pre = torch.sigmoid(m[..., :hc] * scale[0] + base[:hc]) + eps
    post = 2 * torch.sigmoid(m[..., hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    comb = (m[..., 2 * hc :] * scale[2] + base[2 * hc :]).unflatten(-1, (hc, hc)).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(c.hc_sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def hc_pre(x: torch.Tensor, mix: torch.Tensor) -> torch.Tensor:
    """Collapse the copies: [B, S, hc, D] x [B, S, hc] -> [B, S, D]."""
    return torch.einsum("bshd,bsh->bsd", x.float(), mix.float()).to(x.dtype)


def hc_post(y: torch.Tensor, res: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """Expand the sublayer output and mix the residual copies: out[j] = sum_i comb[i, j] * res[i]."""
    return (post.unsqueeze(-1) * y.float().unsqueeze(-2) + torch.einsum("bsij,bsid->bsjd", comb, res.float())).to(BF16)


class Layer:
    """One block's weights on the GPU, dequantized to bf16."""

    def __init__(self, path: str, i: int, c: SimpleNamespace):
        self.i, self.c, self.w = i, c, {}
        prefix = f"layers.{i}."
        with safe_open(path, "pt", device="cuda") as f:
            names = [k for k in f.keys() if not k.endswith(".scale")]  # noqa: SIM118
            scales = {k for k in f.keys() if k.endswith(".scale")}  # noqa: SIM118
            for k in names:
                assert k.startswith(prefix), k
                w = f.get_tensor(k)
                s = k.removesuffix("weight") + "scale"
                self.w[k.removeprefix(prefix)] = dequant(w, f.get_tensor(s)) if s in scales else w
        self.ratio = c.compress_ratios[i]
        self.kv_source = i in c.kv_source_layers
        self.index_source = i in c.index_source_layers

    def lin(self, x: torch.Tensor, name: str) -> torch.Tensor:
        """Quantized linear: FP8 activation, exact bf16 weight."""
        return F.linear(fq8(x), self.w[name + ".weight"])

    def attention(self, x: torch.Tensor, st: dict) -> torch.Tensor:
        """Sliding window plus top-k compressed KV. `st` carries this batch's shared compressed KV and top-k."""
        c, w, rd = self.c, self.w, self.c.rope_head_dim
        b, n, _ = x.shape
        fc = freqs(c, self.ratio > 0, n)
        qr = rms(self.lin(x, "attn.wq_a"), w["attn.q_norm.weight"])
        q = rotate(self.lin(qr, "attn.wq_b").unflatten(-1, (c.n_heads, c.head_dim)), fc, rd)
        kv = fq8(rotate(rms(self.lin(x, "attn.wkv"), w["attn.kv_norm.weight"]), fc, rd))
        pos = torch.arange(n, device="cuda")
        mask = ((pos[:, None] >= pos) & (pos[:, None] - pos < c.window_size)).expand(b, n, n)
        if self.ratio:
            m = n // self.ratio
            if self.kv_source:
                latent = self.compress(x[:, : m * self.ratio])
                fl = fc[: m * self.ratio : self.ratio]
                if self.index_source:
                    k = rms(F.linear(latent, w["attn.indexer.wk.weight"]), w["attn.indexer.k_norm.weight"])
                    st["index_k"] = fq4(rotate(k, fl, rd), 32).cpu()
                st["ckv"] = fq4(rotate(latent, fl, rd), 16, e4m3_scale=True).cpu()
            if self.index_source:
                st["cmask"] = self.index(x, qr, fc, st, m).cpu()
            kv = torch.cat([kv, st["ckv"].cuda()], 1)
            mask = torch.cat([mask, st["cmask"].cuda()], -1)
        # The per-head sink is one extra key with score `sink` and a zero value.
        scale = c.head_dim**-0.5
        sink = (w["attn.attn_sink"].float() / scale).to(BF16).view(1, 1, -1, 1).expand(b, n, -1, 1)
        q = torch.cat([q, sink], -1).transpose(1, 2)
        k = F.pad(kv, (0, 1, 1, 0))
        k[:, 0, -1] = 1
        v = F.pad(kv, (0, 1, 1, 0))
        k, v = (t.unsqueeze(1).expand(-1, c.n_heads, -1, -1) for t in (k, v))
        mask = F.pad(mask, (1, 0), value=True).unsqueeze(1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)[..., :-1].transpose(1, 2)
        o = fq8(rotate(o, fc, rd, inverse=True).reshape(b, n, c.o_groups, -1))
        o = torch.einsum("bsgd,grd->bsgr", o, w["attn.wo_a.weight"].view(c.o_groups, c.o_lora_rank, -1))
        return self.lin(o.flatten(2), "attn.wo_b")

    def compress(self, x: torch.Tensor) -> torch.Tensor:
        """Pool `ratio` tokens into one latent (pre-RoPE)."""
        w = self.w
        if self.ratio == 1:
            y = F.linear(x, w["attn.compressor.wkv.weight"])
        else:
            v = F.linear(x.float(), w["attn.compressor.wkv.weight"].float()).unflatten(1, (-1, self.ratio))
            g = F.linear(x.float(), w["attn.compressor.wgate.weight"].float()).unflatten(1, (-1, self.ratio))
            y = (v * g.softmax(2)).sum(2).to(BF16)
        return rms(y, w["attn.compressor.norm.weight"])

    def index(self, x, qr, fc, st, m: int) -> torch.Tensor:
        """Bool [B, S, m]: the compressed positions each query attends to."""
        c, w = self.c, self.w
        b, n, _ = x.shape
        seen = torch.arange(m, device="cuda") < (torch.arange(1, n + 1, device="cuda") // self.ratio)[:, None]
        seen = seen.expand(b, n, m)
        # The candidate pre-filter keeps 2048 blocks of 8, i.e. everything at these lengths.
        assert m <= c.candidate_topk_blocks * c.candidate_block_size
        if m <= c.index_topk:
            return seen
        q = self.lin(qr, "attn.indexer.wq_b").unflatten(-1, (c.index_n_heads, c.index_head_dim))
        q = fq4(rotate(q, fc, c.rope_head_dim), 32)
        wt = F.linear(x, w["attn.indexer.weights_proj.weight"]) * (c.index_head_dim**-0.5 * c.index_n_heads**-0.5)
        score = torch.einsum("bshd,btd->bsht", q, st["index_k"].cuda()).relu_()
        score = (score * wt.unsqueeze(-1)).sum(2).masked_fill_(~seen, -torch.inf)
        top = score.topk(c.index_topk, -1, sorted=False).indices
        return torch.zeros_like(seen).scatter_(-1, top, True) & seen

    def expert(self, xq: torch.Tensor, name: str, weight: torch.Tensor | None) -> torch.Tensor:
        """SwiGLU FFN on an already-quantized input."""
        w, lim = self.w, self.c.swiglu_limit
        gate = F.linear(xq, w[name + ".w1.weight"]).float().clamp(max=lim)
        y = F.silu(gate) * F.linear(xq, w[name + ".w3.weight"]).float().clamp(-lim, lim)
        y = y if weight is None else y * weight
        return F.linear(fq8(y.to(BF16)), w[name + ".w2.weight"])

    def moe(self, x: torch.Tensor) -> torch.Tensor:
        """[N, D] -> [N, D]: 6 routed experts plus the shared one."""
        c, w = self.c, self.w
        s = F.softplus(F.linear(x.float(), w["ffn.gate.weight"].float())).sqrt()
        idx = (s + w["ffn.gate.bias"]).topk(c.n_activated_experts, -1).indices
        wt = s.gather(1, idx)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * c.route_scale
        flat, order = idx.flatten().sort(stable=True)
        tok, wt = order // c.n_activated_experts, wt.flatten()[order].unsqueeze(-1)
        xq = fq8(x)
        y = torch.zeros_like(x, dtype=torch.float32)
        lo = 0
        for e, cnt in enumerate(torch.bincount(flat, minlength=c.n_routed_experts).tolist()):
            if cnt:
                t = tok[lo : lo + cnt]
                y.index_add_(0, t, self.expert(xq[t], f"ffn.experts.{e}", wt[lo : lo + cnt]).float())
                lo += cnt
        return (y + self.expert(xq, "ffn.shared_experts", None).float()).to(BF16)

    def forward(self, h: torch.Tensor, pre: torch.Tensor, valid: torch.Tensor, st: dict):
        """One block on [B, S, hc, D]; returns the new stream and the mix the next block reads."""
        w, c = self.w, self.c
        a_pre, post, comb = hc_mixes(h, w["hc_attn_fn"], w["hc_attn_scale"], w["hc_attn_base"], c)
        x = rms(hc_pre(h, pre), w["attn_norm.weight"])
        h = hc_post(self.attention(x, st), h, post, comb)
        f_pre, post, comb = hc_mixes(h, w["hc_ffn_fn"], w["hc_ffn_scale"], w["hc_ffn_base"], c)
        x = rms(hc_pre(h, a_pre), w["ffn_norm.weight"])
        y = torch.zeros_like(x)
        y[valid] = self.moe(x[valid])
        return hc_post(y, h, post, comb), f_pre


# ---------------------------------------------------------------- engram
class EngramRows:
    """Only the hash-table rows this corpus looks up, pulled once from the 100 GB tables."""

    def __init__(self, cache: Path, fetch, c: SimpleNamespace, meta: Path, batches: list[torch.Tensor], valid: list):
        spec = importlib.util.spec_from_file_location("engram", meta / "inference/engram.py")
        mod = importlib.util.module_from_spec(spec)
        import sys

        sys.modules["engram"] = mod  # dataclasses resolves the module by name
        spec.loader.exec_module(mod)
        from transformers import PreTrainedTokenizerFast

        tok = PreTrainedTokenizerFast(tokenizer_file=str(meta / "tokenizer.json"))
        args = SimpleNamespace(**vars(c), max_batch_size=1, max_seq_len=1)
        self.hash = mod.NgramHashState(args, mod.EngramLayout.from_args(args), tok)
        self.layers = list(c.engram_layer_ids)
        self.c = c
        self.ids, self.rows, self.scales, self.w = {}, {}, {}, {}
        self.batch_ids = [self._hash(b) for b in batches]
        self.valid = valid  # n-grams that include padding are never needed
        cache.mkdir(parents=True, exist_ok=True)
        for j, layer in enumerate(self.layers):
            self._table(j, layer, cache, fetch)

    def _hash(self, ids: torch.Tensor) -> torch.Tensor:
        self.hash.cache = torch.empty(ids.shape, dtype=torch.int64)
        return self.hash(ids, 0)

    def _table(self, j: int, layer: int, cache: Path, fetch) -> None:
        need = torch.unique(
            torch.cat([b[:, :, j][v].unique() for b, v in zip(self.batch_ids, self.valid, strict=True)])
        ).numpy()
        path = cache / f"engram{layer}.npz"
        if not path.exists():
            t0 = time.time()
            shard = fetch(47 + j)
            with open(shard, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                head = json.loads(f.read(n))
            p = f"layers.{layer}.engram."
            out = {"need": need}
            for key, width in (("weight", 256), ("scale", 8)):
                info = head[f"{p}embed.{key}"]
                assert info["shape"][1] == width
                mm = np.memmap(shard, np.uint8, "r", 8 + n + info["data_offsets"][0], tuple(info["shape"]))
                parts = np.array_split(need, 64)
                with ThreadPoolExecutor(16) as pool:
                    out[key] = np.concatenate(list(pool.map(lambda q, mm=mm: mm[q], parts)))
            np.savez(path, **out)
            with safe_open(shard, "pt") as f:
                rest = {k: f.get_tensor(p + k) for k in ("q_weight", "k_weight", "wkv.weight", "wkv.scale")}
            torch.save(rest, cache / f"engram{layer}.pt")
            os.remove(shard)
            print(f"engram {layer}: {len(need)} rows in {time.time() - t0:.0f}s", flush=True)
        z = np.load(path)
        have = z["need"]
        assert np.isin(need, have, assume_unique=True).all(), f"{path} was built for another corpus; delete it"
        self.ids[layer] = torch.from_numpy(have)
        self.rows[layer], self.scales[layer] = torch.from_numpy(z["weight"]), torch.from_numpy(z["scale"])
        self.w[layer] = torch.load(cache / f"engram{layer}.pt", weights_only=True)

    def apply(self, layer: int, h: torch.Tensor, batch: int) -> torch.Tensor:
        """Write the gated n-gram value into the stream before block `layer`."""
        c, w = self.c, self.w[layer]
        ids = self.batch_ids[batch][:, :, self.layers.index(layer)]
        at = torch.searchsorted(self.ids[layer], ids.contiguous()).clamp_(max=len(self.ids[layer]) - 1)
        assert bool((self.ids[layer][at] == ids)[self.valid[batch]].all())
        v = self.rows[layer][at].cuda().view(torch.float8_e4m3fn).float().unflatten(-1, (-1, 32))
        s = self.scales[layer][at].cuda().view(torch.float8_e8m0fnu).float()
        e = (v * s.unsqueeze(-1)).flatten(-2).to(BF16).flatten(-2)
        kv = F.linear(fq8(e), dequant(w["wkv.weight"].cuda(), w["wkv.scale"].cuda()))
        key, value = kv.split([c.hc_mult * c.dim, c.dim], -1)
        key = key.float().unflatten(-1, (c.hc_mult, c.dim))
        x = h.float()
        weight = w["q_weight"].cuda().float() * w["k_weight"].cuda().float()
        norm = torch.rsqrt(x.square().mean(-1) + 1e-20) * torch.rsqrt(key.square().mean(-1) + 1e-20)
        dot = (x * weight * key).sum(-1) * norm * c.dim**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return (x + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(BF16)


# ---------------------------------------------------------------- driver
def make_batches(rows: list[dict], budget: int) -> list[list[int]]:
    """Length-sorted row indices, at most `budget` padded tokens a batch."""
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(rows[i]["ids"]) > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return [*out, cur]


@torch.inference_mode()
def main() -> None:
    """Capture every split of a `data.py` file."""
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default="deepseek-ai/DeepSeek-V4.1-Flash-1017")
    p.add_argument("--revision", default="08c8657f02291e11b6f6b63e0e16014f8e748518")
    p.add_argument("--rows", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    # Pinned blocks are rounded up to a power of two: 13107 tokens * 4 copies * 5120 * 2 bytes just fits 512 MiB.
    p.add_argument("--batch-tokens", type=int, default=13107)
    p.add_argument("--pass-tokens", type=int, default=1_400_000)
    p.add_argument("--engram-only", action="store_true", help="extract the n-gram rows for --rows and stop")
    p.add_argument("--check-rows", type=int, default=0, help="only run N val rows through all 40 layers; report NLL")
    a = p.parse_args()
    from huggingface_hub import hf_hub_download

    meta, work = Path(a.meta), Path(a.work)
    c = SimpleNamespace(**json.loads((meta / "inference/config.json").read_text()))
    layers = [round(f * c.n_layers) for f in FRACTIONS]

    def fetch(n: int) -> str:
        name = f"model-{n:05d}-of-00048.safetensors"
        for attempt in range(5):
            try:
                return hf_hub_download(a.repo, name, revision=a.revision, local_dir=work / "shards")
            except Exception as e:  # noqa: BLE001
                print(f"retry {name}: {e!r}", flush=True)
                time.sleep(10 * (attempt + 1))
        raise RuntimeError(name)

    data = torch.load(a.rows, weights_only=False)["splits"]
    if a.check_rows:
        data = {"val": data["val"][: a.check_rows]}
    rows, home = [], []
    for split, rs in data.items():
        for j, r in enumerate(rs):
            rows.append(r)
            home.append((split, j))
    dry = a.check_rows or a.engram_only
    last = c.n_layers if a.check_rows else max(layers) + 1
    stores = {} if dry else {s: ActStore(f"{a.out}/{s}", rs, layers, c.dim) for s, rs in data.items()}
    batches = make_batches(rows, a.batch_tokens)
    ids, valids = [], []
    for b in batches:
        n = len(rows[b[-1]]["ids"])
        valids.append(torch.arange(n) < torch.tensor([len(rows[i]["ids"]) for i in b])[:, None])
        ids.append(torch.tensor([rows[i]["ids"] + [2] * (n - len(rows[i]["ids"])) for i in b]))
    total = sum(t.numel() for t in ids)
    print(f"{len(rows)} rows, {len(batches)} batches, {total} padded tokens, layers {layers}", flush=True)
    engram = EngramRows(work / f"engram-{Path(a.rows).stem}", fetch, c, meta, ids, valids)
    if a.engram_only:
        return
    with safe_open(fetch(2), "pt") as f:
        embed = f.get_tensor("embed.weight").cuda()

    # Interleave batches over passes so that each pass holds a mix of lengths.
    n_pass = math.ceil(total / a.pass_tokens)
    for ps in range(n_pass):
        t0 = time.time()
        mine = list(range(ps, len(batches), n_pass))
        h, pre, state = {}, {}, {b: {} for b in mine}
        for b in mine:
            x = F.embedding(ids[b].cuda(), embed)
            h[b] = x.unsqueeze(2).repeat(1, 1, c.hc_mult, 1).cpu().pin_memory()
            pre[b] = torch.zeros(*ids[b].shape, c.hc_mult)
            pre[b][..., 0] = 1.0
        with ThreadPoolExecutor(2) as dl:
            pending = {i: dl.submit(fetch, i + 3) for i in range(min(2, last))}
            for i in range(last):
                t1 = time.time()
                path = pending.pop(i).result()
                if i + 2 < last:
                    pending[i + 2] = dl.submit(fetch, i + 5)
                layer = Layer(path, i, c)
                t2 = time.time()
                for b in mine:
                    x = h[b].cuda(non_blocking=True)
                    if i in c.engram_layer_ids:
                        x = engram.apply(i, x, b)
                    valid = valids[b].cuda()
                    x, mix = layer.forward(x, pre[b].cuda(), valid, state[b])
                    h[b].copy_(x)
                    pre[b] = mix.cpu()
                    if i in layers and not a.check_rows:
                        y = hc_pre(x, mix)
                        assert bool(torch.isfinite(y[valid]).all()), (i, b)
                        y = y.cpu()
                        for k, r in enumerate(batches[b]):
                            split, j = home[r]
                            n = len(rows[r]["ids"])
                            stores[split].write(j, layers.index(i), y[k, rows[r]["window_start"] : n])
                del layer
                os.remove(path)
                torch.cuda.empty_cache()
                dt = (t2 - t1, time.time() - t2)
                print(f"pass {ps + 1}/{n_pass} layer {i}: load {dt[0]:.0f}s run {dt[1]:.0f}s", flush=True)
        if a.check_rows:
            report_nll(fetch(43), h, pre, ids, rows, batches, meta, work / f"check-{Path(a.rows).stem}.pt")
        print(f"pass {ps + 1}/{n_pass} done in {time.time() - t0:.0f}s", flush=True)
    for s in stores.values():
        s.mm.flush()


def report_nll(path: str, h, pre, ids, rows, batches, meta: Path, out: Path) -> None:
    """Next-token NLL on real transcripts: the end-to-end check that the forward pass is right."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(meta / "tokenizer.json"))
    with safe_open(path, "pt", device="cuda") as f:
        head, norm = f.get_tensor("head.weight"), f.get_tensor("norm.weight")
    nll, top1, n_all, chars = 0.0, 0, 0, 0
    per_token = {}
    shown = 0
    for b in h:
        x = rms(hc_pre(h[b].cuda(), pre[b].cuda()), norm)
        for k, r in enumerate(batches[b]):
            n = len(rows[r]["ids"])
            logits = F.linear(x[k, : n - 1].float(), head.float())
            tgt = ids[b][k, 1:n].cuda()
            loss = F.cross_entropy(logits, tgt, reduction="none")
            per_token[rows[r]["uid"]] = loss.cpu()
            nll += float(loss.sum())
            pred = logits.argmax(-1)
            top1 += int((pred == tgt).sum())
            n_all += n - 1
            chars += len(tok.decode(rows[r]["ids"][1:], skip_special_tokens=True))
            if shown < 3:
                shown += 1
                print("TARGET", repr(tok.decode(tgt[-40:].tolist(), skip_special_tokens=False)))
                print("TOP-1 ", repr(tok.decode(pred[-40:].tolist(), skip_special_tokens=False)))
    torch.save(per_token, out)
    rate = f"{nll / n_all:.3f} nats/token, {nll / chars:.4f} nats/char"
    print(f"NLL {rate}, top-1 accuracy {top1 / n_all:.3f} over {n_all} tokens", flush=True)


if __name__ == "__main__":
    main()
