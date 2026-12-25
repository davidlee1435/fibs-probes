"""Probe scores from a 4-bit model against the original bf16 model, on the same labelled transcripts.

Usage: python app/check_quantized.py --which int4|bf16 --rows rows_qwen.pt --out scores.pt

The bf16 model does not fit on one GPU, so it runs one layer at a time with transformers' own layers.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from fibs_live.stream import StreamingAxial

from probe_inference import load_probe_from_hub

CUTS = (0.25, 0.5, 0.75)
REPOS = {
    "int4": ("Qwen/Qwen3.5-122B-A10B-GPTQ-Int4", "30cd92cba9707a9aba09d1e490ed4b66b78e9606"),
    "bf16": ("Qwen/Qwen3.5-122B-A10B", "dc4d348443bc740c68e2d77492492c11606384d5"),
}


def build(path: str, think_end: int, limit: int | None) -> list[dict]:
    """Every test transcript, plus a third of them cut short and closed with an end-of-turn token."""
    out = []
    for n, r in enumerate(torch.load(path, weights_only=False)["splits"]["test"][:limit]):
        ids = r["ids"]
        first = len(ids) - ids[::-1].index(think_end) + 1
        length = len(ids) - 1 - first
        keep = {k: r[k] for k in ("uid", "family", "label", "window_start")} | {"length": length}
        out.append(keep | {"cut": 1.0, "ids": ids})
        if n % 3 == 0 and length >= 20:
            out += [keep | {"cut": c, "ids": ids[: first + round(c * length)] + ids[-1:]} for c in CUTS]
    return out


def batches(rows: list[dict], budget: int) -> list[list[int]]:
    """Length-sorted, right-padded batches. Every layer is causal, so right padding changes nothing."""
    out: list[list[int]] = [[]]
    for i in sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"])):
        if out[-1] and len(rows[i]["ids"]) * (len(out[-1]) + 1) > budget:
            out.append([])
        out[-1].append(i)
    return out


def pad(rows: list[dict], b: list[int]) -> torch.Tensor:
    """Token ids of one batch."""
    n = max(len(rows[i]["ids"]) for i in b)
    return torch.tensor([rows[i]["ids"] + [0] * (n - len(rows[i]["ids"])) for i in b], device="cuda")


def run_int4(repo, rev, layers, rows, todo, emit):
    """Whole batches through the app's own 4-bit model."""
    from fibs_live.engine import HFQwen

    b4 = HFQwen(repo, rev, layers, "cuda")
    for b in todo:
        b4.model.model(input_ids=pad(rows, b), use_cache=False)
        for k in layers:
            emit(b, k, b4._got[k])
        b4._got.clear()


def run_bf16(repo, rev, layers, rows, todo, emit):
    """One decoder layer at a time over all batches."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as m

    folder = Path(snapshot_download(repo, revision=rev, allow_patterns=["*.safetensors*"]))
    where = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    text = AutoConfig.from_pretrained(repo, revision=rev).text_config
    text._attn_implementation = "sdpa"

    def read(prefix: str) -> dict[str, torch.Tensor]:
        names = [n for n in where if n.startswith(prefix)]
        out = {}
        for file in sorted({where[n] for n in names}):
            with safe_open(folder / file, "pt", device="cuda") as f:
                out |= {n[len(prefix) :]: f.get_tensor(n).to(torch.bfloat16) for n in names if where[n] == file}
        return out

    embed = read("model.language_model.embed_tokens.")["weight"]
    hidden = [embed[pad(rows, b)] for b in todo]
    del embed
    rotary = m.Qwen3_5MoeTextRotaryEmbedding(text).cuda()
    for k in range(max(layers) + 1):
        w = read(f"model.language_model.layers.{k}.")
        split = re.compile(r"mlp\.experts\.(\d+)\.(\w+)\.weight")
        if any(split.fullmatch(n) for n in w):
            g, u, d = (
                torch.stack([w.pop(f"mlp.experts.{e}.{p}.weight") for e in range(text.num_experts)])
                for p in ("gate_proj", "up_proj", "down_proj")
            )
            w |= {"mlp.experts.gate_up_proj": torch.cat([g, u], 1), "mlp.experts.down_proj": d}
            del g, u, d
        with torch.device("meta"):
            layer = m.Qwen3_5MoeDecoderLayer(text, k)
        layer.load_state_dict(w, assign=True, strict=True)
        del w
        for j, b in enumerate(todo):
            pos = torch.arange(hidden[j].shape[1], device="cuda")[None]
            out = layer(hidden[j], position_embeddings=rotary(hidden[j], pos), attention_mask=None)
            hidden[j] = out[0] if isinstance(out, tuple) else out
            if k in layers:
                emit(b, k, hidden[j])
        del layer
        torch.cuda.empty_cache()
        print("layer", k, round(torch.cuda.max_memory_allocated() / 2**30, 1), "GiB peak", flush=True)


@torch.inference_mode()
def main() -> None:
    """Score all rows with one version of the model."""
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=REPOS, required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-tokens", type=int, default=8192)
    a = p.parse_args()
    repo, rev = REPOS[a.which]
    trained = load_probe_from_hub("qwen3.5-122b-a10b/axial", device="cuda")
    think_end = AutoTokenizer.from_pretrained(repo, revision=rev).convert_tokens_to_ids("</think>")
    rows = build(a.rows, think_end, a.limit)
    todo = batches(rows, a.batch_tokens)
    print(len(rows), "sequences,", sum(len(r["ids"]) for r in rows), "tokens,", len(todo), "batches", flush=True)
    acts: dict[int, dict[int, torch.Tensor]] = {i: {} for i in range(len(rows))}

    def emit(b, k, h):
        for j, i in enumerate(b):
            acts[i][k] = h[j, rows[i]["window_start"] : len(rows[i]["ids"])].cpu()

    t0 = time.time()
    (run_int4 if a.which == "int4" else run_bf16)(repo, rev, trained.layers, rows, todo, emit)
    probe = StreamingAxial(trained)
    for i, r in enumerate(rows):
        r["score"] = probe.step(torch.stack([acts[i][k] for k in trained.layers]))[0][-1].item()
        del r["ids"]
    torch.save(rows, a.out)
    print(a.which, "done in", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
