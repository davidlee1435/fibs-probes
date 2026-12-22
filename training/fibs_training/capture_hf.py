"""Capture read-window activations from a Hugging Face causal LM that fits on one GPU."""

from __future__ import annotations

import argparse
import time

import torch

from fibs_training.capture_dsv41 import FRACTIONS, make_batches
from fibs_training.store import ActStore


@torch.inference_mode()
def main() -> None:
    """Capture every split of a `data.py` file with hooks on the decoder blocks."""
    from transformers import AutoModelForCausalLM

    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-tokens", type=int, default=65536)
    a = p.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.repo, revision=a.revision, dtype=torch.bfloat16).cuda().eval()
    blocks = model.model.layers
    layers = [round(f * len(blocks)) for f in FRACTIONS]
    got: dict[int, torch.Tensor] = {}
    for k in layers:
        blocks[k].register_forward_hook(lambda _m, _i, o, k=k: got.__setitem__(k, o[0] if isinstance(o, tuple) else o))
    print(type(model).__name__, len(blocks), "blocks, layers", layers, flush=True)
    t0 = time.time()
    for split, rows in torch.load(a.rows, weights_only=False)["splits"].items():
        store = ActStore(f"{a.out}/{split}", rows, layers, model.config.get_text_config().hidden_size)
        for b in make_batches(rows, a.batch_tokens):
            n = len(rows[b[-1]]["ids"])
            ids = torch.tensor([rows[i]["ids"] + [0] * (n - len(rows[i]["ids"])) for i in b]).cuda()
            mask = torch.tensor([[1] * len(rows[i]["ids"]) + [0] * (n - len(rows[i]["ids"])) for i in b]).cuda()
            model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            for pos, k in enumerate(layers):
                y = got[k].to(torch.bfloat16).cpu()
                for j, i in enumerate(b):
                    store.write(i, pos, y[j, rows[i]["window_start"] : len(rows[i]["ids"])])
        store.mm.flush()
        print(f"{split}: {len(rows)} rows, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
