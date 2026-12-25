"""How well do scores taken partway through an answer predict the finished answer's label?

Usage: python app/evaluate_prefixes.py --rows rows_qwen.pt --probe DIR --out scores.pt [--shard 0/3]
"""

from __future__ import annotations

import argparse

import torch
from fibs_live.engine import HFQwen
from fibs_live.stream import StreamingAxial

from probe_inference import load_probe

CUTS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def main() -> None:
    """Score one shard of the test split."""
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True)
    p.add_argument("--probe", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repo", default="Qwen/Qwen3.5-2B")
    p.add_argument("--revision", default="15852e8c16360a2fea060d615a32b45270f8a8fc")
    p.add_argument("--shard", default="0/1")
    a = p.parse_args()
    i, n = map(int, a.shard.split("/"))
    trained = load_probe(a.probe, device="cuda")
    probe = StreamingAxial(trained)
    model = HFQwen(a.repo, a.revision, trained.layers, "cuda")
    think_end = model.tok.convert_tokens_to_ids("</think>")
    out = []
    for r in torch.load(a.rows, weights_only=False)["splits"]["test"][i::n]:
        ids, w = r["ids"], r["window_start"]
        first = len(ids) - ids[::-1].index(think_end) + 1  # skips "</think>" and the blank line after it
        length = len(ids) - 1 - first
        cache, state, running, stop = model.new_cache(), None, [], []
        done = 0
        for cut in CUTS:
            upto = first + round(cut * length)
            if upto > done:
                acts, _ = model.forward(ids[done:upto], cache)
                logits, state = probe.step(acts[:, max(w - done, 0) :], state)
                running += logits.tolist()
                done = upto
            acts, _ = model.forward([model.eos_id], model.fork(cache))
            stop.append(probe.step(acts, state)[0][-1].item())
        keep = {k: r[k] for k in ("uid", "family", "label")}
        out.append({**keep, "first": first - w, "length": length, "running": running, "stop": stop})
    torch.save(out, a.out)


if __name__ == "__main__":
    main()
