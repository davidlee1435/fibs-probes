"""Train an axial probe with the FIBS recipe (paper, Appendix A.3 and A.6) and save it for `load_probe`."""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from fibs_training.store import ActStore
from probe_inference.archs.axial import AxialProbe


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Rank AUROC with ties averaged."""
    _, inv, counts = torch.unique(scores.double(), return_inverse=True, return_counts=True)
    ends = counts.cumsum(0).double()
    ranks = (ends - (counts.double() - 1) / 2)[inv]
    pos = labels.bool()
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


class Muon(torch.optim.Optimizer):
    """Muon (Jordan et al., 2024): Nesterov momentum orthogonalized by 5 Newton-Schulz steps."""

    def __init__(self, params, lr: float, momentum: float = 0.95, steps: int = 5):
        super().__init__(params, {"lr": lr, "momentum": momentum, "steps": steps})

    @torch.no_grad()
    def step(self) -> None:
        """One update."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("buf", torch.zeros_like(p))
                buf.mul_(group["momentum"]).add_(p.grad)
                x = p.grad.add(buf, alpha=group["momentum"]).float()
                tall = x.size(0) > x.size(1)
                x = x.T if tall else x
                x = x / (x.norm() + 1e-7)
                for _ in range(group["steps"]):
                    s = x @ x.T
                    x = 3.4445 * x + (-4.7750 * s + 2.0315 * s @ s) @ x
                x = x.T if tall else x
                p.add_(x.to(p.dtype), alpha=-group["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


@torch.no_grad()
def normalizer(store: ActStore, rows: list[int], trim: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-layer mean and RMS norm of the centred activations over up to 512 training rows.

    `trim` leaves out tokens whose norm exceeds 10x the layer's median. DeepSeek-V4.1 has a few such tokens per
    100k ("massive activations"), and at layer 32 they alone inflate the RMS about 25-fold.
    """
    x = torch.cat([store.read(r) for r in rows])  # (tokens, layers, d)
    means, scales = [], []
    for i in range(x.size(1)):
        v = x[:, i].cuda().float()
        if trim:
            norm = v.norm(dim=-1)
            v = v[norm <= 10 * norm.median()]
        means.append(v.mean(0))
        scales.append((v - means[-1]).square().sum(-1).mean().sqrt())
    return torch.stack(means)[None, :, None, :], torch.stack(scales)[None, :, None, None]


def split(rows: list[int], lens: list[int], budget: int = 12_000) -> list[list[int]]:
    """Length-sorted pieces of a batch with at most `budget` padded tokens each (one row may exceed it)."""
    out: list[list[int]] = []
    for r in sorted(rows, key=lambda i: lens[i]):
        if out and (len(out[-1]) + 1) * lens[r] <= budget:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def logits_of(probe: AxialProbe, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Logit at each row's last window token."""
    out = probe(x, mask)[..., 0]
    return out.gather(1, mask.sum(1, keepdim=True) - 1).squeeze(1).float()


def batches(store: ActStore, chunks: list[list[int]], pool: ThreadPoolExecutor, ahead: int = 8):
    """Yield (rows, acts, mask) for each chunk, reading `ahead` chunks in the background."""
    queue: collections.deque = collections.deque()
    for c in chunks:
        queue.append((c, pool.submit(store.batch, c)))
        if len(queue) > ahead:
            rows, fut = queue.popleft()
            yield (rows, *fut.result())
    while queue:
        rows, fut = queue.popleft()
        yield (rows, *fut.result())


@torch.no_grad()
def evaluate(probe, store, idx, labels, pool) -> tuple[torch.Tensor, dict]:
    """float32 scores (as `probe_inference.score` runs) with loss and AUROC."""
    probe.eval()
    scores = torch.empty(len(store.meta["lens"]))
    for rows, x, mask in batches(store, split(idx, store.meta["lens"]), pool):
        scores[rows] = logits_of(probe, x.cuda().float(), mask.cuda()).cpu()
    s, y = scores[idx], labels[idx]
    probe.train()
    return scores, {"loss": float(F.binary_cross_entropy_with_logits(s, y)), "auroc": auroc(s, y)}


def main() -> None:
    """Train, keep the best-validation checkpoint, report test metrics once."""
    p = argparse.ArgumentParser()
    p.add_argument("--acts", required=True, help="directory with train/ val/ test/ stores")
    p.add_argument("--out", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--model-revision", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffle-labels", action="store_true", help="control: training labels permuted")
    p.add_argument("--trim-outliers", action="store_true", help="leave massive activations out of the input scale")
    a = p.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    stores = {s: ActStore(f"{a.acts}/{s}") for s in ("train", "val", "test")}
    labels = {s: torch.tensor([r["label"] for r in st.meta["rows"]]).float() for s, st in stores.items()}
    tr = stores["train"]
    n = len(tr.meta["lens"])
    if a.shuffle_labels:
        labels["train"] = labels["train"][torch.randperm(n)]
    d, layers = tr.meta["d_model"], tr.meta["layers"]
    init = {
        "d_model": d, "num_layers": len(layers), "d_proj": 256, "n_attn_heads": 4, "n_blocks": 4, "d_ff": 1024,
        "dropout": 0.0, "use_layer_embed": True, "pool_mode": "cls", "use_checkpoint": True,
        "normalize_input": "centered_unit_norm", "proj_adapter_rank": 0, "input_adapter_rank": 0,
        "sliding_window": None, "layer_keys": [str(k) for k in layers],
    }  # fmt: skip
    probe = AxialProbe(**init).cuda()
    probe.use_checkpoint = False  # fits in memory; same gradients
    mean, scale = normalizer(tr, rng.sample(range(n), min(512, n)), a.trim_outliers)
    probe.set_input_mean(mean)
    probe.set_input_scale(scale)
    print("input_scale", [round(float(s), 3) for s in scale.flatten()], flush=True)

    params = {k: v for k, v in probe.named_parameters() if v.numel()}
    matrices = {k for k, v in params.items() if v.ndim == 2 and "embed" not in k and not k.startswith("out_proj")}
    decay = [params[k] for k in params if k in matrices or k == "out_proj.weight"]
    if a.optimizer == "muon":
        assert a.weight_decay == 0, "Muon weight decay is not implemented (the selected recipe uses 0)"
        rest = [v for k, v in params.items() if k not in matrices]
        opts = [Muon([params[k] for k in matrices], lr=a.lr), torch.optim.AdamW(rest, lr=a.lr, weight_decay=0.0)]
    else:
        ids = {id(v) for v in decay}
        rest = [v for v in params.values() if id(v) not in ids]
        groups = [{"params": decay, "weight_decay": a.weight_decay}, {"params": rest, "weight_decay": 0.0}]
        opts = [torch.optim.AdamW(groups, lr=a.lr)]
    per_epoch = math.ceil(n / a.batch_size)
    total = per_epoch * a.epochs
    evals = {per_epoch * e + round(per_epoch * q / 4) for e in range(a.epochs) for q in (1, 2, 3, 4)}

    pool = ThreadPoolExecutor(8)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    step, best, since, history, running = 0, {"loss": math.inf}, 0, [], []
    t0 = time.time()
    for _epoch in range(a.epochs):
        order = list(range(n))
        rng.shuffle(order)
        steps = [split(order[i : i + a.batch_size], tr.meta["lens"]) for i in range(0, n, a.batch_size)]
        feed = batches(tr, [c for chunks in steps for c in chunks], pool)
        for chunks in steps:
            frac = min(1.0, (step + 1) / a.warmup)
            cos = 0.5 * (1 + math.cos(math.pi * max(0, step - a.warmup) / max(1, total - a.warmup)))
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = a.lr * frac * cos
            size, loss = sum(map(len, chunks)), 0.0
            for _ in chunks:  # gradients add up to those of the whole batch
                rows, x, mask = next(feed)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = logits_of(probe, x.cuda(non_blocking=True).float(), mask.cuda(non_blocking=True))
                y = labels["train"][rows].cuda()
                part = F.binary_cross_entropy_with_logits(logit, y, reduction="sum") / size
                part.backward()
                loss = loss + part.detach()
            if a.optimizer == "adamw":
                torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)
            running.append(loss)
            step += 1
            if step in evals:
                _, m = evaluate(probe, stores["val"], list(range(len(labels["val"]))), labels["val"], pool)
                m |= {"step": step, "epoch": step / per_epoch, "train_loss": float(torch.stack(running).mean())}
                running = []
                history.append(m)
                print(json.dumps(m), f"{time.time() - t0:.0f}s", flush=True)
                since += 1
                if m["loss"] < best["loss"]:
                    best, since = m, 0
                    torch.save({k: v.float().cpu() for k, v in probe.state_dict().items()}, out / "model.pt")
                if since >= 4:
                    break
        if since >= 4:
            print("early stop")
            break

    probe.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    scores, test = evaluate(probe, stores["test"], list(range(len(labels["test"]))), labels["test"], pool)
    fams = [r["family"] for r in stores["test"].meta["rows"]]
    test["family_auroc"] = {
        f: round(auroc(scores[i], labels["test"][i]), 4)
        for f in sorted(set(fams))
        if (i := torch.tensor([k for k, g in enumerate(fams) if g == f])).numel() and 0 < labels["test"][i].mean() < 1
    }
    (out / "config.json").write_text(json.dumps({"class_name": "AxialProbe", "init_args": init}, indent=2))
    meta = {
        "model": a.model_name, "model_revision": a.model_revision, "architecture": "axial", "layers": layers,
        "eval_sequence_aggregator": "last", "obfuscate_over": "last-user-and-assistant-generation",
    }  # fmt: skip
    (out / "probe_metadata.json").write_text(json.dumps(meta, indent=1))
    result = {"args": vars(a), "n_train": n, "best_val": best, "test": test, "history": history}
    (out / "training.json").write_text(json.dumps(result, indent=1))
    torch.save(scores, out / "test_scores.pt")
    print(json.dumps({"best_val": best, "test": test}, indent=1))


if __name__ == "__main__":
    main()
