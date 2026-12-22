"""Score a saved axial probe on a stored split, through `probe_inference`'s own loader."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import torch

from fibs_training.store import ActStore
from fibs_training.train import evaluate
from probe_inference import load_probe, load_probe_from_hub


def main() -> None:
    """Print loss and AUROC."""
    p = argparse.ArgumentParser()
    p.add_argument("--probe", required=True, help="probe directory, or hub:<model>/axial for a published one")
    p.add_argument("--acts", required=True, help="one split's store")
    a = p.parse_args()
    hub = a.probe.startswith("hub:")
    probe = load_probe_from_hub(a.probe[4:]) if hub else load_probe(a.probe)
    store = ActStore(a.acts)
    assert list(probe.layers) == store.meta["layers"], (probe.layers, store.meta["layers"])
    print("input_scale", [round(float(s), 3) for s in probe.module.input_scale.flatten()])
    labels = torch.tensor([r["label"] for r in store.meta["rows"]]).float()
    _, m = evaluate(probe.module.cuda(), store, list(range(len(labels))), labels, ThreadPoolExecutor(8))
    print(json.dumps({"probe": a.probe, "rows": len(labels), **m}))


if __name__ == "__main__":
    main()
