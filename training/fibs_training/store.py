"""Flat on-disk store of read-window activations: bf16 bits, (window tokens, layers, d_model)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import torch


class ActStore:
    """Random-access windows. Offsets are fixed up front, so batches can be written in any order."""

    def __init__(self, path: str, rows: list[dict] | None = None, layers: list[int] | None = None, d_model: int = 0):
        self.dir = Path(path)
        if rows is not None:
            self.dir.mkdir(parents=True)
            lens = [len(r["ids"]) - r["window_start"] for r in rows]
            keys = ("uid", "family", "source", "quadrant", "label", "group")
            meta = {"layers": layers, "d_model": d_model, "lens": lens, "rows": [{k: r[k] for k in keys} for r in rows]}
            (self.dir / "meta.json").write_text(json.dumps(meta))
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.offsets = np.concatenate([[0], np.cumsum(self.meta["lens"])])
        shape = (int(self.offsets[-1]), len(self.meta["layers"]), self.meta["d_model"])
        mode = "w+" if rows is not None else "r"
        if rows is not None:
            need, free = int(np.prod(shape)) * 2, shutil.disk_usage(self.dir).free
            if need > free:
                raise OSError(f"{self.dir} needs {need / 1e9:.0f} GB, only {free / 1e9:.0f} GB free")
        self.mm = np.memmap(self.dir / "acts.memmap", dtype=np.int16, mode=mode, shape=shape)

    def write(self, row: int, layer_pos: int, x: torch.Tensor) -> None:
        """x: (window, d_model) bf16 on CPU."""
        self.mm[self.offsets[row] : self.offsets[row + 1], layer_pos] = x.view(torch.int16).numpy()

    def read(self, row: int) -> torch.Tensor:
        """(window, layers, d_model) bf16."""
        a = np.array(self.mm[self.offsets[row] : self.offsets[row + 1]])
        return torch.from_numpy(a).view(torch.bfloat16)

    def batch(self, rows: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Right-padded (B, layers, window, d_model) bf16 and its (B, window) mask."""
        xs = [self.read(r) for r in rows]
        out = torch.zeros(len(xs), max(len(x) for x in xs), *xs[0].shape[1:], dtype=torch.bfloat16)
        mask = torch.zeros(out.shape[:2], dtype=torch.bool)
        for i, x in enumerate(xs):
            out[i, : len(x)] = x
            mask[i, : len(x)] = True
        return out.transpose(1, 2), mask
