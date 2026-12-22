"""CPU checks of the quantization helpers and the split logic."""

import torch
from fibs_training import capture_dsv41 as c
from fibs_training import data
from fibs_training.train import auroc

FP4 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


def test_pow2_ceil():
    x = torch.tensor([1.0, 1.0001, 0.5, 3.0, 4.0, 2.0**-20])
    assert c._pow2_ceil(x).tolist() == [1, 2, 0.5, 4, 4, 2.0**-20]


def test_fp4_rounds_to_nearest_even():
    v = torch.linspace(-6, 6, 2401)
    table = torch.tensor(sorted({s * f for f in FP4 for s in (1, -1)}))
    nearest = (v[:, None] - table).abs().amin(1)
    got = c._round_fp4(v)
    assert set(got.abs().tolist()) <= set(map(float, FP4))
    assert torch.allclose((got - v).abs(), nearest, atol=1e-6)
    assert c._round_fp4(torch.tensor([0.25, 0.75, 2.5, 3.5, 5.0])).tolist() == [0, 1, 2, 4, 4]


def test_fq_is_idempotent_and_close():
    x = torch.randn(4, 64, dtype=torch.bfloat16) * 3
    y = c.fq8(x)
    assert torch.equal(c.fq8(y), y)
    assert ((y - x).abs() <= x.abs() / 16 + 1e-2).all()
    assert torch.equal(c.fq4(c.fq4(x, 32), 32), c.fq4(x, 32))


def test_dequant_fp4_low_nibble_first():
    w = torch.zeros(2, 16, dtype=torch.uint8)
    w[0, 0] = 0x1 | (0xF << 4)  # values 0.5 then -6
    s = torch.tensor([[2.0], [1.0]]).to(torch.float8_e8m0fnu)
    out = c.dequant(w.view(torch.int8), s)
    assert out[0, :3].tolist() == [1.0, -12.0, 0.0]


def test_dequant_fp8_blocks():
    w = torch.ones(64, 64).to(torch.float8_e4m3fn)
    s = torch.tensor([[1.0, 2.0], [4.0, 8.0]]).to(torch.float8_e8m0fnu)
    out = c.dequant(w, s)
    assert [out[0, 0], out[0, 63], out[63, 0], out[63, 63]] == [1, 2, 4, 8]


def test_select_is_balanced_and_disjoint():
    fams = sorted(set(data.FAMILIES.values()))
    rows = [
        {"family": f, "label": i % 2, "group": hash((f, i // 4)), "ids": [0], "window_start": 0}
        for f in fams
        for i in range(400)
    ]
    s = data.select(rows, 2800, 280, 280, 0)
    assert [len(s[k]) for k in ("train", "val", "test")] == [2800, 280, 280]
    g = {k: {r["group"] for r in v} for k, v in s.items()}
    assert not (g["train"] & g["val"] or g["train"] & g["test"] or g["val"] & g["test"])
    assert all(sum(r["label"] for r in v) * 2 == len(v) for v in s.values())


def test_auroc_ties():
    assert auroc(torch.tensor([0.0, 1, 1, 2]), torch.tensor([0.0, 0, 1, 1])) == 0.875
