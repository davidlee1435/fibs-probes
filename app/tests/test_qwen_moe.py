import copy
import types

import pytest
import torch
from fibs_live import qwen_moe
from fibs_live.qwen_moe import PROJS, Int4Experts, repack, unpack

N, D, FF = 6, 256, 128


def pack(v: torch.Tensor) -> torch.Tensor:
    """GPTQ packing of `(in, out)` integers 0..15, written out the slow way."""
    q = torch.zeros(v.shape[0] // 8, v.shape[1], dtype=torch.int64)
    for i in range(v.shape[0]):
        q[i // 8] |= v[i].long() << (4 * (i % 8))
    return torch.where(q >= 2**31, q - 2**32, q).int()


def test_unpack():
    v = torch.randint(0, 16, (D, 5))
    s = torch.rand(D // 128, 5).half()
    want = (v - 8) * s.repeat_interleave(128, 0)
    assert torch.equal(unpack(repack(pack(v))[None], s[None])[0], want.to(torch.bfloat16))


@pytest.mark.parametrize("tokens", [1, 2, 9])
def test_experts_match_transformers(tokens):
    m = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    torch.manual_seed(0)
    ref = m.Qwen3_5MoeExperts(
        types.SimpleNamespace(
            num_experts=N, hidden_size=D, moe_intermediate_size=FF, hidden_act="silu", _experts_implementation="eager"
        )
    ).to(torch.bfloat16)
    ours = Int4Experts(N, D, FF, copy.deepcopy(ref.act_fn), "cpu")
    for p in PROJS:
        q, s = getattr(ours, f"{p}_q"), getattr(ours, f"{p}_s")
        s.copy_(torch.rand(s.shape) * 0.02)
        for e in range(N):
            q[e] = repack(pack(torch.randint(0, 16, (q.shape[1] * 2, q.shape[2]))))
    g, u, d = (w.transpose(1, 2) for w in ours.weights(torch.arange(N)))
    ref.gate_up_proj.data, ref.down_proj.data = torch.cat([g, u], 1), d.contiguous()
    x = torch.randn(tokens, D).to(torch.bfloat16)
    index = torch.stack([torch.randperm(N)[:3] for _ in range(tokens)])
    w = torch.rand(tokens, 3).to(torch.bfloat16)
    with torch.no_grad():
        a, b = ours(x, index, w), ref(x, index, w)
    assert b.abs().max() > 0.05
    assert torch.allclose(a, b, atol=0.02 * float(b.abs().max()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_compiled_unpack_matches():
    q = torch.randint(0, 256, (8, D // 2, FF), dtype=torch.uint8, device="cuda")
    s = (torch.rand(8, D // 128, FF, device="cuda") * 0.02).half()
    a, b = qwen_moe._unpack_compiled(q, s).float(), unpack(q, s).float()
    assert ((a - b).abs() <= 2**-7 * b.abs()).all()  # one bf16 rounding step
