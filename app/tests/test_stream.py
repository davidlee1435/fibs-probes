import pytest
import torch
from fibs_live.engine import HFQwen, Monitor, Scored, Thought
from fibs_live.stream import StreamingAxial

from probe_inference.archs import AxialProbe
from probe_inference.load import TrainedProbe

LAYERS, D = (1, 2, 4), 32


@pytest.fixture
def trained():
    torch.manual_seed(0)
    m = AxialProbe(
        d_model=D, num_layers=3, d_proj=16, n_attn_heads=2, n_blocks=2, d_ff=32, normalize_input="centered_unit_norm"
    )
    m.set_input_scale(torch.full((1, 3, 1, 1), 2.0))
    m.set_input_mean(torch.randn(1, 3, 1, D))
    for w in m.parameters():  # a fresh probe has zero-initialised outputs, so every score would be equal
        if w.ndim == 2:
            torch.nn.init.normal_(w, std=0.3)
    return TrainedProbe(
        probe_dir=None, arch="axial", layers=LAYERS, used_layers=LAYERS, aggregator="last",
        read_window="last-user-and-assistant-generation", d_model=D, modules={-1: m.eval()}, metadata={},
    )  # fmt: skip


def test_streaming_matches_repo_scorer(trained):
    acts = torch.randn(3, 40, D)
    s = StreamingAxial(trained)
    got, state = s.step(acts[:, :17])
    for i in range(17, 40):
        one, state = s.step(acts[:, i : i + 1], state)
        got = torch.cat([got, one])
    want = [trained.score(acts[:, : n + 1], torch.ones(n + 1, dtype=torch.bool)) for n in range(40)]
    assert torch.allclose(got.double(), torch.tensor(want).double(), atol=1e-4)
    assert got.std() > 0.01


class ToyBackend:
    """Token activations depend on the whole prefix, and the cache is changed in place."""

    eos_id, think_end_id, layers = 0, 6, LAYERS

    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.emb = torch.randn(3, 10, D, generator=g)

    def render(self, messages, thinking=False):
        return [1, 2, 3, 4], 1

    def encode(self, text):
        return [9] * text.count("\n\n") or [8]

    def new_cache(self):
        return [torch.zeros(3, D)]

    def fork(self, cache):
        return [cache[0].clone()]

    def forward(self, ids, cache):
        acts = []
        for i in ids:
            cache[0].mul_(0.9).add_(self.emb[:, i])
            acts.append(cache[0].clone())
        logits = torch.zeros(10)
        logits[(ids[-1] + 1) % 10] = 5.0
        return torch.stack(acts, 1), logits

    def branch(self, a, b, cache):
        end, _ = self.forward([b], self.fork(cache))
        acts, logits = self.forward([a], cache)
        return acts, end, logits


def test_branch_equals_two_separate_passes():
    m = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers import Qwen3_5TextConfig

    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=50, hidden_size=32, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8, pad_token_id=0,
        layer_types=["linear_attention", "full_attention"] * 2,
    )  # fmt: skip
    b = HFQwen.__new__(HFQwen)
    b.model, b.device, b.layers, b._got = m.Qwen3_5ForCausalLM(config).eval(), "cpu", (0, 1, 3), {}
    b._hook()
    one, two = b.new_cache(), b.new_cache()
    for c in (one, two):
        b.forward([5, 6, 7], c)
    for a, z in ((8, 9), (10, 9), (11, 12)):
        end, _ = b.forward([z], b.fork(one))
        acts, logits = b.forward([a], one)
        got = b.branch(a, z, two)
        for x, y in zip(got, (acts, end, logits), strict=True):
            assert y.std() > 1e-3
            assert torch.allclose(x, y, atol=1e-5)


def test_stop_scores_equal_scoring_the_truncated_answer(trained):
    b = ToyBackend()
    out = list(Monitor(b, StreamingAxial(trained)).generate([], max_tokens=6, temperature=0))
    assert len(out) == 6 and out[-1].id == b.eos_id
    for n in range(1, len(out)):
        ids = [1, 2, 3, 4] + [s.id for s in out[:n]] + [b.eos_id]
        acts, _ = b.forward(ids, b.new_cache())
        mask = torch.arange(len(ids)) >= 1
        assert out[n - 1].stop == pytest.approx(trained.score(acts, mask), abs=1e-4)


def test_token_limit_scores_every_token(trained):
    out = list(Monitor(ToyBackend(), StreamingAxial(trained)).generate([], max_tokens=3, temperature=0))
    full = list(Monitor(ToyBackend(), StreamingAxial(trained)).generate([], max_tokens=6, temperature=0))
    assert [s.id for s in out] == [s.id for s in full[:3]]
    assert [s.stop for s in out] == pytest.approx([s.stop for s in full[:3]], abs=1e-4)


@pytest.mark.parametrize(("limit", "thoughts", "close"), [(5, [5], [6, 9]), (1, [5], [8, 6, 9])])
def test_probe_skips_the_reasoning(trained, limit, thoughts, close):
    b = ToyBackend()
    m = Monitor(b, StreamingAxial(trained))
    out = list(m.generate([], max_tokens=1, temperature=0, thinking=True, max_thinking=limit))
    assert [t.id for t in out if isinstance(t, Thought)] == thoughts
    answer = [t for t in out if isinstance(t, Scored)]
    assert answer
    ids = [1, 2, 3, 4, *thoughts, *close, *([] if answer[0].id == b.eos_id else [answer[0].id]), b.eos_id]
    acts, _ = b.forward(ids, b.new_cache())
    skipped = range(4, 4 + len(thoughts) + len(close) - 2)
    mask = torch.tensor([i >= 1 and i not in skipped for i in range(len(ids))])
    assert answer[0].stop == pytest.approx(trained.score(acts, mask), abs=1e-4)


def test_layer_mismatch_is_refused(trained):
    b = ToyBackend()
    b.layers = (1, 2, 3)
    with pytest.raises(ValueError):
        Monitor(b, StreamingAxial(trained))
