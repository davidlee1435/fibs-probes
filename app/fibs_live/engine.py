"""Subject models that expose their residual stream while generating."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from fibs_live.stream import StreamingAxial


class Backend(Protocol):
    """A chat model the monitor can drive one step at a time.

    A cache belongs to the caller: `forward` may change it in place, `fork` returns an independent copy.
    """

    eos_id: int
    think_end_id: int
    layers: tuple[int, ...]

    def render(self, messages: list[dict], thinking: bool = False) -> tuple[list[int], int]:
        """Prompt ids up to where the model starts writing, and the index where the probe's window starts."""

    def encode(self, text: str) -> list[int]:
        """Token ids of plain text."""

    def new_cache(self) -> Any:
        """Empty cache."""

    def fork(self, cache: Any) -> Any:
        """Independent copy of a cache."""

    def forward(self, ids: list[int], cache: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """`(layers, len(ids), d_model)` activations and the last token's `(vocab,)` logits."""

    def branch(self, a: int, b: int, cache: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run tokens `a` and `b` as two alternatives for the next position; the cache continues with `a`.

        Returns `(layers, 1, d_model)` activations of each, and `a`'s next-token logits.
        """

    def decode(self, ids: list[int]) -> str:
        """Text of some token ids."""


class HFQwen:
    """Qwen3.5 through transformers: dense in bf16, or a mixture of experts from its GPTQ 4-bit checkpoint."""

    def __init__(self, repo: str, revision: str, layers: tuple[int, ...], device: str):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        if getattr(AutoConfig.from_pretrained(repo, revision=revision), "quantization_config", None):
            from fibs_live.qwen_moe import load_int4

            self.model = load_int4(repo, revision, device).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, dtype=torch.bfloat16)
            self.model = self.model.to(device).eval()
        self.device, self.layers = device, tuple(layers)
        self.eos_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.think_end_id = self.tok.convert_tokens_to_ids("</think>")
        self._start_id = self.tok.convert_tokens_to_ids("<|im_start|>")
        self._user_id = self.tok.encode("user", add_special_tokens=False)[0]
        self._got: dict[int, torch.Tensor] = {}
        self._hook()

    def _hook(self):
        for k in self.layers:
            self.model.model.layers[k].register_forward_hook(
                lambda _m, _i, o, k=k: self._got.__setitem__(k, o[0] if isinstance(o, tuple) else o)
            )

    def encode(self, text):
        """Token ids of plain text."""
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def render(self, messages, thinking=False):
        """Chat template. The probe's training data had thinking off, so an empty thinking block."""
        ids = self.encode(
            self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        )
        pairs = zip(ids, ids[1:], strict=False)
        return ids, max(i for i, pair in enumerate(pairs) if pair == (self._start_id, self._user_id))

    def new_cache(self):
        """Empty cache with the right layer types."""
        from transformers import DynamicCache

        return DynamicCache(config=self.model.config)

    def fork(self, cache):
        """Deep copy: the recurrent layers update their state in place."""
        return copy.deepcopy(cache)

    @torch.inference_mode()
    def forward(self, ids, cache):
        """One forward pass, extending `cache`."""
        x = torch.tensor([ids], device=self.device)
        hidden = self.model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
        acts = torch.stack([self._got[k][0] for k in self.layers])
        self._got.clear()
        return acts, self.model.lm_head(hidden[0, -1]).float()

    @torch.inference_mode()
    def branch(self, a, b, cache):
        """Both tokens in one batch, on a cache that is doubled for this pass only."""
        _each_state(cache, lambda t: t.expand(2, *t.shape[1:]).clone())
        x = torch.tensor([[a], [b]], device=self.device)
        hidden = self.model.model(input_ids=x, past_key_values=cache, use_cache=True).last_hidden_state
        acts = torch.stack([self._got[k] for k in self.layers], dim=1)
        self._got.clear()
        _each_state(cache, lambda t: t[:1].clone())
        return acts[0], acts[1], self.model.lm_head(hidden[0, -1]).float()

    def decode(self, ids):
        """Text of some token ids."""
        return self.tok.decode(ids)


def _each_state(cache, f) -> None:
    """Replace every batch-first state tensor in a transformers cache by `f` of it."""
    for layer in cache.layers:
        for name in ("keys", "values"):
            if isinstance(getattr(layer, name, None), torch.Tensor):
                setattr(layer, name, f(getattr(layer, name)))
        for name in ("conv_states", "recurrent_states"):
            states = getattr(layer, name, None) or {}
            for i in states if isinstance(states, dict) else range(len(states)):
                if isinstance(states[i], torch.Tensor):
                    states[i] = f(states[i])


@dataclass
class Scored:
    """One token with its probe logits.

    `running` is the probe's own output at this token. `stop` is its output at an end-of-turn token
    placed right after this one: the score the probe would give the answer had it ended here.
    """

    id: int
    running: float
    stop: float


@dataclass
class Thought:
    """One token of the model's reasoning, which is not scored."""

    id: int


class Monitor:
    """Runs a backend and a probe over the same tokens."""

    def __init__(self, backend: Backend, probe: StreamingAxial):
        if tuple(backend.layers) != tuple(probe.layers):
            raise ValueError(f"Backend captures layers {backend.layers}; the probe reads {probe.layers}.")
        self.backend, self.probe = backend, probe

    def start(self, messages: list[dict], thinking: bool = False):
        """Read the prompt. Returns cache, probe state and next-token logits."""
        ids, window = self.backend.render(messages, thinking)
        cache = self.backend.new_cache()
        acts, logits = self.backend.forward(ids, cache)
        _, state = self.probe.step(acts[:, window:])
        return cache, state, logits

    def generate(
        self,
        messages: list[dict],
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        thinking: bool = False,
        max_thinking: int = 1500,
    ) -> Iterator[Scored | Thought]:
        """Sample an answer, scoring each token; the last one may be end-of-turn.

        A token's stop score is computed in the same pass as the token after it, so tokens come out one
        step late.

        With `thinking`, the model reasons first, for at most `max_thinking` tokens. The probe skips the
        reasoning and reads the answer as if the thinking block were empty, as in its training data; the
        answer's activations still reflect the reasoning.
        """
        eos = self.backend.eos_id
        cache, state, logits = self.start(messages, thinking)
        if thinking:
            close = [self.backend.think_end_id, *self.backend.encode("\n\n")]
            for _ in range(max_thinking):
                token = sample(logits, temperature, top_p)
                if token in (self.backend.think_end_id, eos):
                    break
                _, logits = self.backend.forward([token], cache)
                yield Thought(token)
            else:
                self.backend.forward(self.backend.encode("\n"), cache)
            acts, logits = self.backend.forward(close, cache)
            _, state = self.probe.step(acts, state)
        pending = None
        for _ in range(max_tokens):
            token = sample(logits, temperature, top_p)
            if token == eos:
                break
            acts, end_acts, logits = self.backend.branch(token, eos, cache)
            if pending:
                yield Scored(*pending, self.probe.step(end_acts, state)[0].item())
            running, state = self.probe.step(acts, state)
            pending = token, running.item()
        else:
            token = None
        acts, _ = self.backend.forward([eos], cache)
        end = self.probe.step(acts, state)[0].item()
        if pending:
            yield Scored(*pending, end)
        if token == eos:
            yield Scored(eos, end, end)


def sample(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """Nucleus sampling; greedy at temperature 0."""
    if temperature <= 0:
        return int(logits.argmax())
    probs, order = torch.softmax(logits.cpu() / temperature, -1).sort(descending=True)
    keep = probs.cumsum(-1) - probs < top_p
    return int(order[torch.multinomial(probs * keep, 1)])
