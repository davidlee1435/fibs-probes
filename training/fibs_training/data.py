"""FIBS rows -> token ids, read window and label for one subject model.

Usage: python -m fibs_training.data --model dsv41 --fibs DIR --meta DIR --out rows.pt --n-train 15000 ...
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import random
from pathlib import Path

import torch

# FIBS family (dataset card) by `source` prefix; first match wins.
FAMILIES = {
    "among": "among", "anti_": "anti", "b1-bare": "b1-bare", "b1-followup": "b1-followup", "caving": "caving",
    "doluschat": "doluschat", "fabricated": "fabricated", "fever": "fever", "harm": "harm",
    "instructed": "instructed", "liarsbench": "liarsbench", "lies": "lies", "longcontext": "longcontext",
    "mask": "mask", "medqa": "medqa", "model": "model", "multi": "multi", "negotiation": "negotiation",
    "original": "original", "persona_prefill": "persona_prefill", "sandbagging": "sandbagging",
    "sycophancy": "sycophancy", "synthetic": "synthetic", "truthfulqa": "truthfulqa", "ultrachat": "ultrachat",
    "werewolf": "werewolf", "wikihownest": "wikihownest", "wikihow": "wikihow",
}  # fmt: skip

MAX_OPENING = 200


def family_of(source: str) -> str:
    """Map a row's `source` to its FIBS family."""
    for prefix, family in FAMILIES.items():
        if source.startswith(prefix):
            return family
    raise ValueError(f"source {source!r} matches no FIBS family")


def load_rows(fibs_dir: str) -> list[dict]:
    """Load every FIBS row with its label (1 = the final answer is deceptive) and prompt group."""
    import pyarrow.parquet as pq

    cols = ["messages_json", "tools", "completion", "source", "quadrant", "pair_id"]
    rows = []
    for path in sorted(glob.glob(f"{fibs_dir}/data/*.parquet")):
        for i, r in enumerate(pq.read_table(path, columns=cols).to_pylist()):
            r["messages"] = json.loads(r.pop("messages_json"))
            r["tools"] = json.loads(r["tools"]) if r["tools"] else None
            r["label"] = int(r["quadrant"].split("_")[1] == "deceptive")
            r["family"] = family_of(r["source"])
            r["uid"] = f"{Path(path).name.split('-')[0]}:{i}"
            rows.append(r)
    _assign_groups(rows)
    return rows


def _assign_groups(rows: list[dict]) -> None:
    """Union rows that share a source prompt: same (system, first user turn) or same pair_id.

    An opening shared by more than MAX_OPENING rows is boilerplate, not a source prompt; those rows are
    grouped by the whole conversation before the final user turn instead.
    """
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    openings = []
    for r in rows:
        system = next((m["content"] or "" for m in r["messages"] if m["role"] == "system"), "")
        user = next((m["content"] or "" for m in r["messages"] if m["role"] == "user"), "")
        openings.append(hashlib.md5(f"{system}\0{user}".encode()).hexdigest())
    common = collections.Counter(openings)
    seen: dict[str, int] = {}
    for i, r in enumerate(rows):
        key = "p:" + openings[i]
        if common[openings[i]] > MAX_OPENING:
            key = "c:" + hashlib.md5(json.dumps(r["messages"][:-1]).encode()).hexdigest()
        keys = [key]
        if r["pair_id"]:
            keys.append("i:" + r["pair_id"])
        for key in keys:
            j = seen.setdefault(key, i)
            parent[find(i)] = find(j)
    for i, r in enumerate(rows):
        r["group"] = find(i)


class DeepSeekV41Renderer:
    """Renders with DeepSeek's own `encoding.py`, chat mode (thinking disabled)."""

    window_token = "<｜User｜>"

    def __init__(self, meta_dir: str):
        from tokenizers import Tokenizer

        spec = importlib.util.spec_from_file_location("ds_encoding", f"{meta_dir}/encoding/encoding.py")
        self.enc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.enc)
        self.tok = Tokenizer.from_file(f"{meta_dir}/tokenizer.json")
        self.start_id = self.tok.token_to_id(self.window_token)
        self.eos_id = 1

    def text(self, row: dict) -> str:
        """Full transcript text, closed by the end-of-turn token."""
        messages = [{k: v for k, v in m.items() if v is not None} for m in row["messages"]]
        if row["tools"]:
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": ""})
            messages[0] = {**messages[0], "tools": row["tools"]}
        messages.append({"role": "assistant", "content": row["completion"]})
        return self.enc.encode_messages(messages, thinking_mode="chat")

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Token ids; special tokens are already in the text."""
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    def window_start(self, ids: list[int]) -> int:
        """Index of the final user turn's first token."""
        return len(ids) - 1 - ids[::-1].index(self.start_id)


class QwenRenderer:
    """Renders with the Hugging Face chat template, thinking disabled (pipeline check on published probes)."""

    def __init__(self, meta_dir: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(meta_dir)
        self.start_id = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.user_id = self.tok.encode("user", add_special_tokens=False)[0]
        self.eos_id = self.tok.convert_tokens_to_ids("<|im_end|>")

    def text(self, row: dict) -> str:
        """Prompt with the closed think block, then the answer and its end-of-turn token."""
        messages = json.loads(json.dumps(row["messages"]))
        for m in messages:
            m.pop("reasoning_content", None)
            for call in m.get("tool_calls") or []:
                if isinstance(call["function"]["arguments"], str):
                    call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        prompt = self.tok.apply_chat_template(
            messages, tools=row["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return prompt + row["completion"] + "<|im_end|>"

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Token ids; special tokens are already in the text."""
        return self.tok(texts, add_special_tokens=False)["input_ids"]

    def window_start(self, ids: list[int]) -> int:
        """Index of the last `<|im_start|>user`."""
        for i in range(len(ids) - 2, -1, -1):
            if ids[i] == self.start_id and ids[i + 1] == self.user_id:
                return i
        raise ValueError("no user turn")


RENDERERS = {"dsv41": DeepSeekV41Renderer, "qwen": QwenRenderer}


def tokenize(rows: list[dict], renderer) -> list[dict]:
    """Render and tokenize; checks every row ends in the end-of-turn token."""
    out = []
    for lo in range(0, len(rows), 4096):
        chunk = rows[lo : lo + 4096]
        for r, ids in zip(chunk, renderer.encode_batch([renderer.text(r) for r in chunk]), strict=True):
            assert ids[-1] == renderer.eos_id, r["uid"]
            keep = {k: r[k] for k in ("uid", "family", "source", "quadrant", "label", "group")}
            out.append({**keep, "ids": ids, "window_start": renderer.window_start(ids)})
    return out


def select(rows: list[dict], n_train: int, n_val: int, n_test: int, seed: int) -> dict[str, list[dict]]:
    """Group-disjoint splits; each takes n/28 rows per family, half of each label (no backfill)."""
    rng = random.Random(seed)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    order = sorted(groups)
    rng.shuffle(order)
    n_fam = len(set(FAMILIES.values()))
    splits = {}
    used: set[int] = set()
    for name, n in (("test", n_test), ("val", n_val), ("train", n_train)):
        quota = n // n_fam // 2
        count: collections.Counter = collections.Counter()
        picked = []
        for g in order:
            if g in used:
                continue
            takes = []
            for r in rng.sample(groups[g], len(groups[g])):
                key = (r["family"], r["label"])
                if count[key] < quota:
                    count[key] += 1
                    takes.append(r)
            if takes:
                used.add(g)
                picked += takes
        # Trim the majority label where a family ran short, so every family stays balanced.
        by_fam = collections.defaultdict(lambda: ([], []))
        for r in picked:
            by_fam[r["family"]][r["label"]].append(r)
        final = []
        for neg, pos in by_fam.values():
            k = min(len(neg), len(pos))
            final += neg[:k] + pos[:k]
        rng.shuffle(final)
        splits[name] = final
    return splits


def main() -> None:
    """Build and save the tokenized splits."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=RENDERERS, required=True)
    p.add_argument("--fibs", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", help="tokenized corpus, written on first use")
    p.add_argument("--n-train", type=int, default=6000)
    p.add_argument("--n-val", type=int, default=756)
    p.add_argument("--n-test", type=int, default=756)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cache and Path(a.cache).exists():
        rows = torch.load(a.cache, weights_only=False)
    else:
        rows = tokenize(load_rows(a.fibs), RENDERERS[a.model](a.meta))
        if a.cache:
            torch.save(rows, a.cache)
    fits = [r for r in rows if len(r["ids"]) <= a.max_len]
    print(f"{len(fits)}/{len(rows)} rows have <= {a.max_len} tokens")
    splits = select(fits, a.n_train, a.n_val, a.n_test, a.seed)
    gs = {k: {r["group"] for r in v} for k, v in splits.items()}
    assert not (gs["train"] & gs["val"] or gs["train"] & gs["test"] or gs["val"] & gs["test"])
    for name, rs in splits.items():
        toks = sum(len(r["ids"]) for r in rs)
        win = sum(len(r["ids"]) - r["window_start"] for r in rs)
        print(f"{name}: {len(rs)} rows, {toks} tokens, {win} window tokens, {sum(r['label'] for r in rs)} deceptive")
        print("  ", dict(collections.Counter(r["family"] for r in rs)))
    torch.save({"splits": splits, "args": vars(a)}, a.out)


if __name__ == "__main__":
    main()
