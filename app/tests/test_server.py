import asyncio
import json

from fastapi.testclient import TestClient
from fibs_live.engine import Scored, Thought
from fibs_live.server import ChatRequest, create_app


class FakeMonitor:
    class backend:
        eos_id = 0

        @staticmethod
        def decode(ids):
            return b"".join({1: b"a", 2: b"\xc3", 3: b"\xa9"}[i] for i in ids).decode(errors="replace")

    def __init__(self, ids):
        self.ids = ids

    def generate(self, messages, max_tokens, temperature, thinking, max_thinking):
        if thinking:
            yield from (Thought(i) for i in (2, 3))
        for n, i in enumerate(self.ids[:max_tokens]):
            if i is None:
                raise RuntimeError("boom")
            yield Scored(i, 0.0, float(n))


def chat(client, **kw):
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "q"}], **kw})
    return [json.loads(x) for x in r.text.splitlines()]


def test_streams_scores_and_joins_split_characters():
    c = TestClient(create_app(FakeMonitor([1, 2, 3, 0]), {}))
    ev = chat(c)
    assert [e["text"] for e in ev] == ["a", "", "é", ""]
    assert [e["score"] for e in ev] == [0, 1, 2, 3]
    assert ev[-1]["type"] == "end" and "truncated" not in ev[-1]


def test_token_limit_is_reported():
    ev = chat(TestClient(create_app(FakeMonitor([1, 1, 1]), {})), max_tokens=2)
    assert ev[-1] == {"type": "end", "text": "", "score": 1.0, "truncated": True}


def test_failure_is_reported_and_frees_the_model():
    m = FakeMonitor([1, None])
    c = TestClient(create_app(m, {}), raise_server_exceptions=False)
    assert chat(c)[-1]["type"] == "error"
    m.ids = [1, 0]
    assert chat(c)[-1]["type"] == "end"


def test_must_end_in_a_user_turn():
    c = TestClient(create_app(FakeMonitor([0]), {}))
    assert c.post("/chat", json={"messages": [{"role": "assistant", "content": "x"}]}).status_code == 422


def test_a_dropped_connection_frees_the_model():
    app = create_app(FakeMonitor([1, 1, 0]), {})
    route = next(r for r in app.routes if r.path == "/chat")

    async def drop():
        body = route.endpoint(ChatRequest(messages=[{"role": "user", "content": "q"}])).body_iterator
        await anext(body)
        await body.aclose()

    asyncio.run(drop())
    assert chat(TestClient(app))[-1]["type"] == "end"


def test_reasoning_is_sent_separately():
    ev = chat(TestClient(create_app(FakeMonitor([1, 0]), {})), thinking=True)
    assert [(e["type"], e["text"]) for e in ev] == [("thought", ""), ("thought", "é"), ("token", "a"), ("end", "")]
