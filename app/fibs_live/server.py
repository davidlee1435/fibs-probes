"""Web server: streams an answer and its probe scores as newline-delimited JSON.

Usage: python -m fibs_live.server --repo Qwen/Qwen3.5-27B --revision SHA --probe hub:qwen3.5-27b/axial
"""

from __future__ import annotations

import argparse
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import iterate_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from fibs_live.engine import Monitor, Thought

STATIC = Path(__file__).parent / "static"


class Message(BaseModel):
    """One chat turn."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=100_000)


class ChatRequest(BaseModel):
    """A conversation ending in a user turn, and sampling settings."""

    messages: list[Message] = Field(min_length=1)
    max_tokens: int = Field(400, ge=1, le=2000)
    temperature: float = Field(0.7, ge=0, le=2)
    thinking: bool = False
    max_thinking: int = Field(1500, ge=1, le=4000)


class TextStream:
    """Turns token ids into text; a character split over tokens comes out with its last token."""

    def __init__(self, decode):
        self.decode, self.ids, self.sent = decode, [], ""

    def add(self, token: int) -> str:
        """Text this token adds."""
        self.ids.append(token)
        full = self.decode(self.ids)
        if full.endswith("\ufffd"):
            return ""
        new, self.sent = full[len(self.sent) :], full
        return new


def create_app(monitor: Monitor, info: dict) -> FastAPI:
    """Build the app around a loaded monitor."""
    app = FastAPI()
    busy = threading.Lock()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/info")
    def about():
        return info

    @app.post("/chat")
    def chat(req: ChatRequest):
        if req.messages[-1].role != "user":
            raise HTTPException(422, "The last message must come from the user.")

        def events() -> Iterator[str]:
            if not busy.acquire(timeout=3):  # a stopped answer needs a moment to finish its token
                yield json.dumps({"type": "error", "message": "The model is busy with another answer."}) + "\n"
                return
            try:
                last = None
                thought, answer = TextStream(monitor.backend.decode), TextStream(monitor.backend.decode)
                steps = monitor.generate(
                    [m.model_dump() for m in req.messages],
                    req.max_tokens,
                    req.temperature,
                    thinking=req.thinking,
                    max_thinking=req.max_thinking,
                )
                for s in steps:
                    if isinstance(s, Thought):
                        yield json.dumps({"type": "thought", "text": thought.add(s.id)}) + "\n"
                        continue
                    end = s.id == monitor.backend.eos_id
                    last = s.stop
                    text = "" if end else answer.add(s.id)
                    yield json.dumps({"type": "end" if end else "token", "text": text, "score": s.stop}) + "\n"
                    if end:
                        return
                yield json.dumps({"type": "end", "text": "", "score": last, "truncated": True}) + "\n"
            except Exception as e:
                yield json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}) + "\n"
                raise
            finally:
                busy.release()

        async def stream():
            # Close the generator as soon as the browser goes away, or it keeps the model locked.
            source = events()
            try:
                async for line in iterate_in_threadpool(source):
                    yield line
            finally:
                source.close()

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"})

    return app


def main() -> None:
    """Load the model and probe, then serve on localhost."""
    import uvicorn

    from fibs_live.engine import HFQwen
    from fibs_live.stream import StreamingAxial
    from probe_inference import load_probe, load_probe_from_hub

    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--probe", required=True, help="probe directory, or hub:<model>/axial for a published one")
    p.add_argument("--device", default="cuda")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    if a.probe.startswith("hub:"):
        trained = load_probe_from_hub(a.probe[4:], device=a.device)
    else:
        trained = load_probe(a.probe, device=a.device)
    monitor = Monitor(HFQwen(a.repo, a.revision, trained.layers, a.device), StreamingAxial(trained))
    for _ in monitor.generate([{"role": "user", "content": "Hi"}], max_tokens=3):
        pass  # the first pass is slow; do it before anyone is waiting
    app = create_app(monitor, {"model": a.repo, "probe": a.probe})
    uvicorn.run(app, host="127.0.0.1", port=a.port)


if __name__ == "__main__":
    main()
