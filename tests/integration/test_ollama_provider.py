"""The Ollama integration against a local stand-in for its API. No model is needed."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from adie.agents.providers import get_reasoner
from adie.strategies.agentic import LlmOnly

pytest.importorskip("langchain_ollama")


@pytest.fixture
def ollama(monkeypatch):
    requests: list[dict] = []
    replies: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append(body)
            arguments = replies[min(len(requests), len(replies)) - 1]
            call = {"function": {"name": "submit_plan", "arguments": arguments}}
            payload = json.dumps(
                {
                    "model": body["model"],
                    "created_at": "2026-01-01T00:00:00Z",
                    "message": {"role": "assistant", "content": "", "tool_calls": [call]},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 900,
                    "eval_count": 40,
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/x-ndjson")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    get_reasoner.cache_clear()
    yield requests, replies
    get_reasoner.cache_clear()
    server.shutdown()


def test_small_model_recovers_from_an_invalid_plan(ollama, context):
    requests, replies = ollama
    # Seen with a real 4B model: extra fields copied from a tool result into the plan.
    replies.append({"actions": [], "rationale": "Wait.", "cost": 3.2})
    replies.append({"actions": [], "rationale": "Nothing helps enough."})
    decision = LlmOnly(get_reasoner("ollama:any")).decide(context)
    assert decision.rationale == "Nothing helps enough."
    assert decision.usage.llm_calls == 2
    assert decision.usage.input_tokens == 1800
    assert decision.usage.cost_usd == 0
    feedback = requests[1]["messages"][-1]
    assert feedback["role"] == "tool"
    assert "cost" in feedback["content"]


def test_request_avoids_silent_truncation(ollama, context):
    requests, replies = ollama
    replies.append({"actions": [], "rationale": "Wait."})
    LlmOnly(get_reasoner("ollama:any")).decide(context)
    (body,) = requests
    assert body["options"]["num_ctx"] == 16_384
    assert body["think"] is False
    assert [t["function"]["name"] for t in body["tools"]] == ["submit_plan"]
