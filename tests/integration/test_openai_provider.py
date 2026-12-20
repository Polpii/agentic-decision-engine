"""A model on your own server, against a local stand-in for its API."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from adie.agents.providers import get_reasoner
from adie.strategies.agentic import LlmOnly

pytest.importorskip("langchain_openai")


def test_decision_through_an_openai_compatible_server(monkeypatch, context):
    requests: list[tuple[str, dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append((self.path, body))
            arguments = json.dumps({"actions": [], "rationale": "Nothing helps enough."})
            function = {"name": "submit_plan", "arguments": arguments}
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": function}],
            }
            usage = {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940}
            payload = json.dumps(
                {
                    "id": "r1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
                    "usage": usage,
                }
            ).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ADIE_OPENAI_URL", f"http://127.0.0.1:{server.server_port}/v1")
    get_reasoner.cache_clear()
    decision = LlmOnly(get_reasoner("openai:some/model")).decide(context)
    get_reasoner.cache_clear()
    server.shutdown()
    assert decision.rationale == "Nothing helps enough."
    assert (decision.usage.input_tokens, decision.usage.output_tokens) == (900, 40)
    ((path, body),) = requests
    assert path == "/v1/chat/completions"
    assert body["model"] == "some/model"
    assert body["tools"][0]["function"]["name"] == "submit_plan"


def test_no_request_leaves_without_an_address(monkeypatch):
    monkeypatch.delenv("ADIE_OPENAI_URL", raising=False)
    get_reasoner.cache_clear()
    with pytest.raises(ValueError, match="ADIE_OPENAI_URL"):
        get_reasoner("openai:any")
