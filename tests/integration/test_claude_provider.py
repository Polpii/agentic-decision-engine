"""The Claude integration against a local stand-in for the Anthropic API. No key, no cost."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from adie.agents.providers import get_reasoner
from adie.strategies.agentic import LlmOnly, SingleAgent

pytest.importorskip("langchain_anthropic")


@pytest.fixture
def claude(monkeypatch):
    requests: list[dict] = []
    replies: list[list[dict]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            requests.append(body)
            content = replies[min(len(requests), len(replies)) - 1]
            uses_tool = any(b["type"] == "tool_use" for b in content)
            payload = json.dumps(
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": content,
                    "stop_reason": "tool_use" if uses_tool else "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1000, "output_tokens": 50},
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
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    get_reasoner.cache_clear()
    yield requests, replies
    get_reasoner.cache_clear()
    server.shutdown()


def tool(name: str, call_id: str, **args) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


def test_request_is_valid_for_claude_opus_5_5(claude, context):
    requests, replies = claude
    replies.append([tool("submit_plan", "t1", actions=[], rationale="Waiting is best.")])
    reasoner = get_reasoner("anthropic:claude-opus-5-5")
    decision = LlmOnly(reasoner).decide(context)
    assert decision.rationale == "Waiting is best."
    assert decision.usage.cost_usd == pytest.approx((1000 * 4 + 50 * 20) / 1e6)
    (body,) = requests
    assert body["model"] == "claude-opus-5-5"
    assert body["output_config"] == {"effort": "medium"}
    assert body["max_tokens"] == 16_000
    # This model answers 400 to each of these.
    assert "temperature" not in body
    assert body.get("tool_choice", {"type": "auto"})["type"] == "auto"
    assert body.get("thinking", {"type": "adaptive"})["type"] == "adaptive"


def test_history_is_append_only_and_keeps_thinking(claude, context):
    """Claude ties thinking blocks to an unedited conversation."""
    requests, replies = claude
    thinking = {"type": "thinking", "thinking": "", "signature": "sig"}
    replies.append([thinking, tool("get_situation", "t1"), tool("rank_risk", "t2", top_k=3)])
    replies.append([tool("submit_plan", "t3", actions=[], rationale="Done.")])
    SingleAgent(get_reasoner("anthropic:claude-opus-5-5")).decide(context)
    first, second = requests
    assert second["messages"][: len(first["messages"])] == first["messages"]
    assistant, results = second["messages"][-2:]
    assert assistant["content"][0]["signature"] == "sig"
    assert [b["tool_use_id"] for b in results["content"]] == ["t1", "t2"]


def test_refusal_becomes_a_safe_default(claude, context):
    _, replies = claude
    replies.append([{"type": "text", "text": "I can't help with that."}])
    decision = LlmOnly(get_reasoner("anthropic:claude-opus-5-5")).decide(context)
    assert decision.actions == []
    assert decision.diagnostics["agent_fallbacks"] == ["llm_only"]
