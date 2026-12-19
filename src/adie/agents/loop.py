"""A tool-calling agent as a LangGraph graph.

The agent ends by calling its submit tool, whose arguments are validated against a schema.
Tool choice is never forced, because recent Claude models reject it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError

from adie.agents.providers import Reasoner
from adie.agents.tools import digest
from adie.observability.metrics import TOOL_LATENCY
from adie.strategies.base import Emit, Usage


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    turns: int
    result: dict[str, Any] | None


@dataclass
class AgentRuntime:
    role: str
    model: Any  # chat model with tools bound
    tools: dict[str, BaseTool]
    submit_name: str
    schema: type[BaseModel]
    emit: Emit
    reasoner: Reasoner
    usage: Usage = field(default_factory=Usage)
    max_turns: int = 10


def _call_model(state: AgentState, runtime: Runtime[AgentRuntime]) -> dict[str, Any]:
    rt = runtime.context
    message: AIMessage = rt.model.invoke(state["messages"])
    if rt.reasoner.is_llm:
        meta = message.usage_metadata or {"input_tokens": 0, "output_tokens": 0}
        tokens_in, tokens_out = meta["input_tokens"], meta["output_tokens"]
        rt.usage.add(
            Usage(
                llm_calls=1,
                input_tokens=tokens_in,
                output_tokens=tokens_out,
                cost_usd=(
                    tokens_in * (rt.reasoner.price_in or 0)
                    + tokens_out * (rt.reasoner.price_out or 0)
                )
                / 1e6,
            )
        )
    return {"messages": [message], "turns": state["turns"] + 1}


def _call_tools(state: AgentState, runtime: Runtime[AgentRuntime]) -> dict[str, Any]:
    rt = runtime.context
    last = state["messages"][-1]
    calls = last.tool_calls if isinstance(last, AIMessage) else []
    if not calls:
        reminder = HumanMessage(f"Call the {rt.submit_name} tool to finish.")
        return {"messages": [reminder]}
    replies: list[AnyMessage] = []
    result = None
    for call in calls:
        name, args = call["name"], call["args"]
        if name == rt.submit_name:
            try:
                result = rt.schema.model_validate(args).model_dump(mode="json")
                content: dict[str, Any] = {"status": "accepted"}
            except ValidationError as exc:
                content = {"error": f"invalid arguments: {exc.error_count()} problems: {exc}"}
        else:
            content = _run_tool(rt, name, args)
        replies.append(ToolMessage(json.dumps(content), tool_call_id=call["id"], name=name))
    return {"messages": replies, "result": result}


def _run_tool(rt: AgentRuntime, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name not in rt.tools:
        return {"error": f"no tool named {name}"}
    rt.emit("tool_call", agent=rt.role, tool=name, args=args)
    start = time.perf_counter()
    try:
        content = rt.tools[name].invoke(args)
    except ValidationError as exc:
        content = {"error": f"invalid arguments: {exc}"}
    elapsed = time.perf_counter() - start
    TOOL_LATENCY.labels(tool=name).observe(elapsed)
    rt.emit(
        "tool_result",
        agent=rt.role,
        tool=name,
        ok="error" not in content,
        summary=digest(name, content),
        latency_ms=round(elapsed * 1000, 2),
    )
    return content


def _next(state: AgentState, runtime: Runtime[AgentRuntime]) -> str:
    if state["result"] is not None or state["turns"] >= runtime.context.max_turns:
        return END
    return "model"


def _build() -> Any:
    graph = StateGraph(AgentState, context_schema=AgentRuntime)
    graph.add_node("model", _call_model)
    graph.add_node("tools", _call_tools)
    graph.add_edge(START, "model")
    graph.add_edge("model", "tools")
    graph.add_conditional_edges("tools", _next, ["model", END])
    return graph.compile(name="tool_agent", checkpointer=False)


_AGENT = _build()


def run_agent(
    *,
    role: str,
    prompt: str,
    task: dict[str, Any],
    tools: dict[str, BaseTool],
    submit_name: str,
    schema: type[BaseModel],
    reasoner: Reasoner,
    emit: Emit,
    usage: Usage,
    max_turns: int = 10,
) -> dict[str, Any] | None:
    """Run one agent to completion. Returns its structured output, or None if it failed."""
    submit = StructuredTool.from_function(
        func=lambda **_: None,
        name=submit_name,
        description=f"Finish the task. {schema.__doc__ or ''}".strip(),
        args_schema=schema,
    )
    model: BaseChatModel = reasoner.model
    runtime = AgentRuntime(
        role=role,
        model=model.bind_tools([*tools.values(), submit]),
        tools=tools,
        submit_name=submit_name,
        schema=schema,
        emit=emit,
        reasoner=reasoner,
        max_turns=max_turns,
    )
    emit("agent_started", agent=role)
    start = time.perf_counter()
    error = None
    result = None
    try:
        state = _AGENT.invoke(
            {
                "messages": [SystemMessage(prompt), HumanMessage(json.dumps(task))],
                "turns": 0,
                "result": None,
            },
            config={"run_name": role, "tags": ["adie", role], "recursion_limit": 40},
            context=runtime,
        )
        result = state["result"]
        if result is None:
            error = "no valid structured output within the turn limit"
    except Exception as exc:  # any provider failure must degrade, not stop the mission
        if not reasoner.is_llm:
            raise
        error = f"{type(exc).__name__}: {exc}"[:300]
    usage.add(runtime.usage)
    emit(
        "agent_finished",
        agent=role,
        ok=error is None,
        error=error,
        summary=(result or {}).get("summary") or (result or {}).get("rationale"),
        usage=runtime.usage.model_dump(),
        latency_ms=round((time.perf_counter() - start) * 1000, 2),
    )
    return result
