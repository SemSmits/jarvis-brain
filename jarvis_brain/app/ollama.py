"""Translation between Ollama's chat format and Claude's."""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

MODEL_NAME = "jarvis:latest"


def model_info() -> dict[str, Any]:
    return {
        "name": MODEL_NAME,
        "model": MODEL_NAME,
        "modified_at": "2026-12-29T00:00:00Z",
        "size": 0,
        "digest": "jarvis",
        "details": {
            "parent_model": "",
            "format": "",
            "family": "jarvis",
            "families": ["jarvis"],
            "parameter_size": "",
            "quantization_level": "",
        },
    }


@dataclass(frozen=True)
class ChatRequest:
    """Home Assistant sends the whole conversation every time, also between tool calls."""

    persona: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    question: str = ""
    # What happened since the question: tool calls and their results.
    tail: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_names: dict[str, str] = field(default_factory=dict)


def parse_request(body: dict[str, Any]) -> ChatRequest:
    messages = body.get("messages") or []
    persona = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and m.get("content"))
    talk = [m for m in messages if m["role"] != "system"]
    asked = [i for i, m in enumerate(talk) if m["role"] == "user" and (m.get("content") or "").strip()]
    if not asked:
        return ChatRequest(persona)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in talk[: asked[-1]]
        if m["role"] in ("user", "assistant") and (m.get("content") or "").strip()
    ]
    while history and history[0]["role"] != "user":
        history.pop(0)

    tools, names = [], {}
    for tool in body.get("tools") or []:
        function = tool["function"]
        name = re.sub(r"[^a-zA-Z0-9_-]", "_", function["name"])[:64]
        names[name] = function["name"]
        schema = {"type": "object", "properties": {}, **(function.get("parameters") or {})}
        tools.append({"name": name, "description": function.get("description") or "", "input_schema": schema})
    return ChatRequest(persona, history, talk[asked[-1]]["content"], talk[asked[-1] + 1 :], tools, names)


def chat_chunk(text: str = "", tool_calls: list[tuple[str, dict]] | None = None, done: bool = False) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if tool_calls:
        message["tool_calls"] = [{"function": {"name": name, "arguments": args}} for name, args in tool_calls]
    chunk: dict[str, Any] = {
        "model": MODEL_NAME,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "message": message,
        "done": done,
    }
    if done:
        chunk["done_reason"] = "stop"
    return chunk
