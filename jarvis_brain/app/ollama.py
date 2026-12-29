"""Translation between Ollama's chat format and Claude's."""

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


def split_messages(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Return the system text and a history that Claude accepts."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system" and m.get("content"))
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in messages
        if m["role"] in ("user", "assistant") and (m.get("content") or "").strip()
    ]
    while history and history[0]["role"] != "user":
        history.pop(0)
    return system, history


def chat_chunk(text: str, done: bool = False) -> dict[str, Any]:
    chunk: dict[str, Any] = {
        "model": MODEL_NAME,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "message": {"role": "assistant", "content": text},
        "done": done,
    }
    if done:
        chunk["done_reason"] = "stop"
    return chunk
