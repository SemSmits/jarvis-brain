"""The loop between Claude and the tools."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from .claude import MessageAccumulator

MAX_ROUNDS = 8


def sendable(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Claude refuses empty text blocks in a request."""
    return [block for block in content if block["type"] != "text" or block.get("text", "").strip()]


async def run_agent(
    llm: Any, home: Any, system: list[dict[str, Any]], messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> AsyncIterator[str]:
    """Yield the answer as it is written, running tools in between."""
    messages = list(messages)
    spoke = False
    for round_number in range(MAX_ROUNDS):
        # The last round may not use tools, so it has to end with an answer.
        allow_tools = round_number < MAX_ROUNDS - 1
        answer = MessageAccumulator()
        first_text = True
        async for text in llm.stream(answer, system, messages, tools, allow_tools):
            if first_text and spoke:
                yield " "
            first_text = False
            spoke = True
            yield text

        calls = [block for block in answer.content if block["type"] == "tool_use"]
        if answer.stop_reason != "tool_use" or not calls:
            return

        results = await asyncio.gather(*(home.call(call["name"], call["input"]) for call in calls))
        messages.append({"role": "assistant", "content": sendable(answer.content)})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call["id"],
                        "content": result.text,
                        "is_error": result.is_error,
                    }
                    for call, result in zip(calls, results, strict=True)
                ],
            }
        )
