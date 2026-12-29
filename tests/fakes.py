"""Stand-ins for Claude and Home Assistant."""

import json

from app.homeassistant import Toolbox, ToolResult


def text_events(*parts):
    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    for part in parts:
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}}
    yield {"type": "content_block_stop", "index": 0}
    yield {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}


def tool_events(*calls):
    for index, (name, arguments) in enumerate(calls):
        block = {"type": "tool_use", "id": f"call{index}", "name": name, "input": {}}
        yield {"type": "content_block_start", "index": index, "content_block": block}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(arguments)}
        yield {"type": "content_block_delta", "index": index, "delta": delta}
        yield {"type": "content_block_stop", "index": index}
    yield {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}


class FakeClaude:
    """Plays back scripted answers; the last one repeats."""

    def __init__(self, *answers, error=None):
        self.answers = [list(a) for a in answers]
        self.error = error
        self.requests = []

    async def stream(self, accumulator, system, messages, tools, allow_tools=True):
        self.requests.append(
            {"system": system, "messages": list(messages), "tools": tools, "allow_tools": allow_tools}
        )
        if self.error:
            raise self.error
        events = self.answers[min(len(self.requests), len(self.answers)) - 1]
        for event in events:
            if text := accumulator.feed(event):
                yield text


class FakeHome:
    def __init__(self, result=ToolResult("done"), error=None):
        self.result = result
        self.error = error
        self.calls = []

    async def toolbox(self):
        if self.error:
            raise self.error
        return Toolbox([{"name": "HassTurnOn", "description": "", "input_schema": {}}], "Lamp: desk")

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        return self.result
