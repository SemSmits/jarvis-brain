"""Stand-ins for Claude and Home Assistant."""

import json


def text_events(*parts, stop="end_turn"):
    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    for part in parts:
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": part}}
    yield {"type": "content_block_stop", "index": 0}
    yield {"type": "message_delta", "delta": {"stop_reason": stop}}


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

    def __init__(self, *answers, error=None, review=None):
        self.answers = [list(a) for a in answers]
        self.error = error
        self.review = review
        self.requests = []
        self.prompts = []

    async def stream(self, accumulator, system, messages, tools, allow_tools=True, container=None):
        self.requests.append(
            {
                "system": "\n".join(block["text"] for block in system),
                "messages": json.loads(json.dumps(messages)),
                "tools": [tool["name"] for tool in tools],
                "allow_tools": allow_tools,
            }
        )
        if self.error:
            raise self.error
        for event in self.answers[min(len(self.requests), len(self.answers)) - 1]:
            if text := accumulator.feed(event):
                yield text

    async def structured(self, system, prompt, schema):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.review() if callable(self.review) else self.review


class FakeGuestMode:
    def __init__(self, on=False):
        self.on = on

    async def is_on(self):
        return self.on
