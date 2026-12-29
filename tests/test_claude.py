import asyncio

import pytest
from app.claude import Claude, ClaudeError, MessageAccumulator, iter_events
from app.settings import Settings
from fakes import text_events, tool_events


def feed(events):
    accumulator = MessageAccumulator()
    return accumulator, [text for e in events if (text := accumulator.feed(e))]


def test_text_is_passed_on_and_kept():
    accumulator, texts = feed(text_events("Goede", "navond"))
    assert texts == ["Goede", "navond"]
    assert accumulator.content == [{"type": "text", "text": "Goedenavond"}]
    assert accumulator.stop_reason == "end_turn"


def test_tool_input_is_parsed():
    accumulator, texts = feed(tool_events(("HassTurnOn", {"name": "desk"})))
    assert texts == []
    assert accumulator.content[0]["input"] == {"name": "desk"}


def test_tool_without_input_gets_empty_object():
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": ""}},
        {"type": "content_block_stop", "index": 0},
    ]
    assert feed(events)[0].content[0]["input"] == {}


def test_thinking_keeps_its_signature_and_is_not_spoken():
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "abc"}},
    ]
    accumulator, texts = feed(events)
    assert texts == []
    assert accumulator.content == [{"type": "thinking", "thinking": "hm", "signature": "abc"}]


def test_error_event_raises():
    with pytest.raises(ClaudeError, match="overloaded_error"):
        feed([{"type": "error", "error": {"type": "overloaded_error"}}])


def test_iter_events_skips_other_lines():
    async def lines():
        for line in ["event: ping", 'data: {"type": "ping"}', "", ": comment"]:
            yield line

    async def collect():
        return [e async for e in iter_events(lines())]

    assert asyncio.run(collect()) == [{"type": "ping"}]


def test_last_round_keeps_tools_but_forbids_them():
    request = Claude(None, Settings()).build_request([], [], [{"name": "x"}], allow_tools=False)
    assert request["tools"] == [{"name": "x"}]
    assert request["tool_choice"] == {"type": "none"}


def test_request_without_tools_or_thinking():
    request = Claude(None, Settings(thinking=False)).build_request([], [], [])
    assert "tools" not in request
    assert "thinking" not in request
