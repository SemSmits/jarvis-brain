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


def test_tool_input_is_parsed_and_may_be_empty():
    accumulator, _ = feed(tool_events(("HassTurnOn", {"name": "desk"}), ("x", {})))
    assert [block["input"] for block in accumulator.content] == [{"name": "desk"}, {}]


def test_thinking_keeps_its_signature_and_is_not_spoken():
    events = [
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "abc"}},
    ]
    accumulator, texts = feed(events)
    assert texts == []
    assert accumulator.content == [{"type": "thinking", "thinking": "hm", "signature": "abc"}]


def test_web_search_blocks_citations_and_container_are_kept():
    accumulator, _ = feed(
        [
            {"type": "message_start", "message": {}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "input": {}}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"query": "x"}'}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "web_search_tool_result", "content": [1]}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": "", "citations": None}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "citations_delta", "citation": {"url": "u"}}},
            {"type": "message_delta", "delta": {"stop_reason": "pause_turn", "container": {"id": "c1"}}},
        ]
    )
    assert accumulator.content[0]["input"] == {"query": "x"}
    assert accumulator.content[2]["citations"] == [{"url": "u"}]
    assert accumulator.container == "c1"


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


def test_request_has_web_tools_and_can_forbid_tools():
    request = Claude(None, Settings()).build_request([], [], [{"name": "x"}], allow_tools=False)
    assert [tool["name"] for tool in request["tools"]] == ["x", "web_search", "web_fetch"]
    assert request["tool_choice"] == {"type": "none"}


def test_plain_request():
    request = Claude(None, Settings(thinking=False, web=False)).build_request([], [], [])
    assert not {"tools", "thinking", "container"} & set(request)
