import asyncio
import json
from types import SimpleNamespace

from app.homeassistant import HomeAssistant, parse_reply

REPLIES = {
    "initialize": {"protocolVersion": "2025-06-18"},
    "tools/list": {"tools": [{"name": "Hass.TurnOn", "description": "On", "inputSchema": {"type": "object"}}]},
    "prompts/list": {"prompts": [{"name": "Assist"}]},
    "prompts/get": {"messages": [{"role": "assistant", "content": {"type": "text", "text": "Lamp: desk"}}]},
    "tools/call": {"content": [{"type": "text", "text": "done"}], "isError": False},
}


class FakeHttp:
    def __init__(self, status=200):
        self.status = status
        self.requests = []

    async def post(self, url, headers, json):
        self.requests.append(json)
        return SimpleNamespace(
            status_code=self.status,
            headers={"content-type": "application/json"},
            text=dumps({"jsonrpc": "2.0", "id": json["id"], "result": REPLIES[json["method"]]}),
        )


dumps = json.dumps


def test_toolbox_is_loaded_once_and_translated():
    async def scenario():
        http = FakeHttp()
        home = HomeAssistant(http, "token")
        toolbox = await home.toolbox()
        count = len(http.requests)
        assert await home.toolbox() is toolbox
        assert len(http.requests) == count
        return toolbox

    toolbox = asyncio.run(scenario())
    assert toolbox.tools == [{"name": "Hass_TurnOn", "description": "On", "input_schema": {"type": "object"}}]
    assert toolbox.instructions == "Lamp: desk"


def test_call_uses_the_original_name():
    async def scenario():
        http = FakeHttp()
        home = HomeAssistant(http, "token")
        await home.toolbox()
        result = await home.call("Hass_TurnOn", {"name": "desk"})
        assert http.requests[-1]["params"] == {"name": "Hass.TurnOn", "arguments": {"name": "desk"}}
        return result

    result = asyncio.run(scenario())
    assert (result.text, result.is_error) == ("done", False)


def test_failed_call_becomes_a_result():
    result = asyncio.run(HomeAssistant(FakeHttp(status=500), "token").call("x", {}))
    assert result.is_error
    assert "500" in result.text


def test_event_stream_reply():
    body = 'event: message\ndata: {"jsonrpc":"2.0","method":"note"}\n\ndata: {"id":1,"result":{"ok":1}}\n'
    assert parse_reply("text/event-stream", body)["result"] == {"ok": 1}
