"""Home Assistant's Assist tools, through its MCP server."""

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

MCP_URL = "http://supervisor/core/api/mcp/assist"
PROTOCOL_VERSION = "2025-06-18"
CACHE_SECONDS = 60


class HomeAssistantError(Exception):
    """Home Assistant refused or did not understand a request."""


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool = False


@dataclass(frozen=True)
class Toolbox:
    """Tools in Claude's format, and the instructions that belong to them."""

    tools: list[dict[str, Any]] = field(default_factory=list)
    instructions: str = ""


def parse_reply(content_type: str, body: str) -> dict[str, Any]:
    """Return the JSON-RPC reply from a plain JSON or an event-stream response."""
    if "text/event-stream" in content_type:
        for line in body.splitlines():
            if line.startswith("data:"):
                message = json.loads(line[5:].strip())
                if "result" in message or "error" in message:
                    return message
        raise HomeAssistantError("empty event stream")
    return json.loads(body)


def claude_tool_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:64]


class HomeAssistant:
    def __init__(self, http: Any, token: str, url: str = MCP_URL) -> None:
        self._http = http
        self._url = url
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
        }
        self._request_id = 0
        self._names: dict[str, str] = {}
        self._toolbox: Toolbox | None = None
        self._loaded_at = 0.0
        self._refresh: asyncio.Task | None = None

    async def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._request_id += 1
        body = {"jsonrpc": "2.0", "id": self._request_id, "method": method, "params": params or {}}
        response = await self._http.post(self._url, headers=self._headers, json=body)
        if response.status_code != 200:
            raise HomeAssistantError(f"{method}: HTTP {response.status_code}")
        reply = parse_reply(response.headers.get("content-type", ""), response.text)
        if "error" in reply:
            raise HomeAssistantError(f"{method}: {reply['error'].get('message', 'unknown error')}")
        return reply["result"]

    async def _load(self) -> Toolbox:
        await self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "jarvis-brain", "version": "0"},
            },
        )
        listed, instructions = await asyncio.gather(self._request("tools/list"), self._instructions())
        names = {claude_tool_name(tool["name"]): tool["name"] for tool in listed["tools"]}
        tools = [
            {
                "name": claude_tool_name(tool["name"]),
                "description": tool.get("description") or "",
                "input_schema": tool["inputSchema"],
            }
            for tool in listed["tools"]
        ]
        self._names = names
        self._toolbox = Toolbox(tools, instructions)
        self._loaded_at = time.monotonic()
        return self._toolbox

    async def _instructions(self) -> str:
        prompts = (await self._request("prompts/list")).get("prompts", [])
        if not prompts:
            return ""
        prompt = await self._request("prompts/get", {"name": prompts[0]["name"]})
        return "\n".join(m["content"].get("text", "") for m in prompt["messages"])

    async def toolbox(self) -> Toolbox:
        """Return the tools at once when known, and refresh old ones in the background."""
        if self._toolbox is None:
            return await self._load()
        stale = time.monotonic() - self._loaded_at > CACHE_SECONDS
        if stale and (self._refresh is None or self._refresh.done()):
            self._refresh = asyncio.create_task(self._refresh_quietly())
        return self._toolbox

    async def _refresh_quietly(self) -> None:
        try:
            await self._load()
        except Exception:  # noqa: BLE001 - keep using the known tools
            self._loaded_at = time.monotonic()

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run a tool. Failures come back as a result, so the model can react."""
        try:
            result = await self._request(
                "tools/call", {"name": self._names.get(name, name), "arguments": arguments}
            )
        except Exception as err:  # noqa: BLE001
            return ToolResult(f"{type(err).__name__}: {err}", is_error=True)
        text = "\n".join(part.get("text", "") for part in result.get("content", []))
        return ToolResult(text or "ok", bool(result.get("isError")))
