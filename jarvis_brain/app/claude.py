"""Streaming client for the Claude Messages API."""

import json
from collections.abc import AsyncIterator
from typing import Any

from .settings import Settings

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class ClaudeError(Exception):
    """Claude could not answer."""


async def iter_events(lines: AsyncIterator[str]) -> AsyncIterator[dict[str, Any]]:
    """Yield the JSON payload of every server-sent event."""
    async for line in lines:
        if line.startswith("data:"):
            yield json.loads(line[5:].strip())


class MessageAccumulator:
    """Rebuilds the full message, which the next request has to contain unchanged."""

    def __init__(self) -> None:
        self.content: list[dict[str, Any]] = []
        self.stop_reason: str | None = None
        self.container: str | None = None
        self._tool_json: dict[int, str] = {}

    def feed(self, event: dict[str, Any]) -> str | None:
        """Process one event and return new text, if any."""
        match event.get("type"):
            case "error":
                raise ClaudeError(event.get("error", {}).get("type", "unknown"))
            case "message_start":
                self._read_container(event["message"])
            case "content_block_start":
                self.content.append(dict(event["content_block"]))
            case "content_block_delta":
                return self._apply_delta(event["index"], event["delta"])
            case "content_block_stop":
                index = event["index"]
                if index in self._tool_json:
                    self.content[index]["input"] = json.loads(self._tool_json.pop(index) or "{}")
            case "message_delta":
                self.stop_reason = event["delta"].get("stop_reason") or self.stop_reason
                self._read_container(event["delta"])
        return None

    def _read_container(self, source: dict[str, Any]) -> None:
        """Claude's sandbox, needed to continue when it ran code."""
        if container := source.get("container"):
            self.container = container["id"]

    def _apply_delta(self, index: int, delta: dict[str, Any]) -> str | None:
        block = self.content[index]
        match delta["type"]:
            case "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
                return delta["text"]
            case "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
            case "signature_delta":
                block["signature"] = block.get("signature", "") + delta["signature"]
            case "citations_delta":
                block["citations"] = [*(block.get("citations") or []), delta["citation"]]
            case "input_json_delta":
                self._tool_json[index] = self._tool_json.get(index, "") + delta["partial_json"]
        return None


def web_tools(country: str) -> list[dict[str, Any]]:
    """Search, read pages and run code; Claude runs these itself."""
    location = {"type": "approximate", "country": country} if country else None
    search = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}
    if location:
        search["user_location"] = location
    return [search, {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 5, "max_content_tokens": 20000}]


class Claude:
    def __init__(self, http: Any, settings: Settings) -> None:
        self._http = http
        self._settings = settings
        self._headers = {"x-api-key": settings.anthropic_api_key, "anthropic-version": API_VERSION}

    def build_request(
        self,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_tools: bool = True,
        container: str | None = None,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": self._settings.max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": self._settings.effort},
            "stream": True,
        }
        if self._settings.web:
            tools = [*tools, *web_tools(self._settings.country)]
        if tools:
            request["tools"] = tools
            if not allow_tools:
                request["tool_choice"] = {"type": "none"}
        if self._settings.thinking:
            request["thinking"] = {"type": "adaptive"}
        if container:
            request["container"] = container
        return request

    async def stream(
        self,
        accumulator: MessageAccumulator,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_tools: bool = True,
        container: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield text as it arrives; the accumulator holds the full message afterwards."""
        body = self.build_request(system, messages, tools, allow_tools, container)
        async with self._http.stream("POST", API_URL, headers=self._headers, json=body) as response:
            if response.status_code != 200:
                await response.aread()
                raise ClaudeError(_problem(response))
            async for event in iter_events(response.aiter_lines()):
                if text := accumulator.feed(event):
                    yield text

    async def structured(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Ask the nightly model for an answer in a fixed shape."""
        body = {
            "model": self._settings.nightly_model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"format": {"type": "json_schema", "schema": schema}},
        }
        response = await self._http.post(API_URL, headers=self._headers, json=body, timeout=300)
        if response.status_code != 200:
            raise ClaudeError(_problem(response))
        message = response.json()
        if message.get("stop_reason") != "end_turn":
            raise ClaudeError(f"stopped early: {message.get('stop_reason')}")
        return json.loads("".join(b["text"] for b in message["content"] if b["type"] == "text"))


def _problem(response: Any) -> str:
    """Status and error message; Claude's errors describe the request, not the conversation."""
    try:
        detail = response.json()["error"]["message"]
    except Exception:  # noqa: BLE001
        detail = ""
    return f"HTTP {response.status_code}: {detail[:200]}"
