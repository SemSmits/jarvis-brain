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
        self._tool_json: dict[int, str] = {}

    def feed(self, event: dict[str, Any]) -> str | None:
        """Process one event and return new text, if any."""
        match event.get("type"):
            case "error":
                raise ClaudeError(event.get("error", {}).get("type", "unknown"))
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
        return None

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
            case "input_json_delta":
                self._tool_json[index] = self._tool_json.get(index, "") + delta["partial_json"]
        return None


class Claude:
    def __init__(self, http: Any, settings: Settings) -> None:
        self._http = http
        self._settings = settings

    def build_request(
        self, system: list[dict[str, Any]], messages: list[dict[str, Any]], tools: list[dict[str, Any]],
        allow_tools: bool = True,
    ) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._settings.model,
            "max_tokens": self._settings.max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": self._settings.effort},
            "stream": True,
        }
        if tools:
            request["tools"] = tools
            if not allow_tools:
                request["tool_choice"] = {"type": "none"}
        if self._settings.thinking:
            request["thinking"] = {"type": "adaptive"}
        return request

    async def stream(
        self,
        accumulator: MessageAccumulator,
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allow_tools: bool = True,
    ) -> AsyncIterator[str]:
        """Yield text as it arrives; the accumulator holds the full message afterwards."""
        headers = {"x-api-key": self._settings.anthropic_api_key, "anthropic-version": API_VERSION}
        body = self.build_request(system, messages, tools, allow_tools)
        async with self._http.stream("POST", API_URL, headers=headers, json=body) as response:
            if response.status_code != 200:
                detail = (await response.aread()).decode(errors="replace")
                raise ClaudeError(f"HTTP {response.status_code}: {detail[:300]}")
            async for event in iter_events(response.aiter_lines()):
                if text := accumulator.feed(event):
                    yield text
