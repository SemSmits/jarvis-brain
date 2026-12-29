# Speed test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** A bare brain that answers and controls devices, to measure whether an extra hop is fast enough for voice.

**Architecture:** A Home Assistant app that looks like an Ollama server. Home Assistant sends the conversation, the brain streams Claude's answer back and uses the Assist tools through Home Assistant's MCP server.

**Tech Stack:** Python 3.13, Starlette, httpx, pytest.

**Spec:** the approved design document (kept outside this public repository).

## Global Constraints

- On average at most 0.5 s slower to the first words than the built-in Claude agent, same model and settings.
- Never log what was said, only timings.
- No personal data, keys or conversations in the repository.
- The app opens no port on the local network.
- Only entities exposed to Assist can be controlled.

## Review Focus

- No API key set yet: say so in a sentence instead of failing silently.
- Claude or Home Assistant is unreachable: spoken apology, no stack trace.
- A tool fails: the model gets the error and can react to it.
- The model keeps calling tools: stop after 8 rounds.
- History starts with an assistant message or has empty messages: still a valid Claude request.

## Tasks

- [ ] **1. Claude stream** (`app/claude.py`, `tests/test_claude.py`): `iter_events(lines)`, `MessageAccumulator.feed(event) -> str | None` with `.content` and `.stop_reason`; keeps thinking signatures and tool input.
- [ ] **2. Home Assistant tools** (`app/homeassistant.py`, `tests/test_homeassistant.py`): `HomeAssistant.toolbox() -> Toolbox`, `HomeAssistant.call(name, arguments) -> ToolResult`; JSON and SSE replies, cached toolbox refreshed in the background.
- [ ] **3. Agent loop** (`app/agent.py`, `tests/test_agent.py`): `run_agent(llm, home, system, messages) -> AsyncIterator[str]`; parallel tool calls, max 8 rounds.
- [ ] **4. Ollama endpoint** (`app/main.py`, `app/ollama.py`, `tests/test_ollama.py`, `tests/test_main.py`): `/api/tags`, `/api/show`, `/api/pull`, `/api/chat`.
- [ ] **5. Packaging** (`config.yaml`, `Dockerfile`, `repository.yaml`, CI).
- [ ] **6. Measure**: same questions on both agents, compare time to first words and total time.
