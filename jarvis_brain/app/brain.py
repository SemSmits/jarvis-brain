"""Answers one conversation turn."""

import logging
import time
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from .agent import run_agent
from .homeassistant import Toolbox

_LOGGER = logging.getLogger("jarvis")

NO_KEY = "Ik heb nog geen Claude-sleutel, meneer. Die kunt u invullen bij de instellingen van mijn app."
FAILED = "Excuses, meneer, mijn verbinding hapert even. Probeert u het zo nog eens."


def build_system(persona: str, toolbox: Toolbox, now: datetime) -> list[dict[str, Any]]:
    """Stable text first and cached; the clock last, so it does not break the cache."""
    stable = "\n\n".join(part for part in (persona, toolbox.instructions) if part)
    clock = {"type": "text", "text": f"Current local date and time: {now:%A %Y-%m-%d %H:%M}"}
    if not stable:
        return [clock]
    return [{"type": "text", "text": stable, "cache_control": {"type": "ephemeral"}}, clock]


async def answer(
    llm: Any, home: Any, has_key: bool, persona: str, history: list[dict[str, Any]]
) -> AsyncIterator[str]:
    """Yield the answer. Always says something, also when things go wrong."""
    if not has_key:
        yield NO_KEY
        return
    start = time.monotonic()
    first: float | None = None
    try:
        toolbox = await load_toolbox(home)
        system = build_system(persona, toolbox, datetime.now())
        async for text in run_agent(llm, home, system, history, toolbox.tools):
            first = first or time.monotonic() - start
            yield text
    except Exception as err:  # noqa: BLE001
        _LOGGER.error("No answer: %s: %s", type(err).__name__, err)
        yield FAILED if first is None else f" {FAILED}"
        return
    if first is None:
        yield FAILED
        return
    # Timings only: what was said never goes into the log.
    _LOGGER.info("first words %.2f s, total %.2f s", first, time.monotonic() - start)


async def load_toolbox(home: Any) -> Toolbox:
    """Without Home Assistant the brain can still talk."""
    try:
        return await home.toolbox()
    except Exception as err:  # noqa: BLE001
        _LOGGER.warning("No tools from Home Assistant: %s: %s", type(err).__name__, err)
        return Toolbox()
