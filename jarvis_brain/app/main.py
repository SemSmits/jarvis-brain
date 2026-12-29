"""HTTP server that Home Assistant's Ollama integration talks to."""

import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from .brain import answer, load_toolbox
from .claude import Claude
from .homeassistant import HomeAssistant
from .ollama import chat_chunk, model_info, split_messages
from .settings import Settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    import httpx  # Imported here so the routes can be tested without it.

    settings = Settings.load()
    async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=5)) as http:
        app.state.has_key = bool(settings.anthropic_api_key)
        app.state.llm = Claude(http, settings)
        app.state.home = HomeAssistant(http, os.environ.get("SUPERVISOR_TOKEN", ""))
        await load_toolbox(app.state.home)
        yield


async def root(request: Request) -> Response:
    return PlainTextResponse("Ollama is running")


async def version(request: Request) -> Response:
    return JSONResponse({"version": "0.12.0"})


async def tags(request: Request) -> Response:
    return JSONResponse({"models": [model_info()]})


async def show(request: Request) -> Response:
    return JSONResponse(
        {"details": model_info()["details"], "capabilities": ["completion", "tools"], "model_info": {}}
    )


async def pull(request: Request) -> Response:
    return JSONResponse({"status": "success"})


async def chat(request: Request) -> Response:
    body = await request.json()
    persona, history = split_messages(body.get("messages", []))
    if not history:
        return JSONResponse(chat_chunk("", done=True))
    state = request.app.state
    texts = answer(state.llm, state.home, state.has_key, persona, history)
    if body.get("stream") is False:
        return JSONResponse(chat_chunk("".join([text async for text in texts]), done=True))

    async def lines() -> AsyncIterator[str]:
        async for text in texts:
            yield json.dumps(chat_chunk(text)) + "\n"
        yield json.dumps(chat_chunk("", done=True)) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


ROUTES = [
    Route("/", root),
    Route("/api/version", version),
    Route("/api/tags", tags),
    Route("/api/show", show, methods=["POST"]),
    Route("/api/pull", pull, methods=["POST"]),
    Route("/api/chat", chat, methods=["POST"]),
]

app = Starlette(routes=ROUTES, lifespan=lifespan)
