"""HTTP server for Home Assistant: the Ollama integration and the memory page."""

import asyncio
import contextlib
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from . import page
from .brain import Brain
from .claude import Claude
from .homeassistant import GuestMode
from .nightly import Nightly
from .ollama import chat_chunk, model_info, parse_request
from .settings import DATABASE_PATH, Settings
from .store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

# Home Assistant's login page forwards from this address; nobody else may open the memory page.
INGRESS_HOST = "172.30.32.2"
# Home Assistant itself. Other apps live in 172.30.33.x and have no business here.
HOME_ASSISTANT_NETWORK = "172.30.32."


def is_allowed(host: str, path: str) -> bool:
    if path.startswith("/memory"):
        return host == INGRESS_HOST
    return host.startswith(HOME_ASSISTANT_NETWORK) or host == "127.0.0.1"


class OnlyHomeAssistant:
    def __init__(self, app: object) -> None:
        self._app = app

    async def __call__(self, scope: dict, receive: object, send: object) -> None:
        if scope["type"] == "http" and not is_allowed((scope.get("client") or ("",))[0], scope["path"]):
            await PlainTextResponse("Forbidden", status_code=403)(scope, receive, send)
            return
        await self._app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: Starlette) -> AsyncIterator[None]:
    import httpx  # Imported here so everything else can be tested without it.

    settings = Settings.load()
    store = Store(DATABASE_PATH)
    async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=5)) as http:
        claude = Claude(http, settings)
        guest_mode = GuestMode(http, os.environ.get("SUPERVISOR_TOKEN", ""), settings.guest_mode_entity)
        app.state.brain = Brain(claude, store, guest_mode, bool(settings.anthropic_api_key))
        app.state.nightly = Nightly(claude, store)
        task = asyncio.create_task(app.state.nightly.loop()) if settings.anthropic_api_key else None
        yield
        if task:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    store.close()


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
    chat_request = parse_request(body)
    if not chat_request.question:
        return JSONResponse(chat_chunk(done=True))
    parts = request.app.state.brain.respond(chat_request)
    if body.get("stream") is False:
        text, calls = "", None
        async for part in parts:
            if isinstance(part, str):
                text += part
            else:
                calls = part
        return JSONResponse(chat_chunk(text, calls, done=True))

    async def lines() -> AsyncIterator[str]:
        async for part in parts:
            chunk = chat_chunk(part) if isinstance(part, str) else chat_chunk(tool_calls=part)
            yield json.dumps(chunk) + "\n"
        yield json.dumps(chat_chunk(done=True)) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


ROUTES = [
    Route("/", root),
    Route("/api/version", version),
    Route("/api/tags", tags),
    Route("/api/show", show, methods=["POST"]),
    Route("/api/pull", pull, methods=["POST"]),
    Route("/api/chat", chat, methods=["POST"]),
    *page.ROUTES,
]

app = Starlette(routes=ROUTES, middleware=[Middleware(OnlyHomeAssistant)], lifespan=lifespan)
