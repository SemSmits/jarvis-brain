"""The memory page. Home Assistant shows it in its sidebar and takes care of the login."""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

from .store import SecretError

_LOGGER = logging.getLogger("jarvis")
_HTML = (Path(__file__).parent / "page.html").read_text()
_SECURITY = {
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'",
    "Cache-Control": "no-store",
}


async def show(request: Request) -> Response:
    return HTMLResponse(_HTML, headers=_SECURITY)


async def data(request: Request) -> Response:
    store = request.app.state.brain.store
    return JSONResponse(
        {
            "memories": [asdict(memory) for memory in store.memories()],
            "turns": [asdict(turn) for turn in store.turns(200)],
            "last_review": store.get("last_review_at"),
            "guest_mode": await request.app.state.brain.guest_mode.is_on(),
        },
        headers={"Cache-Control": "no-store"},
    )


async def change(request: Request) -> Response:
    """One address for all changes: {"action": ..., ...}."""
    if "application/json" not in request.headers.get("content-type", ""):
        return JSONResponse({"error": "json only"}, status_code=415)
    body: dict[str, Any] = await request.json()
    store = request.app.state.brain.store
    try:
        match body.get("action"):
            case "add":
                store.add_memory(body["text"], sensitive=bool(body.get("sensitive")), explicit=True)
            case "edit":
                store.edit_memory(int(body["id"]), body["text"])
            case "delete_memory":
                store.forget(memory_ids=[int(body["id"])])
            case "delete_turn":
                store.forget(turn_ids=[int(body["id"])])
            case "review":
                await request.app.state.nightly.run()
            case _:
                return JSONResponse({"error": "Onbekende actie."}, status_code=400)
    except SecretError:
        return JSONResponse(
            {"error": "Dit lijkt op een wachtwoord, pincode of bankgegeven. Dat bewaart Jarvis nooit."}, status_code=400
        )
    except (KeyError, TypeError, ValueError):
        return JSONResponse({"error": "Dit kan niet worden opgeslagen."}, status_code=400)
    except Exception as err:  # noqa: BLE001
        _LOGGER.error("page action failed: %s", type(err).__name__)
        return JSONResponse({"error": "Dat lukte niet. Probeer het zo nog eens."}, status_code=502)
    return JSONResponse({"ok": True})


ROUTES = [
    Route("/memory", show),
    Route("/memory/data", data),
    Route("/memory/change", change, methods=["POST"]),
]
