"""Runs the real server and talks to it over HTTP, the way Home Assistant does."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest
import uvicorn
from app.brain import Brain
from app.main import ROUTES, is_allowed
from app.nightly import Nightly
from app.store import Store
from fakes import FakeClaude, FakeGuestMode, text_events, tool_events
from starlette.applications import Starlette


@pytest.fixture
def server(tmp_path):
    app = Starlette(routes=ROUTES)
    llm = FakeClaude(text_events("Goedenavond", " meneer"), review={"new": [], "again": [], "merge": []})

    # SQLite wants to be used from the thread that opened it, as in the app itself.
    async def start():
        store = Store(tmp_path / "x.db")
        app.state.brain = Brain(llm, store, FakeGuestMode(), True)
        app.state.nightly = Nightly(llm, store)

    class Lifespan:
        def __init__(self, _): ...
        async def __aenter__(self): await start()
        async def __aexit__(self, *_): ...

    app.router.lifespan_context = Lifespan
    instance = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    while not instance.started:
        time.sleep(0.01)
    yield llm, f"http://127.0.0.1:{instance.servers[0].sockets[0].getsockname()[1]}"
    instance.should_exit = True
    thread.join()


def call(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request) as response:
        return [json.loads(line) for line in response.read().splitlines()]


def ask(url, **extra):
    messages = [{"role": "system", "content": "Je bent Jarvis"}, {"role": "user", "content": "Hoi"}]
    return call(f"{url}/api/chat", {"model": "jarvis", "messages": messages, **extra})


def test_model_is_listed(server):
    assert call(f"{server[1]}/api/tags")[0]["models"][0]["model"] == "jarvis:latest"


def test_answer_is_streamed(server):
    chunks = ask(server[1], stream=True)
    assert [c["message"]["content"] for c in chunks] == ["Goedenavond", " meneer", ""]
    assert [c["done"] for c in chunks] == [False, False, True]


def test_answer_in_one_piece(server):
    assert ask(server[1], stream=False)[0]["message"]["content"] == "Goedenavond meneer"


def test_tool_calls_are_passed_on(server):
    llm, url = server
    llm.answers = [list(tool_events(("HassTurnOn", {"name": "desk"})))]
    message = ask(url, stream=True)[0]["message"]
    assert message["tool_calls"] == [{"function": {"name": "HassTurnOn", "arguments": {"name": "desk"}}}]


def test_memory_page(server):
    _, url = server
    ask(url)
    change = f"{url}/memory/change"
    call(change, {"action": "add", "text": "Drinkt thee", "sensitive": True})
    data = call(f"{url}/memory/data")[0]
    (memory,), (turn,) = data["memories"], data["turns"]
    assert memory["sensitive"] and turn["user_text"] == "Hoi"
    call(change, {"action": "edit", "id": memory["id"], "text": "Drinkt koffie"})
    assert call(f"{url}/memory/data")[0]["memories"][0]["text"] == "Drinkt koffie"
    call(change, {"action": "review"})
    call(change, {"action": "delete_memory", "id": memory["id"]})
    call(change, {"action": "delete_turn", "id": turn["id"]})
    data = call(f"{url}/memory/data")[0]
    assert data["memories"] == data["turns"] == [] and data["last_review"]
    with pytest.raises(urllib.error.HTTPError) as error:
        call(change, {"action": "add", "text": "wachtwoord: abc"})
    assert error.value.code == 400


def test_who_may_connect():
    assert is_allowed("172.30.32.2", "/memory/data")
    assert not is_allowed("172.30.32.1", "/memory/data")
    assert is_allowed("172.30.32.1", "/api/chat")
    assert not is_allowed("172.30.33.7", "/api/chat")
    assert not is_allowed("192.168.1.20", "/api/chat")
