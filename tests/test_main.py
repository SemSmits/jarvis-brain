"""Runs the real server and talks to it over HTTP, the way Home Assistant does."""

import json
import threading
import time
import urllib.request

import pytest
import uvicorn
from app.brain import FAILED, NO_KEY
from app.main import ROUTES
from fakes import FakeClaude, FakeHome, text_events
from starlette.applications import Starlette


@pytest.fixture
def server():
    app = Starlette(routes=ROUTES)
    app.state.has_key = True
    app.state.llm = FakeClaude(text_events("Goedenavond", " meneer"))
    app.state.home = FakeHome()
    instance = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    while not instance.started:
        time.sleep(0.01)
    port = instance.servers[0].sockets[0].getsockname()[1]
    yield app, f"http://127.0.0.1:{port}"
    instance.should_exit = True
    thread.join()


def call(url, body=None):
    data = json.dumps(body).encode() if body is not None else None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(url, data=data)) as response:
        return [json.loads(line) for line in response.read().splitlines()]


def ask(url, **extra):
    messages = [{"role": "system", "content": "Je bent Jarvis"}, {"role": "user", "content": "Hoi"}]
    return call(f"{url}/api/chat", {"model": "jarvis", "messages": messages, **extra})


def spoken(chunks):
    return "".join(c["message"]["content"] for c in chunks)


def test_model_is_listed(server):
    assert call(f"{server[1]}/api/tags")[0]["models"][0]["model"] == "jarvis:latest"


def test_answer_is_streamed(server):
    app, url = server
    chunks = ask(url, stream=True)
    assert [c["message"]["content"] for c in chunks] == ["Goedenavond", " meneer", ""]
    assert [c["done"] for c in chunks] == [False, False, True]
    system = app.state.llm.requests[0]["system"]
    assert system[0]["text"] == "Je bent Jarvis\n\nLamp: desk"
    assert "cache_control" not in system[1]


def test_answer_in_one_piece(server):
    assert spoken(ask(server[1], stream=False)) == "Goedenavond meneer"


def test_missing_key_is_said_out_loud(server):
    server[0].state.has_key = False
    assert spoken(ask(server[1])) == NO_KEY


def test_claude_down_gives_an_apology(server):
    server[0].state.llm = FakeClaude(error=RuntimeError("boom"))
    assert spoken(ask(server[1])) == FAILED


def test_home_assistant_down_still_answers(server):
    server[0].state.home = FakeHome(error=RuntimeError("down"))
    assert spoken(ask(server[1])) == "Goedenavond meneer"


def test_conversation_is_never_logged(server, caplog):
    caplog.set_level("INFO")
    ask(server[1])
    assert "Goedenavond" not in caplog.text and "Hoi" not in caplog.text
