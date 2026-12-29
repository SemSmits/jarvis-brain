import asyncio
from types import SimpleNamespace

from app.homeassistant import GuestMode


class FakeHttp:
    def __init__(self, *replies):
        self.replies = list(replies)

    async def get(self, url, headers, timeout):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, state = reply
        return SimpleNamespace(status_code=status, json=lambda: {"state": state})


def answers(*replies):
    mode = GuestMode(FakeHttp(*replies), "token", "input_boolean.x")

    async def ask():
        return [await mode.is_on() for _ in replies]

    return asyncio.run(ask())


def test_switch():
    assert answers((200, "on"), (200, "off"), (200, "unavailable")) == [True, False, True]


def test_no_switch_means_no_guests():
    assert answers((404, None)) == [False]


def test_unknown_means_guests_until_it_answered_once():
    assert answers(OSError(), (200, "off"), OSError(), (500, None)) == [True, False, False, False]
