import asyncio
import json
import logging

import pytest
from app.brain import FAILED, MAX_ROUNDS, NO_KEY, Brain
from app.ollama import parse_request
from app.store import Store
from fakes import FakeClaude, FakeGuestMode, text_events, tool_events

HA_TOOL = {"type": "function", "function": {"name": "light.set", "description": "Light", "parameters": {"type": "object"}}}


@pytest.fixture
def store():
    return Store(":memory:")


def make(store, *answers, guest=False, **kwargs):
    return Brain(FakeClaude(*answers, **kwargs), store, FakeGuestMode(guest), True)


def body(question, before=(), tail=()):
    system = [{"role": "system", "content": "Je bent Jarvis"}]
    return {"messages": [*system, *before, {"role": "user", "content": question}, *tail], "tools": [HA_TOOL]}


def respond(brain, *args, **kwargs):
    async def collect():
        return [part async for part in brain.respond(parse_request(body(*args, **kwargs)))]

    parts = asyncio.run(collect())
    text = "".join(part for part in parts if isinstance(part, str))
    calls = [part for part in parts if not isinstance(part, str)]
    return text, calls[0] if calls else None


def call_message(*calls):
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]}


def result_message(data="ok", error=False):
    return {"role": "tool", "content": json.dumps({"data": data, "error": error})}


def test_answer_is_given_and_stored(store):
    assert respond(make(store, text_events("Dag", " meneer")), "Hoi") == ("Dag meneer", None)
    (turn,) = store.turns()
    assert (turn.user_text, turn.reply) == ("Hoi", "Dag meneer")


def test_home_assistant_runs_the_tools(store):
    brain = make(store, tool_events(("light_set", {"a": 1}), ("light_set", {"a": 2})), text_events("Klaar"))
    text, calls = respond(brain, "Lamp aan")
    assert calls == [("light.set", {"a": 1}), ("light.set", {"a": 2})]
    assert store.turns() == []
    tail = [call_message(*calls), result_message(), result_message("kapot", True)]
    assert respond(brain, "Lamp aan", tail=tail) == ("Klaar", None)
    results = brain.llm.requests[1]["messages"][-1]["content"]
    assert [(r["tool_use_id"], r["is_error"]) for r in results] == [("call0", False), ("call1", True)]
    assert store.turns()[0].reply == "Klaar"


def test_two_rounds_of_tools(store):
    call = ("light_set", {})
    brain = make(store, tool_events(call), tool_events(call), text_events("Klaar"))
    respond(brain, "x")
    tail = [call_message(("light.set", {})), result_message("een")]
    respond(brain, "x", tail=tail)
    tail += [call_message(("light.set", {})), result_message("twee")]
    assert respond(brain, "x", tail=tail)[0] == "Klaar"
    messages = brain.llm.requests[2]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    assert "twee" in messages[-1]["content"][0]["content"]


def test_own_and_home_assistant_tools_together(store):
    calls = [("memory_remember", {"text": "Houdt van thee", "sensitive": False}), ("light_set", {})]
    brain = make(store, tool_events(*calls), text_events("Genoteerd"))
    assert respond(brain, "x")[1] == [("light.set", {})]
    respond(brain, "x", tail=[call_message(("light.set", {})), result_message()])
    results = brain.llm.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["call0", "call1"]
    assert store.memories()[0].explicit


def test_restart_between_call_and_result(store):
    respond(make(store, tool_events(("light_set", {}))), "Lamp aan")
    brain = make(store, text_events("Klaar"))
    tail = [call_message(("light.set", {"a": 1}), ("light.set", {"a": 2})), result_message(), result_message()]
    assert respond(brain, "Lamp aan", tail=tail)[0] == "Klaar"
    _, assistant, results = brain.llm.requests[0]["messages"]
    assert [b["id"] for b in assistant["content"]] == [r["tool_use_id"] for r in results["content"]]
    assert assistant["content"][0]["name"] == "light_set"


def test_endless_tool_calls_stop(store):
    brain = make(store, tool_events(("memory_search", {"query": "x"})))
    respond(brain, "x")
    assert [r["allow_tools"] for r in brain.llm.requests] == [True] * (MAX_ROUNDS - 1) + [False]


def test_paused_search_continues(store):
    brain = make(store, text_events("Even zoeken.", stop="pause_turn"), text_events("Gevonden."))
    assert respond(brain, "x")[0] == "Even zoeken. Gevonden."


def test_memories_and_earlier_conversations_are_added(store):
    store.add_memory("Houdt van thee")
    store.add_memory("Had griep", sensitive=True, explicit=True)
    brain = make(store, text_events("Dag"))
    respond(brain, "Eerste gesprek")
    respond(brain, "Nieuw gesprek")
    system = brain.llm.requests[1]["system"]
    assert "Houdt van thee (once)" in system
    assert "Had griep (sensitive)" in system
    assert "Eerste gesprek" in system


def test_follow_up_belongs_to_the_same_conversation(store):
    brain = make(store, text_events("Dag"))
    respond(brain, "Een")
    before = [{"role": "user", "content": "Een"}, {"role": "assistant", "content": "Dag"}]
    respond(brain, "Twee", before=before)
    assert len({turn.conversation_id for turn in store.turns()}) == 1
    assert "Een" not in brain.llm.requests[1]["system"].split("What you know")[1]


def test_forget_does_not_store_the_request_itself(store):
    memory = store.add_memory("Houdt van olijven")
    arguments = {"memory_ids": [memory], "conversation_ids": [], "search_words": ["olijven"]}
    respond(make(store, tool_events(("memory_forget", arguments)), text_events("Vergeten")), "Vergeet die olijven")
    assert store.memories() == [] and store.turns() == []


def test_between_us_also_covers_what_follows(store):
    brain = make(store, text_events("Oei"), tool_events(("memory_keep_private", {})), text_events("Uiteraard"))
    respond(brain, "Iets geheims")
    before = [{"role": "user", "content": "Iets geheims"}, {"role": "assistant", "content": "Oei"}]
    respond(brain, "Dit blijft tussen ons", before=before)
    before += [{"role": "user", "content": "Dit blijft tussen ons"}, {"role": "assistant", "content": "Uiteraard"}]
    respond(brain, "En nog iets", before=before)
    assert store.turns() == []


def test_secret_is_refused_and_not_stored(store):
    call = ("memory_remember", {"text": "De pincode is 1234", "sensitive": True})
    brain = make(store, tool_events(call), text_events("Dat bewaar ik niet"))
    respond(brain, "Onthoud dat mijn pincode 1234 is")
    assert brain.llm.requests[1]["messages"][-1]["content"][0]["is_error"]
    assert store.memories() == [] and store.turns() == []


def test_guest_mode_learns_and_reveals_nothing(store):
    store.add_memory("Houdt van thee")
    brain = make(store, text_events("Dag"), guest=True)
    respond(brain, "Hoi")
    request = brain.llm.requests[0]
    assert "thee" not in request["system"]
    assert request["tools"] == ["light_set"]
    assert store.turns() == []


def test_failures_are_said_out_loud_and_not_logged_with_content(store, caplog):
    caplog.set_level(logging.INFO)
    assert respond(make(store, error=RuntimeError("geheime tekst")), "Hoi")[0] == FAILED
    assert "geheime tekst" not in caplog.text
    assert store.turns() == []


def test_conversation_is_never_logged(store, caplog):
    caplog.set_level(logging.INFO)
    respond(make(store, text_events("Goedenavond")), "Hoi daar")
    assert "Goedenavond" not in caplog.text and "Hoi daar" not in caplog.text


def test_missing_key(store):
    assert respond(Brain(None, store, FakeGuestMode(), False), "Hoi")[0] == NO_KEY


def test_later_questions_still_show_what_was_done(store):
    brain = make(store, tool_events(("light_set", {"a": 1})), text_events("Klaar"), text_events("Ja"))
    respond(brain, "Lamp aan")
    done = [call_message(("light.set", {"a": 1})), result_message("gelukt")]
    respond(brain, "Lamp aan", tail=done)
    before = [{"role": "user", "content": "Lamp aan"}, *done, {"role": "assistant", "content": "Klaar"}]
    # A fresh brain only has what Home Assistant sends along.
    for current in (brain, make(store, text_events("Ja"))):
        respond(current, "Is dat gelukt?", before=before)
        messages = current.llm.requests[-1]["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
        (call,), (result,) = messages[1]["content"], messages[2]["content"]
        assert (call["type"], call["name"], call["id"]) == ("tool_use", "light_set", result["tool_use_id"])
        assert "gelukt" in result["content"]


def test_own_tools_are_also_remembered_within_a_conversation(store):
    call = ("memory_remember", {"text": "Houdt van thee", "sensitive": False})
    brain = make(store, tool_events(call), text_events("Genoteerd"), text_events("Ja"))
    respond(brain, "Onthoud thee")
    before = [{"role": "user", "content": "Onthoud thee"}, {"role": "assistant", "content": "Genoteerd"}]
    respond(brain, "Heb je dat echt gedaan?", before=before)
    assert "Stored as" in json.dumps(brain.llm.requests[-1]["messages"])
    brain.guest_mode.on = True
    respond(brain, "En nu?", before=before)
    assert "Stored as" not in json.dumps(brain.llm.requests[-1]["messages"])


def test_call_without_result_in_the_history(store):
    brain = make(store, text_events("Ja"))
    before = [{"role": "user", "content": "x"}, call_message(("light.set", {}), ("light.set", {})), result_message()]
    respond(brain, "y", before=before)
    messages = brain.llm.requests[0]["messages"]
    ids = [b["id"] for b in messages[1]["content"]]
    assert [b["tool_use_id"] for b in messages[2]["content"]] == ids
