import asyncio
from datetime import datetime, timedelta

import pytest
from app.nightly import Nightly
from app.store import Store
from fakes import FakeClaude


@pytest.fixture
def store():
    return Store(":memory:")


def talk(store, text):
    return store.add_turn(store.start_conversation(), text, "Uiteraard.")


def item(text, ids, kind="ordinary", **extra):
    return {"text": text, "kind": kind, "conversation_ids": ids, **extra}


def review(store, **parts):
    llm = FakeClaude(review={"new": [], "again": [], "merge": [], **parts})
    return llm, asyncio.run(Nightly(llm, store).run())


def test_learns_and_reads_every_conversation_once(store):
    turn = talk(store, "Ik drink liever thee")
    llm, counts = review(store, new=[item("Drinkt liever thee.", [turn])])
    assert counts["new"] == 1
    assert "Ik drink liever thee" in llm.prompts[0]
    assert store.forget(memory_ids=[store.memories()[0].id]) == (1, 1)
    assert review(store)[0].prompts == []


def test_sensitive_secret_and_sourceless_are_skipped(store):
    turn = talk(store, "x")
    new = [
        item("Heeft ruzie.", [turn], "sensitive"),
        item("Code.", [turn], "secret"),
        item("De pincode is 1234", [turn]),
        item("Verzonnen.", [999]),
        item("  ", [turn]),
    ]
    _, counts = review(store, new=new)
    assert store.memories() == []
    assert counts["skipped"] == 5


def test_again_weighs_more_and_unknown_is_skipped(store):
    turn = talk(store, "Weer thee")
    memory = store.add_memory("Drinkt thee.")
    _, counts = review(
        store, again=[item("Drinkt groene thee.", [turn], memory_id=memory), item("x", [turn], memory_id=99)]
    )
    assert (store.memory(memory).text, store.memory(memory).mentions) == ("Drinkt groene thee.", 2)
    assert counts["again"] == 1


def test_sensitive_memories_stay_out_of_the_review(store):
    talk(store, "x")
    ordinary = store.add_memory("Drinkt thee.")
    sensitive = store.add_memory("Had griep.", sensitive=True, explicit=True)
    llm, _ = review(store, merge=[{"memory_ids": [ordinary, sensitive], "text": "samen"}])
    assert "griep" not in llm.prompts[0]
    assert len(store.memories()) == 2


def test_forgotten_while_reading(store):
    turn = talk(store, "Olijven")

    def forget_meanwhile():
        store.forget(turn_ids=[turn])
        return {"new": [item("Houdt van olijven.", [turn])], "again": [], "merge": []}

    asyncio.run(Nightly(FakeClaude(review=forget_meanwhile), store).run())
    assert store.memories() == []


def test_failure_keeps_the_conversations_for_later(store):
    talk(store, "x")
    with pytest.raises(RuntimeError):
        asyncio.run(Nightly(FakeClaude(error=RuntimeError()), store).run())
    assert len(store.unreviewed_turns()) == 1


def test_runs_once_a_night(store):
    nightly = Nightly(FakeClaude(), store)
    tomorrow = datetime.now().replace(hour=4, minute=0) + timedelta(days=1)
    assert not nightly.is_due(tomorrow.replace(hour=3, minute=0))
    assert nightly.is_due(tomorrow)
    store.set("last_review_day", tomorrow.date().isoformat())
    assert not nightly.is_due(tomorrow)


def test_update_by_hand_after_midnight_does_not_replace_the_night(store):
    talk(store, "x")
    nightly = Nightly(FakeClaude(review={"new": [], "again": [], "merge": []}), store)
    today = datetime.now()
    asyncio.run(nightly.run(now=today.replace(hour=0, minute=8)))
    assert nightly.is_due(today.replace(hour=3, minute=30))
    asyncio.run(nightly.run(now=today.replace(hour=3, minute=30)))
    assert not nightly.is_due(today.replace(hour=12, minute=0))
