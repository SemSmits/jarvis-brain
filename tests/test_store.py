from datetime import datetime, timedelta

import pytest
from app.store import SecretError, Store


@pytest.fixture
def store():
    return Store(":memory:")


def talk(store, text, reply="Uiteraard."):
    conversation = store.start_conversation()
    return conversation, store.add_turn(conversation, text, reply)


def test_order_is_asked_for_then_often_then_recent(store):
    once = store.add_memory("een keer")
    often = store.add_memory("vaker")
    store.confirm_memory(often, "nog vaker")
    asked = store.add_memory("op verzoek", explicit=True)
    assert [m.id for m in store.memories()] == [asked, often, once]
    assert store.memory(often).text == "nog vaker"


def test_secrets_are_never_stored(store):
    with pytest.raises(SecretError):
        store.add_memory("Mijn pincode is 1234", explicit=True)
    memory = store.add_memory("thee")
    with pytest.raises(SecretError):
        store.edit_memory(memory, "wachtwoord: thee")
    assert talk(store, "Mijn pincode is 1234")[1] is None
    assert talk(store, "Wat zei ik?", "Uw pincode is 1234")[1] is None
    assert store.turns() == []


def test_forget_removes_memory_and_its_conversation(store):
    _, turn = talk(store, "Ik houd van olijven")
    _, other = talk(store, "Hoe laat is het?")
    memory = store.add_memory("Houdt van olijven", turn_ids=[turn])
    assert store.forget(memory_ids=[memory]) == (1, 1)
    assert store.memories() == []
    assert [t.id for t in store.turns()] == [other]


def test_forget_by_word_ignores_case_and_short_words(store):
    talk(store, "OLIJVEN zijn lekker")
    talk(store, "Prima", "U houdt van Olijven")
    talk(store, "Honderd procent zeker")
    assert store.forget(terms=["olijven", "is", "%", "___"]) == (0, 2)


def test_private_conversation_keeps_nothing(store):
    conversation, turn = talk(store, "Geheimpje")
    store.add_memory("uit dit gesprek", conversation_id=conversation)
    store.add_memory("afgeleid", turn_ids=[turn])
    kept = store.add_memory("van eerder")
    store.keep_private(conversation)
    assert [m.id for m in store.memories()] == [kept]
    assert store.add_turn(conversation, "nog iets", "ja") is None
    assert store.turns() == []


def test_merge_keeps_sources_and_weight(store):
    _, first = talk(store, "a")
    _, second = talk(store, "b")
    one = store.add_memory("thee", turn_ids=[first])
    two = store.add_memory("drinkt thee", turn_ids=[second], explicit=True)
    assert store.merge_memories([one, two, 99], "Drinkt thee.")
    (merged,) = store.memories()
    assert (merged.text, merged.mentions, merged.explicit) == ("Drinkt thee.", 2, True)
    assert store.forget(memory_ids=[merged.id]) == (1, 2)


def test_merge_needs_two_and_rolls_back_nothing(store):
    one = store.add_memory("thee")
    assert not store.merge_memories([one, one, 99], "x")
    assert store.memory(one).text == "thee"


def test_purge_after_thirty_days_keeps_memories(store):
    _, old = talk(store, "lang geleden")
    _, new = talk(store, "net")
    store.add_memory("blijft", turn_ids=[old])
    past = (datetime.now() - timedelta(days=31)).isoformat(timespec="seconds")
    store._db.execute("UPDATE turns SET created_at = ? WHERE id = ?", (past, old))
    assert store.purge() == 1
    assert [t.id for t in store.turns()] == [new]
    assert len(store.memories()) == 1


def test_search(store):
    store.add_memory("Broertje werkt bij de Praxis")
    talk(store, "Wanneer is de verjaardag van Rick?")
    memories, turns = store.search("praxis broertje")
    assert (len(memories), len(turns)) == (1, 0)
    assert len(store.search("Verjaardag rick")[1]) == 1
    assert store.search("is de") == ([], [])


def test_data_survives_a_restart(tmp_path):
    store = Store(tmp_path / "x.db")
    store.add_memory("thee")
    store.close()
    assert Store(tmp_path / "x.db").memories()[0].text == "thee"


def test_forgotten_text_is_gone_from_the_file(tmp_path):
    store = Store(tmp_path / "x.db")
    memory = store.add_memory("Houdt van kaviaarsoesjes")
    store.forget(memory_ids=[memory])
    store.close()
    assert b"kaviaarsoesjes" not in (tmp_path / "x.db").read_bytes()
