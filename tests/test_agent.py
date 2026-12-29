import asyncio

from app.agent import MAX_ROUNDS, run_agent
from app.homeassistant import ToolResult
from fakes import FakeClaude, FakeHome, text_events, tool_events

HISTORY = [{"role": "user", "content": "Lamp aan"}]


def run(llm, home):
    async def collect():
        return [t async for t in run_agent(llm, home, [], HISTORY, [{"name": "HassTurnOn"}])]

    return asyncio.run(collect())


def test_plain_answer():
    assert run(FakeClaude(text_events("Dag", " meneer")), FakeHome()) == ["Dag", " meneer"]


def test_tools_run_and_results_go_back():
    llm = FakeClaude(tool_events(("HassTurnOn", {"name": "a"}), ("HassTurnOn", {"name": "b"})), text_events("Klaar"))
    home = FakeHome()
    assert run(llm, home) == ["Klaar"]
    assert home.calls == [("HassTurnOn", {"name": "a"}), ("HassTurnOn", {"name": "b"})]
    results = llm.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["call0", "call1"]


def test_tool_failure_is_told_to_the_model():
    llm = FakeClaude(tool_events(("HassTurnOn", {})), text_events("Dat lukte niet"))
    run(llm, FakeHome(ToolResult("no such lamp", is_error=True)))
    assert llm.requests[1]["messages"][-1]["content"][0]["is_error"] is True


def test_endless_tool_calls_stop():
    llm = FakeClaude(tool_events(("HassTurnOn", {})))
    run(llm, FakeHome())
    assert len(llm.requests) == MAX_ROUNDS
    assert [r["allow_tools"] for r in llm.requests] == [True] * (MAX_ROUNDS - 1) + [False]


def test_history_is_not_changed():
    run(FakeClaude(tool_events(("HassTurnOn", {})), text_events("ok")), FakeHome())
    assert len(HISTORY) == 1
