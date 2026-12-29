"""The brain's own tools: remember, forget, keep private and look back."""

from dataclasses import dataclass, field
from typing import Any

from .store import SecretError, Store

_IDS = {"type": "array", "items": {"type": "integer"}}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "memory_remember",
        "description": (
            "Store something at once because the user explicitly asks to remember it ('onthoud dit'). Ordinary "
            "things from the conversation are picked up automatically at night, so do not use this for those."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "One short, self-contained sentence in Dutch."},
                "sensitive": {
                    "type": "boolean",
                    "description": "True for health, money, arguments, feelings, relationships or private "
                    "matters of other people.",
                },
            },
            "required": ["text", "sensitive"],
        },
    },
    {
        "name": "memory_forget",
        "description": (
            "Delete something for good, from memory and from the stored conversations, because the user asks to "
            "forget it. Pass every matching memory and conversation number you can see, plus specific words to "
            "find it in older conversations. Look it up with memory_search first if you do not see it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "memory_ids": {**_IDS, "description": "Numbers of memories, the 12 in [m12]."},
                "conversation_ids": {**_IDS, "description": "Numbers of conversation parts, the 34 in [g34]."},
                "search_words": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific words. Every stored conversation part with one of them is deleted, "
                    "so never use common words.",
                },
            },
            "required": ["memory_ids", "conversation_ids", "search_words"],
        },
    },
    {
        "name": "memory_keep_private",
        "description": (
            "Keep nothing of this conversation, neither what was said nor what follows, because the user says it "
            "should stay between you ('dit blijft tussen ons')."
        ),
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "memory_search",
        "description": "Search all memories and the conversations of the past 30 days, for example when the user "
        "refers to something from earlier that you do not see.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "A few Dutch keywords."}},
            "required": ["query"],
        },
    },
]
NAMES = {tool["name"] for tool in TOOLS}


@dataclass
class Notes:
    """What a turn did with the memory, which decides how the turn itself is stored."""

    conversation_id: int
    new_memories: list[int] = field(default_factory=list)
    forgot: bool = False


def run(store: Store, notes: Notes, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
    """Run a tool and return its result and whether it failed."""
    try:
        return _run(store, notes, name, arguments), False
    except SecretError:
        return "Refused: this holds a password, PIN, bank or ID number. Those are never stored.", True
    except (KeyError, TypeError, ValueError) as err:
        return f"Invalid input: {type(err).__name__}", True


def _run(store: Store, notes: Notes, name: str, arguments: dict[str, Any]) -> str:
    if name == "memory_remember":
        if store.is_private(notes.conversation_id):
            return "Not stored: this conversation is private. Tell the user."
        memory_id = store.add_memory(
            arguments["text"],
            sensitive=bool(arguments.get("sensitive")),
            explicit=True,
            conversation_id=notes.conversation_id,
        )
        notes.new_memories.append(memory_id)
        return f"Stored as [m{memory_id}]."
    if name == "memory_forget":
        notes.forgot = True
        memories, turns = store.forget(
            arguments.get("memory_ids", []),
            arguments.get("conversation_ids", []),
            arguments.get("search_words", []),
        )
        return f"Deleted for good: {memories} memories and {turns} conversation parts. This turn is not stored either."
    if name == "memory_keep_private":
        store.keep_private(notes.conversation_id)
        return "Done: nothing of this conversation is kept."
    if name == "memory_search":
        memories, turns = store.search(arguments["query"])
        lines = [f"[m{m.id}] {m.text}" for m in memories]
        lines += [f"[g{t.id}] {t.created_at[:16]} user: {t.user_text[:300]} / you: {t.reply[:300]}" for t in turns]
        return "\n".join(lines) or "Nothing found."
    raise ValueError(name)
