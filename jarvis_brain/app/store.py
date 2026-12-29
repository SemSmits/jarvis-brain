"""Memories and recent conversations, in one SQLite file."""

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .secrecy import contains_secret

KEEP_DAYS = 30

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    private INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    user_text TEXT NOT NULL,
    reply TEXT NOT NULL,
    reviewed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    sensitive INTEGER NOT NULL DEFAULT 0,
    explicit INTEGER NOT NULL DEFAULT 0,
    mentions INTEGER NOT NULL DEFAULT 1,
    conversation_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_sources (
    memory_id INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    turn_id INTEGER NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    PRIMARY KEY (memory_id, turn_id)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class SecretError(ValueError):
    """The text holds a secret, so it is not stored."""


@dataclass(frozen=True)
class Memory:
    id: int
    text: str
    sensitive: bool
    explicit: bool
    mentions: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Turn:
    id: int
    conversation_id: int
    created_at: str
    user_text: str
    reply: str


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _marks(values: Iterable[int]) -> str:
    return ",".join("?" * len(list(values)))


def _like(term: str) -> str:
    escaped = term.lower().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


class Store:
    """All calls are short, so they run directly on the event loop."""

    def __init__(self, path: Path | str) -> None:
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.create_function("LOWER_TEXT", 1, lambda value: value.lower())
        self._db.execute("PRAGMA foreign_keys = ON")
        # Overwrite deleted text on disk, so forgotten really is gone.
        self._db.execute("PRAGMA secure_delete = ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    # Conversations

    def start_conversation(self) -> int:
        return self._db.execute("INSERT INTO conversations (started_at) VALUES (?)", (_now(),)).lastrowid

    def is_private(self, conversation_id: int) -> bool:
        row = self._db.execute("SELECT private FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        return bool(row and row["private"])

    def add_turn(self, conversation_id: int, user_text: str, reply: str) -> int | None:
        """Store a turn, unless it is private or holds a secret."""
        if self.is_private(conversation_id) or contains_secret(user_text) or contains_secret(reply):
            return None
        cursor = self._db.execute(
            "INSERT INTO turns (conversation_id, created_at, user_text, reply) VALUES (?, ?, ?, ?)",
            (conversation_id, _now(), user_text, reply),
        )
        return cursor.lastrowid

    def turns(self, limit: int = 100) -> list[Turn]:
        return self._turns("ORDER BY id DESC LIMIT ?", (limit,))

    def recent_turns(self, exclude_conversation: int, hours: int = 24, limit: int = 8) -> list[Turn]:
        since = (datetime.now() - timedelta(hours=hours)).isoformat(timespec="seconds")
        found = self._turns(
            "WHERE conversation_id != ? AND created_at >= ? ORDER BY id DESC LIMIT ?",
            (exclude_conversation, since, limit),
        )
        return found[::-1]

    def unreviewed_turns(self, limit: int = 60) -> list[Turn]:
        return self._turns("WHERE reviewed = 0 ORDER BY id LIMIT ?", (limit,))

    def mark_reviewed(self, turn_ids: list[int]) -> None:
        self._db.execute(f"UPDATE turns SET reviewed = 1 WHERE id IN ({_marks(turn_ids)})", turn_ids)

    def delete_turns(self, turn_ids: list[int]) -> int:
        return self._db.execute(f"DELETE FROM turns WHERE id IN ({_marks(turn_ids)})", turn_ids).rowcount

    def purge(self, days: int = KEEP_DAYS) -> int:
        before = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
        deleted = self._db.execute("DELETE FROM turns WHERE created_at < ?", (before,)).rowcount
        self._db.execute(
            "DELETE FROM conversations WHERE started_at < ? AND id NOT IN (SELECT conversation_id FROM turns)",
            (before,),
        )
        return deleted

    def _turns(self, where: str, values: tuple) -> list[Turn]:
        rows = self._db.execute(f"SELECT id, conversation_id, created_at, user_text, reply FROM turns {where}", values)
        return [Turn(**dict(row)) for row in rows]

    # Memories

    def memories(self, limit: int = -1) -> list[Memory]:
        """Most important first: asked for, then often mentioned, then recent."""
        rows = self._db.execute(
            "SELECT * FROM memories ORDER BY explicit DESC, mentions DESC, updated_at DESC, id DESC LIMIT ?", (limit,)
        )
        return [self._memory(row) for row in rows]

    def memory(self, memory_id: int) -> Memory | None:
        row = self._db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._memory(row) if row else None

    def add_memory(
        self,
        text: str,
        *,
        sensitive: bool = False,
        explicit: bool = False,
        conversation_id: int | None = None,
        turn_ids: Iterable[int] = (),
    ) -> int:
        text = self._clean(text)
        cursor = self._db.execute(
            "INSERT INTO memories (text, sensitive, explicit, conversation_id, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (text, sensitive, explicit, conversation_id, _now(), _now()),
        )
        self.link(cursor.lastrowid, turn_ids)
        return cursor.lastrowid

    def edit_memory(self, memory_id: int, text: str) -> bool:
        cursor = self._db.execute(
            "UPDATE memories SET text = ?, updated_at = ? WHERE id = ?", (self._clean(text), _now(), memory_id)
        )
        return cursor.rowcount > 0

    def confirm_memory(self, memory_id: int, text: str, turn_ids: Iterable[int] = ()) -> bool:
        """It came up again: adjust the text and let it weigh more."""
        if not self.edit_memory(memory_id, text):
            return False
        self._db.execute("UPDATE memories SET mentions = mentions + 1 WHERE id = ?", (memory_id,))
        self.link(memory_id, turn_ids)
        return True

    def merge_memories(self, memory_ids: list[int], text: str) -> bool:
        """Join memories that say the same thing into the first one."""
        found = [memory for i in dict.fromkeys(memory_ids) if (memory := self.memory(i))]
        if len(found) < 2:
            return False
        text = self._clean(text)
        keep, others = found[0], [memory.id for memory in found[1:]]
        self._db.execute("BEGIN")
        try:
            self._db.execute(
                "UPDATE memories SET text = ?, sensitive = ?, explicit = ?, mentions = ?, updated_at = ? WHERE id = ?",
                (
                    text,
                    any(m.sensitive for m in found),
                    any(m.explicit for m in found),
                    sum(m.mentions for m in found),
                    _now(),
                    keep.id,
                ),
            )
            self._db.execute(
                f"UPDATE OR IGNORE memory_sources SET memory_id = ? WHERE memory_id IN ({_marks(others)})",
                (keep.id, *others),
            )
            self._db.execute(f"DELETE FROM memories WHERE id IN ({_marks(others)})", others)
            self._db.execute("COMMIT")
        except Exception:
            self._db.execute("ROLLBACK")
            raise
        return True

    def link(self, memory_id: int, turn_ids: Iterable[int]) -> None:
        self._db.executemany(
            "INSERT OR IGNORE INTO memory_sources SELECT m.id, t.id FROM memories m, turns t WHERE m.id = ? AND t.id = ?",
            [(memory_id, turn_id) for turn_id in turn_ids],
        )

    def _memory(self, row: sqlite3.Row) -> Memory:
        values = {key: row[key] for key in Memory.__dataclass_fields__}
        return Memory(**values | {"sensitive": bool(row["sensitive"]), "explicit": bool(row["explicit"])})

    @staticmethod
    def _clean(text: str) -> str:
        text = " ".join(text.split())[:500]
        if not text:
            raise ValueError("empty memory")
        if contains_secret(text):
            raise SecretError("secret")
        return text

    # Forgetting

    def forget(
        self, memory_ids: Iterable[int] = (), turn_ids: Iterable[int] = (), terms: Iterable[str] = ()
    ) -> tuple[int, int]:
        """Remove memories, the conversations they came from, and conversations with a term in them."""
        memory_ids, turn_ids = list(memory_ids), set(turn_ids)
        if memory_ids:
            rows = self._db.execute(
                f"SELECT turn_id FROM memory_sources WHERE memory_id IN ({_marks(memory_ids)})", memory_ids
            )
            turn_ids.update(row["turn_id"] for row in rows)
        for term in {term.strip() for term in terms}:
            if len(term) >= 3:
                rows = self._db.execute(
                    "SELECT id FROM turns WHERE LOWER_TEXT(user_text) LIKE ?1 ESCAPE '\\'"
                    " OR LOWER_TEXT(reply) LIKE ?1 ESCAPE '\\'",
                    (_like(term),),
                )
                turn_ids.update(row["id"] for row in rows)
        memories = self._db.execute(f"DELETE FROM memories WHERE id IN ({_marks(memory_ids)})", memory_ids).rowcount
        return memories, self.delete_turns(list(turn_ids))

    def keep_private(self, conversation_id: int) -> None:
        """Keep nothing of this conversation, also not what is still to come."""
        self._db.execute("UPDATE conversations SET private = 1 WHERE id = ?", (conversation_id,))
        self._db.execute(
            "DELETE FROM memories WHERE conversation_id = ?1 OR (mentions = 1 AND id IN (SELECT memory_id"
            " FROM memory_sources JOIN turns ON turns.id = turn_id WHERE turns.conversation_id = ?1))",
            (conversation_id,),
        )
        self._db.execute("DELETE FROM turns WHERE conversation_id = ?", (conversation_id,))

    def search(self, query: str, limit: int = 10) -> tuple[list[Memory], list[Turn]]:
        words = [word for word in query.split() if len(word) >= 3][:8]
        if not words:
            return [], []

        def ranked(items: list, text: Any) -> list:
            scored = [(sum(word.lower() in text(item).lower() for word in words), item) for item in items]
            return [item for score, item in sorted(scored, key=lambda pair: -pair[0]) if score][:limit]

        return (
            ranked(self.memories(), lambda memory: memory.text),
            ranked(self.turns(2000), lambda turn: f"{turn.user_text} {turn.reply}"),
        )

    # Bookkeeping

    def get(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set(self, key: str, value: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
