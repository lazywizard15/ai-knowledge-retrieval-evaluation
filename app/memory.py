from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
from threading import Lock
from typing import Any


@dataclass
class MemoryTurn:
    query: str
    answer: str
    tools: list[str]


class SessionMemory:
    """Small in-memory session store for conversational state."""

    def __init__(self, max_turns: int = 6):
        self.max_turns = max_turns
        self._store: dict[str, deque[MemoryTurn]] = defaultdict(lambda: deque(maxlen=max_turns))
        self._lock = Lock()

    def get(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(x) for x in self._store[session_id]]

    def add(self, session_id: str, turn: MemoryTurn) -> None:
        with self._lock:
            self._store[session_id].append(turn)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._store.pop(session_id, None)
