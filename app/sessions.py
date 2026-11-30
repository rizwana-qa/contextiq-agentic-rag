"""Demo sign-in sessions and short conversation memory, held in this process only.

This is not authentication: anyone who can open the local app can pick any demo employee.
What a session does provide is that the employee is chosen by the server from a random
token, never from the question text or from the model.
"""
from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

MAX_SESSIONS = 100
IDLE_SECONDS = 8 * 60 * 60
MEMORY_TURNS = 4  # question and answer pairs kept for follow-up questions
MAX_MEMORY_CHARS = 1500  # per remembered answer
MAX_TOKEN_CHARS = 64


@dataclass
class Session:
    token: str
    employee_id: int
    last_used: float
    turns: deque = field(default_factory=lambda: deque(maxlen=MEMORY_TURNS))
    generation: int = 0  # goes up when the conversation is cleared


class SessionStore:
    """Thread safe. The least recently used session is dropped when the store is full."""

    def __init__(self, limit: int = MAX_SESSIONS, idle_seconds: float = IDLE_SECONDS, clock=time.monotonic) -> None:
        self._limit = limit
        self._idle = idle_seconds
        self._clock = clock
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def create(self, employee_id: int) -> Session:
        with self._lock:
            self._expire()
            while len(self._sessions) >= self._limit:
                self._sessions.popitem(last=False)
            session = Session(secrets.token_urlsafe(32), employee_id, self._clock())
            self._sessions[session.token] = session
            return session

    def get(self, token: object) -> Session | None:
        """The live session for a token, or None. Using a session keeps it alive."""
        if not isinstance(token, str) or not 0 < len(token) <= MAX_TOKEN_CHARS:
            return None
        with self._lock:
            self._expire()
            session = self._sessions.get(token)
            if session is not None:
                session.last_used = self._clock()
                self._sessions.move_to_end(token)
            return session

    def drop(self, token: object) -> None:
        if isinstance(token, str):
            with self._lock:
                self._sessions.pop(token, None)

    def history(self, session: Session) -> tuple[int, tuple[tuple[str, str], ...]]:
        """The conversation so far, with the generation to pass back to remember()."""
        with self._lock:
            return session.generation, tuple(session.turns)

    def remember(self, session: Session, generation: int, question: str, answer: str) -> None:
        """Store one turn, unless the conversation was cleared while it was being answered."""
        with self._lock:
            if session.generation == generation:
                session.turns.append((question, answer[:MAX_MEMORY_CHARS]))

    def reset(self, session: Session) -> None:
        """Forget the conversation but stay signed in."""
        with self._lock:
            session.generation += 1
            session.turns.clear()

    def _expire(self) -> None:
        now = self._clock()
        while self._sessions:
            token, session = next(iter(self._sessions.items()))
            if now - session.last_used < self._idle:
                break
            del self._sessions[token]
