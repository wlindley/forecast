"""Domain model: decide which GitHub threads are awaiting an agent response.

User docs:
    Build `Thread`s (an issue or PR plus its entries: body, comments, reviews)
    and call `pending(threads, owner)` to get the ones whose most recent
    owner-authored entry is not an agent reply, in processing order.

Maintainer docs:
    The agent posts with the owner's GitHub credentials, so authorship alone
    cannot tell the agent and the owner apart; the hidden `MARKER` does.
    Entries by anyone other than the owner are ignored entirely: this is the
    trust boundary that keeps third parties from steering the agent.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Iterable

MARKER = "<!-- forecast-agent -->"


class Kind(Enum):
    ISSUE = "issue"
    PULL_REQUEST = "pr"


@dataclass(frozen=True)
class Entry:
    author: str
    body: str
    created_at: datetime

    def is_agent_reply(self, marker: str = MARKER) -> bool:
        return marker in self.body


@dataclass(frozen=True)
class Thread:
    kind: Kind
    number: int
    title: str
    url: str
    entries: tuple[Entry, ...]

    def entries_by(self, owner: str) -> tuple[Entry, ...]:
        """Owner-authored entries, chronological (source order is not trusted)."""
        owned = (e for e in self.entries if e.author == owner)
        return tuple(sorted(owned, key=lambda e: e.created_at))

    def needs_response(self, owner: str, marker: str = MARKER) -> bool:
        owned = self.entries_by(owner)
        return bool(owned) and not owned[-1].is_agent_reply(marker)


def pending(threads: Iterable[Thread], owner: str, marker: str = MARKER) -> list[Thread]:
    """Threads awaiting a response, lowest number (oldest) first."""
    waiting = (t for t in threads if t.needs_response(owner, marker))
    return sorted(waiting, key=lambda t: t.number)
