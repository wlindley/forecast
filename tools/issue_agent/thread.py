"""Domain model: decide which GitHub threads are awaiting an agent response.

User docs:
    Build `Thread`s (an issue or PR plus its entries: body, comments, reviews)
    and a `Trust` (the owner plus any agent bot logins), then call
    `pending(threads, trust)` to get the threads whose latest trusted entry is
    an owner request, in processing order. `Trust(owner)` alone keeps the
    legacy behaviour, where the agent posts as the owner.

Maintainer docs:
    Trusted entries are the owner's, plus entries by `agent_logins` that carry
    the hidden `MARKER`. Everyone else is ignored entirely: this is the trust
    boundary that keeps third parties from steering the agent. A thread is
    pending iff its last trusted entry is by the owner and is unmarked; the
    marker check also covers the legacy agent, which posts as the owner.
    Unmarked bot entries are ignored so only deliberate agent replies count.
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
class Trust:
    """Who may steer the agent: the owner, and agent logins when they use the marker."""
    owner: str
    agent_logins: frozenset[str] = frozenset()
    marker: str = MARKER

    def __post_init__(self):
        if isinstance(self.agent_logins, str):
            raise TypeError("agent_logins must be a collection of logins, not a str")
        object.__setattr__(self, "agent_logins", frozenset(self.agent_logins))

    def admits(self, entry: Entry) -> bool:
        if entry.author == self.owner:
            return True
        return entry.author in self.agent_logins and entry.is_agent_reply(self.marker)

    def is_request(self, entry: Entry) -> bool:
        """An owner entry that isn't an agent reply, i.e. one awaiting a response."""
        return entry.author == self.owner and not entry.is_agent_reply(self.marker)


@dataclass(frozen=True)
class Thread:
    kind: Kind
    number: int
    title: str
    url: str
    entries: tuple[Entry, ...]

    def trusted_entries(self, trust: Trust) -> tuple[Entry, ...]:
        """Trusted entries, chronological (source order is not trusted)."""
        trusted = (e for e in self.entries if trust.admits(e))
        return tuple(sorted(trusted, key=lambda e: e.created_at))

    def needs_response(self, trust: Trust) -> bool:
        trusted = self.trusted_entries(trust)
        return bool(trusted) and trust.is_request(trusted[-1])


def pending(threads: Iterable[Thread], trust: Trust) -> list[Thread]:
    """Threads awaiting a response, lowest number (oldest) first."""
    waiting = (t for t in threads if t.needs_response(trust))
    return sorted(waiting, key=lambda t: t.number)
