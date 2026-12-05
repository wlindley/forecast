"""Domain model: decide which GitHub threads are awaiting an agent response.

User docs:
    Build `Thread`s (an issue or PR plus its entries: body, comments, reviews)
    and a `Trust` (the owner plus any agent bot logins), then call
    `pending(threads, trust)` to get the threads whose latest trusted entry is
    an owner request, in processing order. `Thread.unanswered_requests(trust)`
    returns the trailing owner entries since the latest agent reply (used to
    acknowledge seen items with reactions). `Trust(owner)` alone keeps the
    legacy behaviour, where the agent posts as the owner.

Maintainer docs:
    Trusted entries are the owner's, plus entries by `agent_logins` that carry
    the hidden `MARKER`. Everyone else is ignored entirely: this is the trust
    boundary that keeps third parties from steering the agent. A thread is
    pending iff `unanswered_requests(trust)` is non-empty, which holds iff its
    last trusted entry is by the owner and unmarked (the marker check also
    covers the legacy agent, which posts as the owner). Unmarked bot entries
    are ignored so only deliberate agent replies count. `Entry.kind`,
    `Entry.source_id`, and `Entry.location` (`CodeLocation`) carry
    reaction-target identity and inline-review file/line metadata while
    keeping GitHub URLs out of the domain layer; invalid combinations raise
    `ValueError`.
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


class EntryKind(Enum):
    """Where an entry came from in GitHub, so adapters can target reactions."""
    ISSUE_BODY = "issue_body"
    ISSUE_COMMENT = "issue_comment"
    REVIEW_COMMENT = "review_comment"
    REVIEW = "review"

    @property
    def needs_source_id(self) -> bool:
        return self in (EntryKind.ISSUE_COMMENT, EntryKind.REVIEW_COMMENT)


def _is_positive_int(value: object) -> bool:
    # bool subclasses int in Python; reject it explicitly.
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class CodeLocation:
    """File path and optional line or range for an inline PR review comment."""
    path: str
    line: int | None = None
    start_line: int | None = None
    outdated: bool = False

    def __post_init__(self):
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("location path must be a non-empty string")
        if self.line is not None and not _is_positive_int(self.line):
            raise ValueError("location line must be a positive int")
        if self.start_line is not None:
            if not _is_positive_int(self.start_line):
                raise ValueError("location start_line must be a positive int")
            if self.line is None or self.start_line > self.line:
                raise ValueError("location start_line requires line >= start_line")
        if not isinstance(self.outdated, bool):
            raise ValueError("location outdated must be a bool")

    @property
    def display(self) -> str:
        loc = self.path
        if self.line is not None:
            if self.start_line is not None and self.start_line < self.line:
                loc = f"{self.path}:{self.start_line}-{self.line}"
            else:
                loc = f"{self.path}:{self.line}"
        return f"{loc} (outdated)" if self.outdated else loc


@dataclass(frozen=True)
class Entry:
    author: str
    body: str
    created_at: datetime
    kind: EntryKind | None = None
    source_id: int | None = None
    location: CodeLocation | None = None

    def __post_init__(self):
        needs_id = self.kind is not None and self.kind.needs_source_id
        if needs_id and not _is_positive_int(self.source_id):
            raise ValueError(f"{self.kind.value} entry requires a positive int source_id")
        if not needs_id and self.source_id is not None:
            raise ValueError("source_id is only valid for comment entries")
        if self.location is not None and self.kind is not EntryKind.REVIEW_COMMENT:
            raise ValueError("location is only valid for review_comment entries")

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

    def unanswered_requests(self, trust: Trust) -> tuple[Entry, ...]:
        """Trailing owner requests since the latest agent reply, oldest first."""
        requests: list[Entry] = []
        for entry in reversed(self.trusted_entries(trust)):
            if not trust.is_request(entry):
                break
            requests.append(entry)
        return tuple(reversed(requests))

    def needs_response(self, trust: Trust) -> bool:
        return bool(self.unanswered_requests(trust))


def pending(threads: Iterable[Thread], trust: Trust) -> list[Thread]:
    """Threads awaiting a response, lowest number (oldest) first."""
    waiting = (t for t in threads if t.needs_response(trust))
    return sorted(waiting, key=lambda t: t.number)
