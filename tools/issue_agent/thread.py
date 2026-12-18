from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Iterable

from forecast_common.validation import require_non_empty_str, require_pos_int

MARKER = "<!-- forecast-agent -->"
AGENT_MENTION = "@forecast-agent"
_FENCED_CODE_RE = re.compile(r"(^|\n)[ \t]*(`{3,}|~{3,})[^\n]*\n.*?\n[ \t]*\2[ \t]*(?=\n|$)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_AGENT_MENTION_RE = re.compile(r"(?<![A-Za-z0-9_-])@forecast-agent(?![A-Za-z0-9_-])", re.IGNORECASE)


def has_agent_mention(body: str) -> bool:
    stripped = _INLINE_CODE_RE.sub("", _FENCED_CODE_RE.sub("", body or ""))
    return _AGENT_MENTION_RE.search(stripped) is not None


class Kind(Enum):
    ISSUE = "issue"
    PULL_REQUEST = "pr"


class EntryKind(Enum):
    ISSUE_BODY = "issue_body"
    ISSUE_COMMENT = "issue_comment"
    REVIEW_COMMENT = "review_comment"
    REVIEW = "review"

    @property
    def needs_source_id(self) -> bool:
        return self in (EntryKind.ISSUE_COMMENT, EntryKind.REVIEW_COMMENT)


@dataclass(frozen=True)
class CodeLocation:
    path: str
    line: int | None = None
    start_line: int | None = None
    outdated: bool = False

    def __post_init__(self):
        require_non_empty_str(self.path, "location path")
        if self.line is not None:
            require_pos_int(self.line, "location line")
        if self.start_line is not None:
            require_pos_int(self.start_line, "location start_line")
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
        if self.kind is not None and self.kind.needs_source_id:
            require_pos_int(self.source_id, f"{self.kind.value} source_id")
        elif self.source_id is not None:
            raise ValueError("source_id is only valid for comment entries")
        if self.location is not None and self.kind is not EntryKind.REVIEW_COMMENT:
            raise ValueError("location is only valid for review_comment entries")

    def is_agent_reply(self, marker: str = MARKER) -> bool:
        return marker in self.body


@dataclass(frozen=True)
class Trust:
    owner: str
    agent_logins: Iterable[str] = frozenset()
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
        return entry.author == self.owner and not entry.is_agent_reply(self.marker)


@dataclass(frozen=True)
class Thread:
    kind: Kind
    number: int
    title: str
    url: str
    entries: tuple[Entry, ...]
    manual_step: bool = False
    mention_only: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.manual_step, bool):
            raise ValueError("manual_step must be a bool")
        if not isinstance(self.mention_only, bool):
            raise ValueError("mention_only must be a bool")

    def trusted_entries(self, trust: Trust) -> tuple[Entry, ...]:
        trusted = (e for e in self.entries if trust.admits(e))
        return tuple(sorted(trusted, key=lambda e: e.created_at))

    def unanswered_requests(self, trust: Trust) -> tuple[Entry, ...]:
        requests: list[Entry] = []
        for entry in reversed(self.trusted_entries(trust)):
            if not trust.is_request(entry):
                break
            if self.manual_step and entry.kind is EntryKind.ISSUE_BODY:
                break
            if self.mention_only and entry.kind is EntryKind.ISSUE_BODY and not has_agent_mention(entry.body):
                break
            requests.append(entry)
        ordered = tuple(reversed(requests))
        if self.mention_only and not any(has_agent_mention(e.body) for e in ordered):
            return ()
        return ordered

    def needs_response(self, trust: Trust) -> bool:
        return bool(self.unanswered_requests(trust))


def pending(threads: Iterable[Thread], trust: Trust) -> list[Thread]:
    waiting = (t for t in threads if t.needs_response(trust))
    return sorted(waiting, key=lambda t: t.number)
