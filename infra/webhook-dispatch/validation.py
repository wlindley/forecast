"""Shared input validators internal to the standalone `webhook-dispatch` function.

User docs:
    Call `require_repo_slug`, `require_positive_int`, `parse_positive_int`,
    `require_workflow_name`, `require_git_ref`, or `require_non_empty` inside
    `webhook-dispatch` config dataclasses to reject malformed env/config values.

Maintainer docs:
    Stdlib-only leaf module inside `infra/webhook-dispatch/` (kept self-contained
    because Cloud Functions uploads only this directory). Every validator raises
    `ValueError` with a descriptive field name.
"""
from __future__ import annotations


def require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def parse_positive_int(raw: str, name: str) -> int:
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    return require_positive_int(parsed, name)


def require_repo_slug(repo: str) -> str:
    parts = repo.split("/")
    if len(parts) != 2 or not all(p and p == p.strip() for p in parts):
        raise ValueError("repo must be in 'owner/name' format")
    return repo


def require_workflow_name(workflow: str, name: str = "workflow") -> str:
    if not workflow or "/" in workflow or any(c.isspace() for c in workflow):
        raise ValueError(f"{name} must be a single filename without whitespace")
    return workflow


def require_git_ref(ref: str, name: str = "ref") -> str:
    if not ref or any(c.isspace() for c in ref):
        raise ValueError(f"{name} must be non-empty without whitespace")
    return ref


def require_non_empty(value: str, name: str) -> str:
    if not value:
        raise ValueError(f"{name} must be non-empty")
    return value
