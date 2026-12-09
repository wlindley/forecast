"""External I/O boundary ABCs and thin stdlib adapters for `status_page`."""
from __future__ import annotations

from status_page.boundaries.git import GitReader, GitReadError, SubprocessGitReader

__all__ = ("GitReadError", "GitReader", "SubprocessGitReader")
