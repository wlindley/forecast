"""Module entrypoint enabling `python3 -m quality ...`.

User docs:
    Run `python3 -m quality check` or `python3 -m quality report --json`.

Maintainer docs:
    Delegates directly to `quality.cli.main` without side effects on import.
"""
from __future__ import annotations

from quality.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
