"""Module entrypoint for `python3 -m code_review`.

User docs:
    Run `python3 -m code_review --help` to see available subcommands.

Maintainer docs:
    Thin delegation shim calling `code_review.cli.main()`.
"""
from __future__ import annotations

from code_review.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
