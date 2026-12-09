"""Package module launcher for `python3 -m mutation_testing`.

User docs:
    Execute `python3 -m mutation_testing --help` for subcommands (`run`, `plan`).

Maintainer docs:
    Thin module delegating directly to `mutation_testing.cli.main`.
"""
from __future__ import annotations

from mutation_testing.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
