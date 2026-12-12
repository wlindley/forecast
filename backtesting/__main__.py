"""Module entrypoint enabling `python3 -m backtesting ...`.

User docs:
    Run `python3 -m backtesting {run,validate-spec,list,list-artifacts}` to
    execute backtests, validate experiment specs, inspect registered models/
    generators/metrics, or list saved model artifacts.

Maintainer docs:
    Thin delegation stub forwarding directly to `backtesting.cli.main`.
"""
from __future__ import annotations

from backtesting.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
