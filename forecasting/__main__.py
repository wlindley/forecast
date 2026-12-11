"""Module entrypoint enabling `python3 -m forecasting ...`.

User docs:
    Run `python3 -m forecasting {status,switch,backfill,run,snapshot}` to inspect
    or update the active-forecaster schedule, issue forecasts, and build
    `active_model` status snapshots.

Maintainer docs:
    Thin delegation stub forwarding directly to `forecasting.cli.main`.
"""
from __future__ import annotations

from forecasting.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
