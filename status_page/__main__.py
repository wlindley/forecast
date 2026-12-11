"""Module entrypoint enabling `python3 -m status_page ...`.

User docs:
    Run `python3 -m status_page {build,validate,list-sections,merge-history}`
    to build, validate, or inspect static status-page bundles.

Maintainer docs:
    Thin delegation stub forwarding directly to `status_page.cli.main`.
"""
from __future__ import annotations

from status_page.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
