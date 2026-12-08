"""Module entrypoint enabling `python3 -m status_page ...`."""
from __future__ import annotations

from status_page.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
