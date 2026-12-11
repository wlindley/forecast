"""Issue-agent harness package for `wlindley/forecast`.

User docs:
    Run `PYTHONPATH=tools python3 -m issue_agent` on the self-hosted runner
    to process trusted GitHub issue and PR events via Antigravity CLI.

Maintainer docs:
    Ensures the repository root is importable when invoked via `PYTHONPATH=tools`
    so `issue_agent` modules can import leaf helpers from `forecast_common`.
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if (_REPO_ROOT / "forecast_common").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
