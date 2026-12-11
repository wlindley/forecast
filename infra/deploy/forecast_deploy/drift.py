"""Read-only drift detection between installed and checked-out `forecast_deploy`.

User docs:
    Call `detect_helper_drift(source_dir)` to list relative file paths that
    differ between the running installed `forecast_deploy` package and
    `<source_dir>/infra/deploy/forecast_deploy`, or call
    `format_helper_drift_hint(source_dir)` to build an operator hint pointing
    to `sudo bash infra/deploy/setup.sh`.

Maintainer docs:
    Leaf module (Python 3.12 stdlib only, zero internal imports). Compares file
    contents via SHA-256 without following symlinks or importing checked-out
    code, and treats filesystem errors (`OSError`) as no-drift so diagnostic
    hints never mask the underlying validation failure.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

_IGNORED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo")
_MAX_LISTED_FILES = 5
_CHECKOUT_REL = Path("infra") / "deploy" / "forecast_deploy"
_NON_REGULAR_MARKER = "<non-regular>"


def _snapshot_tree(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dpath = Path(dirpath)
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname == "__pycache__":
                continue
            child = dpath / dname
            if child.is_symlink():
                # Why: never traverse symlinks out of the checkout tree.
                snapshot[child.relative_to(root).as_posix()] = _NON_REGULAR_MARKER
            else:
                kept_dirs.append(dname)
        dirnames[:] = kept_dirs
        for fname in sorted(filenames):
            if fname.endswith(_IGNORED_SUFFIXES):
                continue
            fpath = dpath / fname
            rel = fpath.relative_to(root).as_posix()
            if fpath.is_symlink() or not fpath.is_file():
                snapshot[rel] = _NON_REGULAR_MARKER
            else:
                snapshot[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return snapshot


def detect_helper_drift(source_dir: Path, *, installed_dir: Path | None = None) -> tuple[str, ...]:
    """Return sorted relative paths differing between installed and checked-out helpers."""
    installed = installed_dir if installed_dir is not None else Path(__file__).resolve().parent
    checkout = source_dir / _CHECKOUT_REL
    if not installed.is_dir() or not checkout.is_dir() or checkout.is_symlink():
        return ()
    try:
        if installed.resolve() == checkout.resolve():
            return ()
        installed_snap = _snapshot_tree(installed)
        checkout_snap = _snapshot_tree(checkout)
    except OSError:
        return ()
    keys = sorted(set(installed_snap) | set(checkout_snap))
    return tuple(key for key in keys if installed_snap.get(key) != checkout_snap.get(key))


def format_helper_drift_hint(source_dir: Path, *, installed_dir: Path | None = None) -> str | None:
    """Return an actionable `setup.sh` hint when installed and checked-out helpers differ."""
    changed = detect_helper_drift(source_dir, installed_dir=installed_dir)
    if not changed:
        return None
    installed = installed_dir if installed_dir is not None else Path(__file__).resolve().parent
    shown = ", ".join(changed[:_MAX_LISTED_FILES])
    if len(changed) > _MAX_LISTED_FILES:
        shown += f", ... (+{len(changed) - _MAX_LISTED_FILES} more)"
    return (
        f"Hint: installed forecast_deploy ({installed}) differs from checked-out "
        f"infra/deploy/forecast_deploy ({shown}). If deploying a newer commit that "
        f"updated infra/deploy/, refresh the host helper with: sudo bash infra/deploy/setup.sh"
    )
