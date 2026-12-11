"""Stdlib-only atomic deployment package for `forecast-data` on `agents-vm`.

User docs:
    Run `python3 -m forecast_deploy <subcommand>` (stage, switch, rollback,
    status, or deploy) to manage atomic immutable `forecast-data` releases.

Maintainer docs:
    Self-contained root-executed deployment package with zero third-party or
    cross-repo runtime imports; see `forecast_deploy.cli` and `boundaries`.
"""
