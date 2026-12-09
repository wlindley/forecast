"""Stdlib-only shared primitives (`clock`, `validation`, `files`, `subprocess_util`, `testing`).

User docs:
    Import leaf helpers from their focused submodules (`forecast_common.clock`,
    `forecast_common.validation`, `forecast_common.files`,
    `forecast_common.subprocess_util`, and `forecast_common.testing`).

Maintainer docs:
    Root leaf package of the repository DAG: must import only the Python 3.12
    standard library so stdlib-only packages (`status_page`, `tools`) and
    staged services (`forecast_data`) can depend on it without third-party
    packages. Never import `forecast_common` from root-owned
    `infra/deploy/forecast_deploy` or standalone Cloud Functions.
"""
