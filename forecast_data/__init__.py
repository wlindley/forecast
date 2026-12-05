"""Electrical load data pipeline, storage, backup, and exploration package.

User docs:
    Provides canonical 5-minute UTC domain models (`forecast_data.models`) and
    external I/O boundaries (`forecast_data.boundaries`) for ingesting,
    storing, backing up, and exploring HeatpumpMonitor.org and NZ EMI
    electrical load datasets. See `forecast_data/README.md` for usage and
    CC BY 4.0 attribution requirements.

Maintainer docs:
    Modules follow a strict one-way DAG rooted at `models` and `boundaries`.
    `models` and `boundaries` depend only on the Python standard library so
    every unit test can run quickly without external services or mocks.
"""
