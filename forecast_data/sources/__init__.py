"""Upstream data source parsers and HTTP clients.

User docs:
    Import source clients and pure parsers from:
    - `forecast_data.sources.nz_emi_hist` (NZ EMI daily RTD CSVs + NSP table)
    - `forecast_data.sources.nz_emi_live` (NZ EMI live 5m RTD JSON API)
    - `forecast_data.sources.heatpump` (HeatpumpMonitor.org catalog & timeseries)

Maintainer docs:
    Every source module sits directly above `forecast_data.models` and
    `forecast_data.boundaries.http` in the strict one-way DAG. Pure parsing
    functions are kept decoupled from `HttpClient` so both parsers and clients
    are directly testable with hand-written fakes.
"""
