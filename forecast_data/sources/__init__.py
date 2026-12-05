"""Upstream data source parsers and HTTP clients.

User docs:
    Import source clients and pure parsers from:
    - `forecast_data.sources.nz_emi_common` (shared NZ EMI RTD batch & accumulator)
    - `forecast_data.sources.nz_emi_hist` (NZ EMI daily RTD CSVs + NSP table)
    - `forecast_data.sources.nz_emi_live` (NZ EMI live 5m RTD JSON API)
    - `forecast_data.sources.heatpump` (HeatpumpMonitor.org catalog & timeseries)

Maintainer docs:
    `nz_emi_common` depends only on `forecast_data.models`. Source client modules
    sit directly above `forecast_data.models`, `forecast_data.boundaries.http`,
    and (for NZ EMI) `nz_emi_common` in the strict one-way DAG. Pure parsing
    functions are kept decoupled from `HttpClient` so both parsers and clients
    are directly testable with hand-written fakes.
"""
