"""Local HTTP web explorer package (`127.0.0.1:8080`, zero external web deps).

User docs:
    Import `ForecastHttpServer` and `create_server` to serve the interactive
    Electrical Load Explorer UI and read-only `/api/*` endpoints.

Maintainer docs:
    Thin package facade over `forecast_data.web.app`.
"""
from forecast_data.web.app import ForecastHttpServer, create_server

__all__ = ["ForecastHttpServer", "create_server"]
