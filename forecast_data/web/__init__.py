"""Local HTTP web explorer package (`127.0.0.1:8080`, zero external web deps)."""
from forecast_data.web.app import ForecastHttpServer, create_server

__all__ = ["ForecastHttpServer", "create_server"]
