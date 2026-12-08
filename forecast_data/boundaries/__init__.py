"""External I/O boundaries (clock, HTTP, GCS object store).

User docs:
    Import abstract base classes and thin concrete adapters from this package
    when wiring production services, or substitute minimal hand-written fakes
    in unit tests.

Maintainer docs:
    Every external side effect (wall clock, HTTP, subprocess `gcloud`) lives
    here behind a minimal `abc.ABC` interface so domain and service layers stay
    pure, statically checked, and testable without mocking frameworks.
"""
from forecast_data.boundaries.clock import Clock, SystemClock
from forecast_data.boundaries.http import HttpClient, RequestsHttpClient, default_retry
from forecast_data.boundaries.object_store import GcsCliObjectStore, ObjectStore

__all__ = [
    "Clock",
    "GcsCliObjectStore",
    "HttpClient",
    "ObjectStore",
    "RequestsHttpClient",
    "SystemClock",
    "default_retry",
]
