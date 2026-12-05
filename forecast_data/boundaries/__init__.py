"""External I/O boundaries (clock, HTTP, GCS object store).

User docs:
    Import protocol interfaces and concrete adapters from this package when
    wiring production services, or substitute hand-written fakes in tests.

Maintainer docs:
    Every external side effect (wall clock, sleep, HTTP, subprocess `gcloud`)
    lives here behind a `typing.Protocol` so domain and service layers stay
    pure and testable without mocking frameworks.
"""
from forecast_data.boundaries.clock import Clock, SystemClock
from forecast_data.boundaries.http import (
    HttpClient, HttpError, HttpResponse, RetryPolicy, UrllibHttpClient,
)
from forecast_data.boundaries.object_store import (
    CommandResult, GcsCliObjectStore, ObjectStore, ObjectStoreError,
)

__all__ = [
    "Clock", "CommandResult", "GcsCliObjectStore", "HttpClient", "HttpError",
    "HttpResponse", "ObjectStore", "ObjectStoreError", "RetryPolicy",
    "SystemClock", "UrllibHttpClient",
]
