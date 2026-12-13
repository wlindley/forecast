"""Auto-discovered baseline forecaster implementations and versioned codecs.

User docs:
    Instantiate built-in baselines through `forecasting.default_registry()`
    (e.g. `default_registry().create("persistence")`), or import a concrete
    module directly (`forecasting.baselines.<name>`) when needed.

Maintainer docs:
    Each non-private submodule in this package exposes a module-level
    `REGISTRATION` (`DirectForecasterRegistration` or
    `TrainableForecasterRegistration`) or `REGISTRATIONS` tuple, discovered
    automatically by `forecasting.registry.default_registry()`. Keep this
    `__init__.py` free of per-model re-exports so parallel forecaster PRs
    never conflict here.
"""
from __future__ import annotations
