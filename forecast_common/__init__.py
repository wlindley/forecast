"""Stdlib-only shared primitives (`clock`, `validation`, `files`, `pricing`, `subprocess_util`, `testing`).

User docs:
    Import leaf helpers from their focused submodules (`forecast_common.clock`,
    `forecast_common.validation`, `forecast_common.files`,
    `forecast_common.subprocess_util`, and `forecast_common.testing`), or import
    shared LLM pricing helpers (`ModelRates`, `TokenUsage`, `model_family`,
    `rates_for_model`, `estimate_usd`, `rate_table_dict`) from `forecast_common`.

Maintainer docs:
    Root leaf package of the repository DAG: must import only the Python 3.12
    standard library so stdlib-only packages (`status_page`, `tools`) and
    staged services (`forecast_data`) can depend on it without third-party
    packages. Never import `forecast_common` from root-owned
    `infra/deploy/forecast_deploy` or standalone Cloud Functions.
"""
from __future__ import annotations

from forecast_common.pricing import (
    FALLBACK_RATE,
    FAMILY_RATES,
    RATE_TABLE_VERSION,
    ModelRates,
    TokenUsage,
    estimate_usd,
    model_family,
    rate_table_dict,
    rates_for_model,
)

__all__ = [
    "FALLBACK_RATE",
    "FAMILY_RATES",
    "ModelRates",
    "RATE_TABLE_VERSION",
    "TokenUsage",
    "estimate_usd",
    "model_family",
    "rate_table_dict",
    "rates_for_model",
]
