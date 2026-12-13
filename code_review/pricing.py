"""Estimated API-equivalent USD cost calculation for judge models.

User docs:
    Call `estimate_usd(model_id, usage)` to estimate API-equivalent dollar cost
    from token counts for monthly spend telemetry and optional USD budget caps.

Maintainer docs:
    Re-exports the canonical stdlib-only pricing table from `forecast_common`
    so `code_review` and `status_page` (`ops_harness`) stay single-sourced.
"""
from __future__ import annotations

from forecast_common import ModelRates, estimate_usd, rates_for_model

__all__ = ["ModelRates", "estimate_usd", "rates_for_model"]
