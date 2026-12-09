# `forecast_common`

Stdlib-only leaf package providing shared clocks, strict input validators, atomic file helpers, subprocess utilities, and CI test helpers across the `forecast` repository.

## User / Consumer Guide

Import helpers directly from their focused submodules:

- `forecast_common.clock` — `Clock` ABC, `SystemClock`, `require_utc`, `format_iso_utc`, `parse_iso_utc`.
- `forecast_common.validation` — `require_non_empty_str`, `require_non_neg_int`, `require_pos_int`, `require_finite_float`, `require_timezone`, `validate_sha256_hex`, `validate_path_id`.
- `forecast_common.files` — `atomic_write_text`, `swap_directory_atomic`, `sha256_file`.
- `forecast_common.subprocess_util` — `RunCommand`, `format_process_error`.
- `forecast_common.testing` — `FakeClock`, `MYPY_FLAGS`, `assert_mypy_passes`, `assert_bash_syntax_and_shellcheck` (for unit tests only; never imported by production runtime modules).

Run the package test suite (including its `mypy` gate):

```bash
python3 tools/run_tests.py forecast_common/tests
```

## Developer / Maintainer Guide

### Strict One-Way DAG & Dependency Invariants

- **Stdlib-only**: `forecast_common` must import **only** the Python 3.12 standard library so stdlib-only packages (`status_page`, `tools`) stay zero-dependency.
- **Internal DAG**: `clock.py`, `validation.py`, `files.py`, and `subprocess_util.py` are mutually independent leaf modules. Only `testing.py` imports siblings (`clock.py` and `subprocess_util.py`).
- **Deployment & trust boundaries**:
  - Staged alongside `forecast_data/` into `/opt/forecast-data/releases/<id>/` by `infra/deploy/forecast_deploy/deployer.py`.
  - **Never** import `forecast_common` at runtime from root-owned `infra/deploy/forecast_deploy/` (security boundary) or standalone Cloud Functions (`infra/budget-guard/`, `infra/webhook-dispatch/`), though their `tests/` suites may import `forecast_common.testing`.
