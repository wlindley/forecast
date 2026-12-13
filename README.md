# forecast

Electrical load data ingestion, probabilistic forecasting, architecture conformance gates, public GitHub Pages status site, and autonomous GitHub-issue agent infrastructure for `wlindley/forecast`.

## Repository Map

| Directory | Purpose | Docs |
|---|---|---|
| `forecast_common/` | Stdlib-only shared primitives (`clock`, `validation`, `files`, `subprocess_util`, `testing`) | [`forecast_common/README.md`](forecast_common/README.md) |
| `forecast_data/` | Pluggable 5-minute load data ingestion, DuckDB/Parquet + SQLite WAL storage, GCS backup/restore, and localhost Plotly explorer | [`forecast_data/README.md`](forecast_data/README.md) |
| `forecasting/` | Forecasting contracts (`Forecaster`, `TrainableForecaster`), point-in-time DuckDB context adapter, artifact store, and persistence baseline | [`forecasting/README.md`](forecasting/README.md) |
| `backtesting/` | Validated experiment/subset/Monte Carlo specs and leak-free walk-forward fold & Pacific-calendar origin splitter | [`backtesting/README.md`](backtesting/README.md) |
| `quality/` | Deterministic architectural conformance analyzers (DAG, function depth, test hygiene, docs) and ratchet gates | [`quality/README.md`](quality/README.md) |
| `code_review/` | Advisory nightly anchored qualitative LLM code review (BARS rubrics, quote grounding, content-hash cache, quota guard) | [`code_review/README.md`](code_review/README.md), [`docs/code-review.md`](docs/code-review.md) |
| `mutation_testing/` | Advisory nightly time-boxed rotating mutation testing (Cosmic Ray adapter, hotspot x staleness scheduler, content-hash cache) | [`mutation_testing/README.md`](mutation_testing/README.md), [`docs/mutation-testing.md`](docs/mutation-testing.md) |
| `status_page/` | Static JSON bundle builder, schema validator, and append-only history store for the public status site | [`status_page/README.md`](status_page/README.md) |
| `site/` | TypeScript + React + Vite static SPA published to `https://wlindley.github.io/forecast/` | [`site/README.md`](site/README.md) |
| `tools/` | Auto-discovering test runner (`tools/run_tests.py`) and issue-agent harness (`tools/issue_agent/`) | [`docs/issue-agent.md`](docs/issue-agent.md) |
| `infra/` | VM setup (`agents-vm`, `forecast-data`, `deploy`), GitHub ruleset/App docs (`github`), thin workflow scripts (`workflows`), status-page scripts (`status-page`), and Cloud Run Functions (`budget-guard`, `webhook-dispatch`) | [`infra/deploy/README.md`](infra/deploy/README.md), [`infra/status-page/README.md`](infra/status-page/README.md), [`infra/workflows/README.md`](infra/workflows/README.md) |
| `docs/` | Harness overview and issue design records (`docs/design/issue-*.md`); agent rules in [`AGENTS.md`](AGENTS.md) | [`docs/issue-agent.md`](docs/issue-agent.md), [`AGENTS.md`](AGENTS.md) |

## Quickstart: Running Tests

```bash
python3 -m pip install -r requirements.txt
python3 tools/run_tests.py
```

`tools/run_tests.py` automatically discovers and executes every `*/tests/` suite (Python `unittest`, `mypy` typechecks, `quality` conformance ratchet, `bash -n`/`shellcheck`, and `site/` TypeScript/Vitest/Vite checks). Pass one or more suite paths to run a subset:

```bash
python3 tools/run_tests.py forecast_common/tests quality/tests
```
