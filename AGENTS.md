# Agent Guidance for `wlindley/forecast`

This file records repository-wide rules that all automated and interactive coding agents must follow to prevent architectural drift. Read root [`README.md`](README.md) for product-level goals, VM constraints, and product decisions before planning or implementing changes.

## Thin GitHub Actions Workflows (Mandatory)

Keep `.github/workflows/*.yml` files **as small as possible** and put all shell logic in checked-in scripts under `infra/workflows/`:

1. **YAML is declarative wiring only**: `.github/workflows/*.yml` may contain only workflow metadata (`name`, `on`, `permissions`, `concurrency`, `if`, `runs-on`, `timeout-minutes`, `environment`), marketplace actions (`uses:`), `env:` mappings passing GitHub context/inputs safely, and single-line `run:` invocations of a checked-in script.
2. **One script per workflow**: Every `run:` step MUST be a single line matching:
   ```yaml
   run: bash infra/workflows/<name>.sh
   ```
   or, when a marketplace action (e.g., `actions/upload-artifact@v4`) must run between phases, a single subcommand:
   ```yaml
   run: bash infra/workflows/<name>.sh <subcommand>
   ```
   Never inline multiline `run: |` blocks, conditionals, loops, pipes, or chained shell commands in `.github/workflows/*.yml`.
3. **Reuse `infra/workflows/lib.sh`**: Put shared workflow helpers (such as `add_local_bin_to_path`, `fetch_status_data`, `fetch_status_data_file`, `push_status_data`) in `infra/workflows/lib.sh` instead of duplicating boilerplate across scripts.
4. **Script standards**: Every `infra/workflows/*.sh` entrypoint must:
   - Start with `#!/usr/bin/env bash` and `set -euo pipefail`, and be executable (`chmod +x`).
   - Keep functions short (`< 30 LoC`) and guard execution with `if [[ ${BASH_SOURCE[0]} == "$0" ]]; then main "$@"; fi` so functions can be sourced in unit tests.
   - Pass `bash -n` and `shellcheck -x`.
5. **Automated drift gate**: `infra/workflows/tests/test_workflows.py` enforces this rule across every `.github/workflows/*.yml` file and lints every `infra/workflows/*.sh` script on every CI run. Update or add unit tests there whenever adding or changing workflow scripts.

## Core Engineering Rules

- **Architecture & modularity**: Follow OOP/SOLID/DRY, strict one-way module DAG (`quality/contract/layers.json`), thin entrypoints, and short focused functions (`< 30 LoC`).
- **Avoid comments and docstrings**: Do not write inline comments or docstrings; rely on clear naming and structure instead (keep only tool-required directives such as shebangs, `# shellcheck`, and `# type: ignore`).
- **Python-specific**: Never use `pickle` for serialization; use versioned explicit codecs with integrity checks.
- **Documentation**: Do not create User/Consumer or Developer/Maintainer docs, subdirectory `README.md` files, or `docs/design/` files. Update root [`README.md`](README.md) only when a product-level goal or decision changes, and keep [`infra/setup-vm.sh`](infra/setup-vm.sh) and [`infra/VM_SETUP.md`](infra/VM_SETUP.md) up to date whenever VM setup or host services change.
- **Reuse `forecast_common/`**: Check `forecast_common/` before writing clocks, UTC ISO helpers, validators, atomic file writes, subprocess helpers, or `mypy`/`shellcheck` test harnesses.
- **Testing & TDD**: Run `python3 tools/run_tests.py` (or targeted suite paths). No mocking frameworks (`unittest.mock`, `MagicMock`, `patch`); use minimal hand-written fakes only at external boundaries.
- **Quality conformance ratchet**: Never add entries to `quality/contract/allowlist.json` or edit `quality/contract/layers.json` unless explicitly instructed.
- **Workflow permissions**: The autonomous `issue-agent` (`forecast-agent[bot]`) intentionally lacks GitHub `workflows` permission and must never edit `.github/workflows/` (though it can freely edit and test `infra/workflows/*.sh`).
