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

## Design & Planning Process

For non-trivial designs (new modules, public interface/schema changes, cross-package refactors, or infra/security boundary changes) — **after** resolving any clarifying questions:

1. **Explore deeply**: Think through all details and generate **at least 5 genuinely distinct alternatives** (no strawmen). You may draft a longer internal technical spec (module DAG, interfaces, boundary test cases) for implementation, but do not present that longer spec for user review.
2. **Clean-room critique**: Pass a neutral, read-only packet (problem, repo constraints, draft design, and alternatives — without preference framing) to a **clean subagent** using the runtime's `pro`/high-tier model to critique and recommend improvements. Never spawn nested `agy` CLI subprocesses; if no native subagent tool is available, state explicitly in the brief that clean-room critique was unavailable.
3. **Integrate selectively**: Evaluate the critique and incorporate what improves the design.
4. **Present concisely for approval**: Keep the user-facing design brief **`< 500` words** (for particularly complex designs it may exceed 500 words, but keep it as concise as possible with a **hard upper limit of `1000` words**):
   - Recommended design with **pros and cons**.
   - **Key decisions** as bullet points.
   - **Rejected alternatives** as bullet points (1–3 sentences each: what it is and why it was rejected).
   - **Open questions & decisions needed** combined at the end as a **numbered list** so the user can reply by number.

Exemptions: trivial edits, small bug fixes, `shepherd`, `verifier`, `manual-step` help threads, and the reviewer subagent itself (no recursion).

## Manual Steps Handoff (Mandatory)

Whenever an issue or PR requires manual steps from `wlindley` (for example: `.github/workflows/*.yml` edits, `sudo bash infra/setup-vm.sh` / `infra/deploy/setup.sh`, Cloud Run deploys, GitHub App/ruleset/secret updates, or runner registration — never solely to merge a PR), create a dedicated GitHub issue:

1. **Metadata**: Assign to `wlindley` and apply label `manual-step` (ensure the label exists idempotently with `gh label create manual-step --description "Manual steps required from repo owner" --color D93F0B --force`).
2. **Marker header**: Begin the issue body with:
   ```markdown
   🤖 **Agent:** Manual steps required: <summary>
   <!-- forecast-agent -->
   <!-- forecast-agent:manual-step -->
   ```
3. **Required sections**:
   - `Triggered by: #<number>` linking the originating issue or PR.
   - `## Steps`: concrete, copy-paste-runnable step-by-step commands pre-filled with real values (clearly flag any interactive or secret-entry step).
   - `## Verification`: exact observable checks confirming the steps succeeded (and explicitly note anything outside `forecast-agent`'s least-privilege visibility).
4. **Cross-link & lifecycle**: Link the newly created `manual-step` issue from the originating thread. Open `manual-step` issues stay silent until `wlindley` comments on them for help or clarification, and `issue-agent` automatically verifies them when `wlindley` closes them — reopening on concrete check failure, leaving closed on pass or unverifiable steps, and skipping verification if closed as "Not planned".
5. **Pre-merge vs. post-merge timing**:
   - **Pre-merge steps** (required *before* a PR can merge — e.g., `.github/workflows/*.yml` edits `forecast-agent` cannot push, or GitHub secrets/App permissions): open the `manual-step` issue **at the same time as the PR** and link it from the PR.
   - **Post-merge steps** (required *after* a PR merges — e.g., `infra/setup-vm.sh`, `infra/agents-vm/**`, `infra/deploy/**`, `infra/forecast-backtest/**`, `infra/forecast-data/{setup,lib}.sh`, `infra/budget-guard/**`, `infra/webhook-dispatch/**`, `infra/github/ruleset-main.json`, `infra/status-page/{enable-pages,install-agents-vm-snapshots}.sh`, or custom post-merge DB/backfill commands): do **not** open an issue before merge. Document any custom post-merge commands under a `## Post-merge steps` heading in the PR description (or rely on automatic path detection for non-auto-deployed `infra/` files), and `.github/workflows/post-merge-manual-steps.yml` will automatically create and cross-link the `manual-step` issue upon merge (skipping duplicates if a pre-merge issue already tracks the PR, or if the PR body includes `<!-- manual-step: none: <reason> -->`).
