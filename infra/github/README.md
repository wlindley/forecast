# infra/github: repo settings kept as code

The `main` branch ruleset, applied by hand with `gh api` (GitHub has no
"apply on merge" for rulesets). Design: [`docs/design/issue-1.md`](../../docs/design/issue-1.md) §12.

## Usage (owner, from laptop)
```bash
RULESET=$(gh api repos/wlindley/forecast/rulesets -q '.[] | select(.name=="protect-main") | .id')
gh api -X PUT repos/wlindley/forecast/rulesets/$RULESET --input infra/github/ruleset-main.json
gh api repos/wlindley/forecast/rulesets/$RULESET -q '.rules[].type'   # expect required_status_checks
```

What the ruleset enforces on `main`:
- Changes arrive by PR (no direct pushes) with **1 approval**. Because the agent
  opens PRs as the `forecast-agent` GitHub App, you approve and merge them
  normally without bypassing the ruleset.
- The **`unit-tests`** check from `.github/workflows/tests.yml` must pass,
  and it must be reported by GitHub Actions (`integration_id` 15368), so a
  hand-made commit status with the same name doesn't count.
- No force-pushes or deletion. Admins (you) can still bypass in an emergency.

## Maintainer notes
- **Tests:** `python3 tools/run_tests.py infra/github/tests` (also run by CI).
  They pin the approval count to 1 and require the check name in the ruleset
  to equal the job `name:` in `tests.yml`. Renaming the job without updating
  the ruleset would block every PR forever, so the test fails first.
- `strict_required_status_checks_policy` is `false`: a PR doesn't have to be
  rebased on the newest `main` before merging. Turn it on if two PRs ever
  merge green but break `main` together.
- Adding a new `<pkg>/tests/` directory is auto-discovered by
  `tools/run_tests.py` inside the single `unit-tests` job in `tests.yml` (no
  workflow edits required), so the ruleset only ever needs one check name.
