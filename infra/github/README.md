# infra/github: repo settings kept as code

The `main` branch ruleset, applied by hand with `gh api` (GitHub has no
"apply on merge" for rulesets). Design: [`docs/design/issue-1.md`](../../docs/design/issue-1.md) §12.

## Usage (you, from your laptop, after this PR merges)
```bash
RULESET=$(gh api repos/wlindley/forecast/rulesets -q '.[] | select(.name=="protect-main") | .id')
gh api -X PUT repos/wlindley/forecast/rulesets/$RULESET --input infra/github/ruleset-main.json
gh api repos/wlindley/forecast/rulesets/$RULESET -q '.rules[].type'   # expect required_status_checks
```

What the ruleset enforces on `main`:
- Changes arrive by PR (no direct pushes) with **1 approval**. Until the
  agent posts as its own GitHub App (design §13), it posts as you, so you
  bypass this rule when merging its PRs. After cutover you approve them.
- The **`unit-tests`** check from `.github/workflows/tests.yml` must pass,
  and it must be reported by GitHub Actions (`integration_id` 15368), so a
  hand-made commit status with the same name doesn't count.
- No force-pushes or deletion. Admins (you) can still bypass in an emergency.

## Maintainer notes
- **Tests:** `python3 -m unittest discover -s infra/github/tests` (also run by CI).
  They pin the approval count to 1 and require the check name in the ruleset
  to equal the job `name:` in `tests.yml`. Renaming the job without updating
  the ruleset would block every PR forever, so the test fails first.
- `strict_required_status_checks_policy` is `false`: a PR doesn't have to be
  rebased on the newest `main` before merging. Turn it on if two PRs ever
  merge green but break `main` together.
- To add a new test suite, add a step to `tests.yml`. It's one job on purpose,
  so the ruleset only ever needs one check name.
