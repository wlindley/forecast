# infra/github: repo settings kept as code

The `main` branch ruleset and repository merge settings, applied by hand with
`gh api` (GitHub has no "apply on merge" for rulesets). Designs:
[`docs/design/issue-1.md`](../../docs/design/issue-1.md) §12 and
[`docs/design/issue-82.md`](../../docs/design/issue-82.md) §7.2.

## Usage (owner, from laptop)

Enable native auto-merge and automatic branch deletion after merge (one-time):
```bash
gh api -X PATCH repos/wlindley/forecast -F allow_auto_merge=true -F delete_branch_on_merge=true
```

Apply the `protect-main` branch ruleset:
```bash
RULESET=$(gh api repos/wlindley/forecast/rulesets -q '.[] | select(.name=="protect-main") | .id')
gh api -X PUT repos/wlindley/forecast/rulesets/$RULESET --input infra/github/ruleset-main.json
gh api repos/wlindley/forecast/rulesets/$RULESET -q '.rules[].type'   # expect required_status_checks
```

What the ruleset enforces on `main`:
- Changes arrive by PR (no direct pushes) with **1 approval**. Because the agent
  opens PRs as the `forecast-agent` GitHub App, you approve them normally
  without bypassing the ruleset.
- `dismiss_stale_reviews_on_push` is `false` so your approval survives trivial
  conflict-resolution pushes by the PR shepherd (non-trivial changes disarm
  auto-merge and pause for a fresh approval; see `docs/design/issue-82.md`).
- The **`unit-tests`** check from `.github/workflows/tests.yml` must pass on a
  branch up to date with `main` (`strict_required_status_checks_policy: true`),
  and it must be reported by GitHub Actions (`integration_id` 15368), so a
  hand-made commit status with the same name doesn't count.
- No force-pushes or deletion. Admins (you) can still bypass in an emergency.

## Maintainer notes
- **Tests:** `python3 tools/run_tests.py infra/github/tests` (also run by CI).
  They pin the approval count (`1`), `dismiss_stale_reviews_on_push: false`,
  `strict_required_status_checks_policy: true`, and require the check name in
  the ruleset to equal the job `name:` in `tests.yml`. Renaming the job without
  updating the ruleset would block every PR forever, so the test fails first.
- Pairing `strict_required_status_checks_policy: true` with repo
  `allow_auto_merge: true` acts as a lightweight merge queue so two
  separately-green PRs cannot break `main` when combined.
- Adding a new `<pkg>/tests/` directory is auto-discovered by
  `tools/run_tests.py` inside the single `unit-tests` job in `tests.yml` (no
  workflow edits required), so the ruleset only ever needs one check name.
