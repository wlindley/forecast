# Issue Agent Harness

An agent that turns GitHub issues on `wlindley/forecast` into a conversation:
it asks clarifying questions, posts plans for review, implements approved
features as PRs, and shepherds owner-approved PRs to merge.

## How it runs

```mermaid
flowchart LR
  E["GitHub event (issues / issue_comment / 30m schedule backup)"] --> WF["issue-agent.yml (if sender == wlindley)"]
  PR["PR review / approval / main push / failed check_run"] --> WH["Cloud Run webhook-dispatch (HMAC + sender check)"]
  WH -- "workflow_dispatch (main)" --> WF
  WF --> R["self-hosted runner on agents-vm (forecast-agent)"]
  R --> D["dispatch.py (worker pool + active re-poll) + app_token.py"]
  D --> GS["github_source.py -> thread.py + shepherd_policy.py"]
  D --> WS["workspace.py (ephemeral local clones)"]
  D --> P["prompt.py + worker_prompt.md + shepherd_prompt.md"]
  D --> SH["shepherd.py + conflict_check.py + shepherd_git.py + shepherd_github.py"]
  D --> FB["FallbackRunner -> AgyRunner (agy headless)"]
  FB --> GH[("GitHub as forecast-agent[bot]")]
```

- **Workflow:** `.github/workflows/issue-agent.yml` runs on the self-hosted
  runner (`[self-hosted, forecast-agent]`) on `agents-vm` (design:
  [`docs/design/issue-1.md`](design/issue-1.md)). Job-scoped `concurrency`
  (`group: issue-agent`) serializes runs without letting skipped bot or
  third-party events evict a queued owner run.
- **PR review & shepherd wakeup (`infra/webhook-dispatch/`):** `pull_request_review*`
  triggers are omitted from `issue-agent.yml` so fork PRs can never run on
  `agents-vm`. Instead, the `forecast-agent` App sends review (including bare
  owner approvals), inline review comment, `push` on `main`, and failed
  `unit-tests` `check_run` webhooks to a Cloud Run function that verifies
  `X-Hub-Signature-256` and event-scoped trusted senders (`wlindley`, plus
  `AGENT_LOGINS` for `push`/`check_run`), then dispatches `issue-agent.yml` on
  `main` (design: [`docs/design/issue-82.md`](design/issue-82.md)). The
  30-minute `schedule` trigger stays as a $0 backup.
- **Identity:** mints a 1-hour installation token for the `forecast-agent`
  GitHub App (`tools/issue_agent/app.json` + private key at
  `~forecast-agent/.config/forecast-agent/app.pem` on the VM). `TokenCache`
  refreshes the token every 30 min and passes `GH_TOKEN` per subprocess
  without mutating `os.environ`. Bot PRs trigger the required `unit-tests` CI
  check, and `wlindley` can approve them without bypassing the `main` ruleset.
  Changes to `.github/workflows/` always require `wlindley`, because the App
  intentionally has no `Workflows` permission.
- **Parallelism & workspace isolation:** `dispatch.py` runs up to
  `--max-workers` threads concurrently (default `2`, leaving RAM headroom on
  `e2-medium`). Each worker runs in an ephemeral local git clone
  (`workspace.py`, `git clone --local` with `origin` URL and local bot git
  config copied, fetched fresh, and deleted on exit) so sibling workers never
  collide on branches or `.git` locks. While at least one worker is active, a
  slot is free, and elapsed time is under `--pickup-window` (default `45m`),
  the dispatcher re-polls every `--poll-interval` (default `30s`) to pick up
  staggered arrivals without waiting for the Actions job to finish; in-flight
  tracking and unanswered-request fingerprints prevent duplicate runs or
  spin-retries.
- **Model fallback:** `FallbackRunner` tries `models.json` `heavy` chain in
  order (default model → Claude Opus), falling back only on quota errors.
- **Logs:** public Actions logs print only a short per-thread summary
  (status, model, duration, tokens). Full raw `agy` output is written to
  `~forecast-agent/logs/agent-runs/*.json` and shipped privately to Cloud
  Logging by the Ops Agent.
- **Modules (`tools/issue_agent/`, stdlib + `forecast_common`):**
  - `boundaries.py` — `AgentRunner`, `ShepherdGit`, `ShepherdGitHub`, `ShepherdPRSource` protocols and value objects.
  - `thread.py` — pure pending rules (`Trust`, `pending`, `unanswered_requests`).
  - `conflict_check.py` — pure diff3 parser, deterministic trivial-merge verifier, and fail-closed verdict parser.
  - `shepherd_policy.py` — owner approval eligibility, unanswered-comment precedence, workflow guard, and escalation formatting.
  - `github_source.py` — `gh` I/O, paginated REST comments/reviews (with inline file/line locations), PR review/check states, and 👀 (`eyes`) acknowledgements.
  - `shepherd_git.py` & `shepherd_github.py` — git merge/snapshot adapter and `--match-head-commit` merge/auto-merge client.
  - `shepherd.py` — approved-PR landing state machine (deterministic fast path, offline `agy` conflict/CI resolution, disarm-before-push guard).
  - `agy_runner.py` — `agy` subprocess boundary (`AgyRunner` implementing `AgentRunner`).
  - `model_policy.py` + `models.json` — model chains, quota classifier, `FallbackRunner`.
  - `prompt.py` + `worker_prompt.md` + `shepherd_prompt.md` — worker and offline shepherd prompts with pre-filtered trusted transcripts.
  - `app_token.py` + `app.json` — RS256 App JWT (`openssl`) → installation token + thread-safe `TokenCache`.
  - `workspace.py` — ephemeral per-thread local git clones (`GitCloneWorkspace`) with guaranteed cleanup.
  - `dispatch.py` — bounded worker pool (`--max-workers`), shepherd + worker dispatch with unified `in_flight` locking, 👀 acknowledgements, active re-polling (`--poll-interval`, `--pickup-window`), and request deduplication.
  - `smoke.py` — run by `.github/workflows/agy-smoke.yml` (manual) to verify all models.
- **Tests:** `python3 tools/run_tests.py tools/issue_agent/tests`
- **CI:** `.github/workflows/tests.yml` runs every test suite on GitHub-hosted
  runners; its `unit-tests` check is required to merge (`infra/github/`).

## Rules: what counts as pending

1. Only open issues **authored by `wlindley`**, and open PRs opened by a
   trusted identity (`wlindley` or `forecast-agent[bot]`) whose body contains
   the agent marker.
2. Only entries (body, comments, reviews, inline review comments) by `wlindley`
   or marked entries by `forecast-agent[bot]` are trusted; **everyone else is
   ignored** and never enters the model prompt.
3. Every agent comment and PR body starts with `🤖 **Agent:**` and contains
   the hidden marker `<!-- forecast-agent -->`.
4. A thread is pending when its latest trusted entry is an unmarked `wlindley`
   entry.
