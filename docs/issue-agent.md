# Issue Agent Harness

An agent that turns GitHub issues on `wlindley/forecast` into a conversation:
it asks clarifying questions, posts plans for review, and implements approved
features as PRs.

## How it runs (event-driven, primary)

```mermaid
flowchart LR
  E["GitHub event (issues / issue_comment / 30m schedule / dispatch)"] --> WF["issue-agent.yml (if sender == wlindley)"]
  WF --> R["self-hosted runner on agents-vm (forecast-agent)"]
  R --> D["dispatch.py (worker pool + active re-poll) + app_token.py"]
  D --> GS["github_source.py -> thread.py"]
  D --> WS["workspace.py (ephemeral local clones)"]
  D --> P["prompt.py + worker_prompt.md"]
  D --> FB["FallbackRunner -> AgyRunner (agy headless)"]
  FB --> GH[("GitHub as forecast-agent[bot]")]
```

- **Workflow:** `.github/workflows/issue-agent.yml` runs on the self-hosted
  runner (`[self-hosted, forecast-agent]`) on `agents-vm` (design:
  [`docs/design/issue-1.md`](design/issue-1.md)).
- **Identity:** mints a 1-hour installation token for the `forecast-agent`
  GitHub App (`tools/issue_agent/app.json` + private key at
  `~forecast-agent/.config/forecast-agent/app.pem` on the VM). `TokenCache`
  refreshes the token every 30 min and passes `GH_TOKEN` per subprocess
  without mutating `os.environ`. Bot PRs trigger the required `unit-tests` CI
  check, and you can approve them without bypassing the `main` ruleset.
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
- **Modules (`tools/issue_agent/`, Python stdlib only):**
  - `thread.py` — pure pending rules (`Trust`, `pending`, `unanswered_requests`).
  - `github_source.py` — `gh` I/O, paginated REST comments/reviews, and 👀 (`eyes`) acknowledgements.
  - `agy_runner.py` — `agy` subprocess boundary (`AgentRunner` protocol).
  - `model_policy.py` + `models.json` — model chains, quota classifier, `FallbackRunner`.
  - `prompt.py` + `worker_prompt.md` — worker prompt with pre-filtered trusted transcript.
  - `app_token.py` + `app.json` — RS256 App JWT (`openssl`) → installation token + thread-safe `TokenCache`.
  - `workspace.py` — ephemeral per-thread local git clones (`GitCloneWorkspace`) with guaranteed cleanup.
  - `dispatch.py` — bounded worker pool (`--max-workers`), 👀 acknowledgements, active re-polling (`--poll-interval`, `--pickup-window`), and request deduplication.
  - `smoke.py` — run by `.github/workflows/agy-smoke.yml` (manual) to verify all models.
- **Tests:** `python3 -m unittest discover -s tools/issue_agent/tests -t tools`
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

## Fallback harness (Antigravity conversation subagents)

Kept as a fallback until the event-driven runner is verified on real threads
(design §3.5 steps 4–5):
- `tools/issue_agent/wait_for_work.sh` polls `github_source.py` every 5 minutes.
- Runs inside an Antigravity conversation and stops when that VM pauses.
  Restart by asking the conversation agent to "restart the issue agent per
  `docs/issue-agent.md`".
- Workflow changes (`.github/workflows/`) always require `wlindley` or this
  fallback harness, because the `forecast-agent` App intentionally has no
  `Workflows` permission.
