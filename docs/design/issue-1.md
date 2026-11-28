# Issue #1: Event-driven issue agent (GitHub Actions + Antigravity CLI)

Status: **plan, awaiting approval**. No code changes until approved.

## 1. Findings that shape the plan

All of these come from the Antigravity CLI docs
(https://antigravity.google/docs/cli/headless/, /docs/install/, /docs/plans/,
/docs/cli/credits/, /docs/cli/reference/).

| Question | Finding |
|---|---|
| Can `agy` run unattended? | Yes. `agy -p "<prompt>"` is headless mode. `--output-format json` returns a status/usage envelope, `--dangerously-skip-permissions` auto-approves tools, and `--print-timeout` caps run time. |
| How does headless `agy` authenticate? | It uses **cached credentials from the OS keyring** (Secret Service/dbus on Linux). You sign in once interactively; over SSH the CLI prints a URL and you paste a code back. In CI with no cached sign-in, it exits with "authentication required". |
| The alternative for CI | Set `"modelProvider": "gemini"` in `~/.gemini/antigravity-cli/settings.json` and provide `GEMINI_API_KEY`. Requests then go **straight to the Gemini API**, with no account session. |
| Does usage stop automatically at my quota? (your Q2) | **Only with account sign-in.** Free and **Google AI Plus** plans get "a meaningful quota, refreshed weekly", and overage credits are only offered on Pro/Ultra. With your Google account, the agent just stops when the weekly quota runs out. I'd still set `"useG1Credits": false` to be explicit. **With an API key**, usage is billed separately on the Gemini API, **does not draw on your subscription, and has no automatic cap.** |

**Consequence:** GitHub-hosted runners are fresh VMs with no keyring and no
browser, so they can't use your subscription sign-in. To get "C + agy +
capped by my quota", the Actions jobs need to run on a **self-hosted runner**:
a VM you control where `agy` is signed in once.

## 2. Options under your constraints

| | Trigger | Runs on | Model auth | Capped by plan quota | Credentials to manage |
|---|---|---|---|---|---|
| **C2 (recommended)** | GitHub Actions events | Self-hosted runner on your VM | Your Google account (keyring) | **Yes** | None in GitHub. agy sign-in lives in the VM keyring. |
| C1 | GitHub Actions events | GitHub-hosted runner | `GEMINI_API_KEY` | **No** (separate pay-per-token) | One Actions secret |
| B′ | systemd timer, polling every 5 min (no Actions) | Your VM | Your Google account (keyring) | Yes | A GitHub token on the VM |

C2 reacts within seconds, uses your subscription, and keeps no secrets in
GitHub. Its cost is the self-hosted-runner hardening in §4. B′ is the fallback
if you'd rather not attach a runner to a public repo.

## 3. Design (C2)

```mermaid
flowchart LR
  E["GitHub event: issues / issue_comment / schedule / dispatch"] --> WF["issue-agent.yml (job if: sender is wlindley)"]
  WF --> R["self-hosted runner (your VM, label forecast-agent)"]
  R --> D["dispatch.py"]
  D --> GS["github_source.pending()"]
  GS --> T["thread.py rules"]
  D --> P["prompt.py (worker playbook)"]
  D --> A["AgyRunner: agy -p ... --output-format json"]
  A --> GH[(GitHub via gh + GITHUB_TOKEN)]
```

### 3.1 Workflow `.github/workflows/issue-agent.yml`
- Triggers:
  - `issues: [opened, edited]` and `issue_comment: [created, edited]`. These
    also cover comments in a PR's Conversation tab, and react instantly.
  - `schedule: '*/30 * * * *'` as a safety net. It picks up PR reviews and
    inline review comments, plus anything missed.
  - `workflow_dispatch` for manual runs.
  - **No** `pull_request*` / `pull_request_review*` triggers. For fork PRs,
    those run the workflow file *from the fork*, which would let a stranger
    run code on your runner. The triggers above always use the workflow
    from `main`.
- Job: `if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch' || github.event.sender.login == 'wlindley'`.
  GitHub evaluates this before it hands the job to your runner, so other
  people's events never reach the VM.
- `runs-on: [self-hosted, forecast-agent]`, `timeout-minutes: 120`, and
  `concurrency: {group: issue-agent, cancel-in-progress: false}` so only one
  agent run happens at a time. Every run handles *all* pending threads, so
  duplicate or missed events don't matter.
- `permissions: {contents: write, issues: write, pull-requests: write}`.
  `GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}` is minted per job, scoped to this
  repo, and expires when the job ends.

### 3.2 Agent identity (changes the pending rule)
With `GITHUB_TOKEN`, the agent posts as **`github-actions[bot]`**, not as you.
Events created with `GITHUB_TOKEN` don't trigger workflows, which prevents
loops. The `🤖 **Agent:**` header and marker stay for continuity.

New pending rule in `thread.py`, backward compatible with the current harness:
> Keep only entries by trusted logins (`owner` plus `agent_logins`, e.g.
> `github-actions[bot]`). A thread is pending iff the **last** trusted entry
> is by the owner and lacks the marker.

`github_source.py` finds PRs by marker, whichever trusted login opened them,
instead of only PRs authored by `wlindley`.

### 3.3 Modules (DAG: workflow → dispatch → {github_source → thread, prompt, agy_runner})
| Module | Responsibility | Public interface |
|---|---|---|
| `thread.py` (change) | Pure pending rules | `pending(threads, owner, agent_logins=frozenset())` |
| `github_source.py` (change) | gh I/O to `Thread`s | `GitHubSource(repo, owner, agent_logins, run)`, CLI `--agent-login` |
| `prompt.py` (new) | Builds the worker prompt for one thread from `worker_prompt.md` (the Worker playbook plus GEMINI.md rules, copied into the repo because the runner has no access to your `~/GEMINI.md`) | `worker_prompt(thread) -> str` |
| `agy_runner.py` (new) | External boundary: runs `agy` headless, parses the JSON envelope | `AgentRunner` protocol; `AgyRunner(timeout).run(prompt, cwd) -> RunResult(ok, error, usage)` |
| `dispatch.py` (new) | Orchestrates: pending threads oldest first, one agent run each, keeps going after a failure, exits non-zero if any failed | `dispatch(source, runner) -> int`, `main()` |

`agy` flags: `-p <prompt> --output-format json --dangerously-skip-permissions --print-timeout 45m`.
Quota exhaustion or an auth failure shows up as a failed run. The workflow
goes red (GitHub emails you), nothing is posted, and the thread stays
pending, so the next run retries it. That costs no quota.

### 3.4 Boundary test cases
- `thread`: owner entry after a marked bot entry → pending. Marked bot entry
  last → not pending. Bot entry without the marker → ignored. Entries by
  other users → ignored. Legacy case (owner-authored marked entry last) →
  not pending. No `agent_logins` → current behaviour unchanged.
- `github_source`: marked PR opened by the bot → included. Unmarked PR →
  excluded. PR by an untrusted user → excluded. Issue by another user →
  excluded.
- `prompt`: contains kind, number, and URL. Contains the header/marker and
  "exactly one comment" rules. Rejects nothing; it's pure formatting.
- `agy_runner` (hand-written fake of the subprocess boundary only):
  SUCCESS envelope → ok with usage. ERROR envelope → not ok with error.
  Non-zero exit or non-JSON stdout → not ok. Timeout → not ok.
- `dispatch` (fake `AgentRunner`): no pending threads → no runs, exit 0. Two
  pending threads → run oldest first, exit 0. First fails → second still
  runs, exit 1.

### 3.5 Delivery (separate PRs, each commit ≤ ~100 LOC)
1. **Smoke PR (verify first):** a `workflow_dispatch`-only
   `agy-smoke.yml` that runs `agy -p "Reply with exactly: ok" --output-format json`
   on the runner. It proves the runner, keyring, and quota path work before
   anything else lands. (Biggest risk: a systemd runner service may not see
   the user's dbus keyring. See the fallback in §5 step 6.)
2. `thread.py` rule change, then `github_source.py` changes (TDD).
3. `prompt.py` + `worker_prompt.md`, `agy_runner.py`, `dispatch.py` (TDD).
4. `issue-agent.yml` + updated `docs/issue-agent.md`. The subagent harness
   stays as a fallback (your Q3).
5. After you confirm a few real threads went through: a follow-up PR removes
   `wait_for_work.sh` and the subagent docs.

## 4. Credentials without exposing them in this public repo (your Q5)

| Credential | Lives in | Exposure |
|---|---|---|
| agy Google sign-in | The VM's OS keyring, for a dedicated `forecast-agent` user | Never leaves the VM, never in GitHub |
| GitHub write access | `GITHUB_TOKEN`, minted automatically per job | Nothing stored. Scoped to this repo, expires at job end, masked in logs |
| (C1 only) `GEMINI_API_KEY` | Actions **repository secret** | Encrypted, masked in logs, not passed to fork-PR workflows |

Hardening for a self-hosted runner on a public repo:
- Repo setting **Actions → General → Fork pull request workflows → "Require
  approval for all external contributors"**.
- No `pull_request*` triggers (§3.1), plus the job-level `if:` on sender.
- A dedicated VM or user with no other secrets on it. The runner's unique
  label `forecast-agent` keeps other workflows off it.
- Nothing secret is committed. `.env` is already gitignored, and the
  workflow reads no secrets except `GITHUB_TOKEN`.

## 5. Commands you'll run (C2). Do this after approval, before PR 1 merges.

On an Ubuntu 24.04 VM (an existing box is fine; otherwise a small cloud VM
with ≥2 GB RAM):
```bash
# 1. Dedicated user, kept running without a login session
sudo adduser --disabled-password --gecos "" forecast-agent
sudo loginctl enable-linger forecast-agent
sudo apt-get update && sudo apt-get install -y git python3 gh gnome-keyring dbus-user-session libsecret-tools

# 2. As that user: install agy (follow https://antigravity.google/docs/install/), then sign in once
sudo -iu forecast-agent
agy            # over SSH it prints a URL: open it locally, paste the code back, then /quit
mkdir -p ~/.gemini/antigravity-cli
echo '{"useG1Credits": false}' > ~/.gemini/antigravity-cli/settings.json   # merge if the file exists
agy -p "Reply with exactly: ok" --output-format json   # expect "status":"SUCCESS"

# 3. Register the runner (get the token from: repo Settings → Actions → Runners → New self-hosted runner → Linux,
#    and run its download/extract lines into ~/actions-runner first)
cd ~/actions-runner
./config.sh --url https://github.com/wlindley/forecast --token <TOKEN> --labels forecast-agent --unattended
exit           # back to your sudo user
cd ~forecast-agent/actions-runner && sudo ./svc.sh install forecast-agent && sudo ./svc.sh start
```
On your laptop:
```bash
# 4. Let Actions open PRs, with read-only default token permissions (the workflow grants writes explicitly)
gh api -X PUT repos/wlindley/forecast/actions/permissions/workflow \
  -f default_workflow_permissions=read -F can_approve_pull_request_reviews=true
# 5. In the web UI: Settings → Actions → General → "Require approval for all external contributors"
```
6. After the smoke PR merges: `gh workflow run agy-smoke.yml && gh run watch`.
   If it fails with "authentication required", the service can't reach the
   keyring. The fallback is to run the runner as a `systemd --user` service
   of `forecast-agent` instead of `svc.sh`. I'll include that unit file if
   it's needed.
