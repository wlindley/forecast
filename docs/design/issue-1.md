# Issue #1: Event-driven issue agent (GitHub Actions + Antigravity CLI)

Status: **rev 8** (rev 7 implemented and live; rev 8 adds §14 for the GitHub App
webhook → Cloud Run → `workflow_dispatch` PR-review trigger, pending approval).
Region is `us-west1`, zone `us-west1-c`. §8 answers: dedicated project,
e2-medium, no egress lock yet, `main` ruleset. Autonomy (§9) becomes its own
follow-up issue.

Rev 5 adds §10 (fall back to Claude when the default model is out of quota)
and §11 (GCP budget caps, alerts plus automatic enforcement). Neither one
requires re-running `bootstrap.sh` or `add-agent.sh`.

Rev 7 (owner's answers on #1): `main` keeps **1 approval** (you bypass
until cutover), and the agent's GitHub identity becomes a **GitHub App**
instead of `GITHUB_TOKEN` (§13).

Rev 8 (owner picked option (b) on #1): adds §14 for instant, fork-safe PR
review pickup via a GitHub App webhook → Cloud Run function (`infra/webhook-dispatch/`)
→ `workflow_dispatch` on `main`.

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
| `thread.py` (change, done) | Pure pending rules | `Trust(owner, agent_logins=frozenset())`; `pending(threads, trust)`; `Thread.trusted_entries(trust)` |
| `github_source.py` (change, done) | gh I/O to `Thread`s. Comments/reviews come from the paginated REST API, because gh's GraphQL JSON drops the `[bot]` suffix on comment authors, so a user named like the App would look like the bot | `GitHubSource(repo, owner, run, *, agent_logins)`, CLI `--agent-login` |
| `prompt.py` (new) | Builds the worker prompt for one thread from `worker_prompt.md` (the Worker playbook plus GEMINI.md rules, copied into the repo because the runner has no access to your `~/GEMINI.md`) | `worker_prompt(thread) -> str` |
| `agy_runner.py` (new) | External boundary: runs `agy` headless, parses the JSON envelope | `AgentRunner` protocol; `AgyRunner(timeout).run(prompt, cwd) -> RunResult(ok, error, usage)` |
| `dispatch.py` (new) | Orchestrates: pending threads oldest first, one agent run each, keeps going after a failure, exits non-zero if any failed | `dispatch(source, runner) -> int`, `main()` |
| `model_policy.py` (new, rev 5) | Model fallback chains and quota-error classification (§10) | `ModelChain`, `FallbackRunner(make_runner, chain)` (is an `AgentRunner`) |

`agy` flags: `-p <prompt> --output-format json --dangerously-skip-permissions --print-timeout 45m`,
plus `--model <slug>` when the fallback chain picks a non-default model (§10).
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
0. **VM bootstrap PR:** `infra/agents-vm/` holds `bootstrap.sh` (idempotent
   OS setup, Ops Agent and log config), `add-agent.sh <name>` (creates one
   isolated agent user) and a README. Shell scripts are checked with
   `shellcheck` and `bash -n` before each commit. You run them yourself (§7).
1. **Smoke PR (verify first):** a `workflow_dispatch`-only
   `agy-smoke.yml` that runs `agy -p "Reply with exactly: ok" --output-format json`
   on the runner. It proves the runner, keyring, and quota path work before
   anything else lands. (Biggest risk: a systemd runner service may not see
   the user's dbus keyring. See the fallback in §7 step 9.)
   Rev 5: the smoke workflow tries **each model in both chains** (§10) and
   reports per-model ok / quota-exhausted, so a bad slug fails loudly.
   To do that it uses the real code rather than shell: `models.json`, the
   `model_policy` loader + quota classifier, and `agy_runner` move from PR 3
   into PR 1, run by a small tested `smoke.py`.
2. `thread.py` rule change, then `github_source.py` changes (TDD).
3. `prompt.py` + `worker_prompt.md`, `agy_runner.py` (with a `model`
   argument), `model_policy.py` + `models.json`, `dispatch.py` (TDD).
4. `issue-agent.yml` + updated `docs/issue-agent.md`. The subagent harness
   stays as a fallback (your Q3).
5. After you confirm a few real threads went through: a follow-up PR removes
   `wait_for_work.sh` and the subagent docs.
6. Rev 5: `infra/budget-guard/` (the budget enforcement function, §11.2)
   with TDD, plus its deploy commands. Independent of PRs 1–5, so it can go
   first.

PRs 1 and 4 change `.github/workflows/`. `GITHUB_TOKEN` can never push
workflow files (it has no `workflows` scope), so the current harness (or you)
delivers those two. After cutover, any workflow change needs you.

## 4. Credentials without exposing them in this public repo (your Q5)

| Credential | Lives in | Exposure |
|---|---|---|
| agy Google sign-in | Keyring of the `forecast-agent` Linux user on the VM | Never leaves the VM, never in GitHub |
| GitHub write access | `GITHUB_TOKEN`, minted automatically per job | Nothing stored. Scoped to this repo, expires at job end, masked in logs |
| Runner registration | `~forecast-agent/actions-runner/.credentials` (mode 600) | Only lets the VM *pull* jobs for this repo. Revoke by removing the runner in repo settings |
| VM's GCP identity | Dedicated service account `agents-vm` with **only** `logging.logWriter` + `monitoring.metricWriter` | A compromised agent can write logs, nothing else. It is **not** the default compute SA (that one has project Editor) |
| Your access to the VM | Your Google account via IAP + OS Login | No SSH keys stored anywhere, no open port |

Hardening for a self-hosted runner on a public repo:
- Repo setting **Actions → General → Fork pull request workflows → "Require
  approval for all external contributors"**.
- No `pull_request*` triggers (§3.1), plus the job-level `if:` on sender.
- A **branch ruleset on `main`**: PR required with 1 approval, no force-push
  or deletion, admin bypass for you. The bot can open PRs but can never land
  code on `main` without your approval (it can't approve its own PRs).
- Nothing secret is committed. `.env` is already gitignored, and the
  workflow reads no secrets except `GITHUB_TOKEN`.

## 5. GCE VM operations (your round-3 answers)

### 5.1 Layout: one VM, one Linux user per agent
```mermaid
flowchart LR
  subgraph GCP["Dedicated GCP project (agents-*)"]
    subgraph VPC["agents-vpc: no ingress except IAP SSH"]
      VM["agents-vm (e2-medium, Ubuntu 24.04, no public IP, Shielded VM)"]
    end
    NAT["Cloud NAT (outbound only)"]
    LOG[("Cloud Logging (private, 30-day retention)")]
  end
  VM --> NAT --> GH[("GitHub / Google APIs")]
  VM -->|Ops Agent, SA agents-vm| LOG
  YOU["You: gcloud compute ssh --tunnel-through-iap"] -->|IAP, your Google identity| VM
```
- Each agent (this one is `forecast-agent`; future ones get their own) is a
  separate Linux user with its own home (mode 700), keyring/agy sign-in,
  `actions-runner/` and a unique runner label. No agent user has `sudo`.
- A dedicated GCP project keeps the blast radius and the bill separate from
  anything else you run. Estimated cost: ~$25/mo VM + ~$3 disk + ~$1–2 NAT;
  logging stays inside the free 50 GiB/mo.
- Separate users share a kernel, so this isolates agents from *mistakes*, not
  from a determined attacker. Anything you don't trust goes on its own VM.

### 5.2 How code gets deployed
| Layer | How it gets to the VM | Who triggers it |
|---|---|---|
| Forecast agent code (`tools/issue_agent/`, worker prompt) | Each job runs `actions/checkout` of `main` into a fresh workspace. **Merging to `main` is the deploy**; nothing to copy | You, by merging a PR |
| Workflow definition | Always read from `main` for `issues`/`issue_comment`/`schedule`/`workflow_dispatch` events | You, by merging |
| VM config (packages, users, Ops Agent, log config) | `infra/agents-vm/*.sh`, committed and idempotent. Re-run over IAP SSH after changes (§7) | You, manually; the runner has no sudo so it can't change its own host |
| Runner binary | Self-updates (GitHub default) | Automatic |
| OS security patches | `unattended-upgrades` | Automatic |
| `agy` | Installed per agent user into `~/.local/bin` by `add-agent.sh` (the official installer is per-user); re-running it updates `agy`. Version is logged by every run | You, when re-running `add-agent.sh` |

The VM holds no state worth backing up. To rebuild: recreate it (§7), re-run
bootstrap, sign `agy` in again, re-register the runner.

### 5.3 Getting logs off the VM
Workflow logs on a **public repo are visible to anyone**, so they only get a
summary. Full detail stays private in Cloud Logging.

| What | Where | Who can read it |
|---|---|---|
| Per-thread summary: thread, ok/error, duration, token usage, agy version | Actions job log (`dispatch.py` prints it) | Public |
| Full agy JSON output + stderr, one file per run | `~forecast-agent/logs/agent-runs/<utc>-<kind>-<n>.json` on the VM (7-day local rotation) | Only via IAP SSH |
| Same files, runner `_diag/` logs, journald | Shipped by the Google **Ops Agent** to Cloud Logging, log names `agent-runs`, `runner-diag` | Only your GCP project (30-day retention) |
| VM health (CPU, memory, disk) | Cloud Monitoring via Ops Agent, plus an alert email when disk > 85% | Your GCP project |

Debugging, from your laptop:
```bash
gcloud logging read 'logName:"agent-runs"' --freshness=1d --limit=20 --format=json
gcloud compute ssh agents-vm --zone=$ZONE --tunnel-through-iap -- sudo -u forecast-agent ls -lt '~/logs/agent-runs' | head
```
If you want me to diagnose a failure, paste the relevant log lines into the
thread. The agent itself gets no GCP read access, by design.

### 5.4 Stopping others from talking to the VM or injecting requests
| Channel | Control |
|---|---|
| Network, inbound | No external IP. The VPC's only ingress rule is TCP 22 from Google's IAP range (35.235.240.0/20), and IAP only lets through your Google identity. The default VPC (with its allow-ssh/rdp/icmp rules) isn't used. The runner only makes **outbound** HTTPS long-polls to GitHub, so it needs no open port |
| Network, outbound | Cloud NAT. Optional later: restrict egress to GitHub/Google ranges (§8 Q3) |
| GCP | VM uses the logs-only SA; OS Login with project-wide SSH keys blocked; Shielded VM |
| GitHub jobs | Runner registered **only** to `wlindley/forecast` with label `forecast-agent`. The job's `if:` drops other people's events before the runner sees them. No `pull_request*` triggers, so fork code never runs. Fork-PR approval required |
| Content (prompt injection) | `dispatch.py` puts a **pre-filtered transcript of trusted entries only** (yours + marked bot entries) into the prompt, and the worker prompt says not to read other users' comments. Other people's comments never reach the model through the harness |
| Blast radius if all else fails | `GITHUB_TOKEN` is repo-scoped and expires with the job. It can't touch workflows, and the ruleset means it can't land code on `main`. The VM SA can only write logs |

Changes to §3.3 that follow from this: `prompt.worker_prompt(thread)` takes
the trusted entries and embeds them; `dispatch.py` writes the full agy
output to the log directory (path injected, so tests use a temp dir) and
prints only the summary.

## 6. Latency (your Q4)
Issues and issue comments, including comments in a PR's Conversation tab,
trigger a run **immediately** (typically under a minute to start). Only PR
reviews and inline review comments wait for the 30-minute schedule.

## 7. Commands you'll run. Do this after approval, before PR 1 merges.

On your laptop (needs `gcloud` signed in as you). Pick your own project ID.
```bash
# 1. Project, APIs and a logs-only service account
PROJECT=agents-wlindley; REGION=us-west1; ZONE=us-west1-c
gcloud projects create $PROJECT && gcloud config set project $PROJECT
gcloud billing projects link $PROJECT --billing-account=<BILLING_ACCOUNT_ID>   # gcloud billing accounts list
gcloud services enable compute.googleapis.com iap.googleapis.com logging.googleapis.com monitoring.googleapis.com
gcloud iam service-accounts create agents-vm --display-name="Agents VM (write logs only)"
SA=agents-vm@$PROJECT.iam.gserviceaccount.com
for ROLE in roles/logging.logWriter roles/monitoring.metricWriter; do
  gcloud projects add-iam-policy-binding $PROJECT --member=serviceAccount:$SA --role=$ROLE
done

# 2. Private network: IAP SSH in, NAT out, nothing else
gcloud compute networks create agents-vpc --subnet-mode=custom
gcloud compute networks subnets create agents-subnet --network=agents-vpc \
  --region=$REGION --range=10.10.0.0/24 --enable-private-ip-google-access
gcloud compute firewall-rules create agents-allow-iap-ssh --network=agents-vpc \
  --direction=INGRESS --allow=tcp:22 --source-ranges=35.235.240.0/20
gcloud compute routers create agents-router --network=agents-vpc --region=$REGION
gcloud compute routers nats create agents-nat --router=agents-router --region=$REGION \
  --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges

# 3. The VM
gcloud compute instances create agents-vm --zone=$ZONE --machine-type=e2-medium \
  --network-interface=subnet=agents-subnet,no-address \
  --service-account=$SA --scopes=cloud-platform \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=30GB --boot-disk-type=pd-balanced \
  --shielded-secure-boot --shielded-vtpm --shielded-integrity-monitoring \
  --metadata=enable-oslogin=TRUE,block-project-ssh-keys=TRUE

# 4. Repo hardening: read-only default token, Actions may open PRs
gh api -X PUT repos/wlindley/forecast/actions/permissions/workflow \
  -f default_workflow_permissions=read -F can_approve_pull_request_reviews=true
# 5. Ruleset on main: PR + 1 approval, no force-push/deletion, admin (you) can bypass
gh api -X POST repos/wlindley/forecast/rulesets --input - <<'EOF'
{"name": "protect-main", "target": "branch", "enforcement": "active",
 "conditions": {"ref_name": {"include": ["~DEFAULT_BRANCH"], "exclude": []}},
 "rules": [{"type": "deletion"}, {"type": "non_fast_forward"},
   {"type": "pull_request", "parameters": {"required_approving_review_count": 1,
     "dismiss_stale_reviews_on_push": true, "require_code_owner_review": false,
     "require_last_push_approval": false, "required_review_thread_resolution": false}}],
 "bypass_actors": [{"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}]}
EOF
# 6. Web UI: Settings → Actions → General → "Require approval for all external contributors"
```
On the VM, after PR 0 merges:
```bash
# 7. Bootstrap the host and create the agent user
gcloud compute ssh agents-vm --zone=$ZONE --tunnel-through-iap
git clone https://github.com/wlindley/forecast.git /tmp/forecast
sudo bash /tmp/forecast/infra/agents-vm/bootstrap.sh          # packages, unattended-upgrades, Ops Agent + log config
sudo bash /tmp/forecast/infra/agents-vm/add-agent.sh forecast-agent

# 8. As the agent user: sign agy in once, then register the runner
sudo -iu forecast-agent
agy            # prints a URL: open it on your laptop, paste the code back, then /quit
agy -p "Reply with exactly: ok" --output-format json   # expect "status":"SUCCESS"
# Runner token: repo Settings → Actions → Runners → New self-hosted runner → Linux.
# Run its download/extract lines inside ~/actions-runner, then:
cd ~/actions-runner && ./config.sh --url https://github.com/wlindley/forecast \
  --token <TOKEN> --labels forecast-agent --unattended
exit
cd ~forecast-agent/actions-runner && sudo ./svc.sh install forecast-agent && sudo ./svc.sh start
```
9. After the smoke PR merges: `gh workflow run agy-smoke.yml && gh run watch`.
   If it fails with "authentication required", the service can't reach the
   keyring. The fallback is to run the runner as a `systemd --user` service
   of `forecast-agent` instead of `svc.sh`. `add-agent.sh` will ship that unit
   file, ready to enable.

## 8. Open questions (my recommended answer in **bold**)
1. Dedicated GCP project for agents, or reuse an existing project?
   **Dedicated.**
2. Machine size: e2-small (2 GB, ~$12/mo) or e2-medium (4 GB, ~$25/mo)?
   **e2-medium.** `agy` plus test runs is tight in 2 GB.
3. Lock outbound traffic to GitHub/Google ranges only? **Not now.** The agent
   may need package registries and docs, and inbound is already closed.
   Revisit once the set of agents is known.
4. Add the `main` branch ruleset (PR + your approval)? **Yes.**

## 9. Path to full autonomy (later, not in this delivery)
Goal: agents generate, review, and merge code without you in the loop.
**Nothing in this design blocks that.** The one thing gating autonomy today
is the `main` ruleset's "PR + your approval" rule. That's a repo setting, not
part of the architecture. What's built now carries over unchanged: the VM,
one Linux user and runner per agent, `dispatch.py`, the trusted-entry
filtering, and the logs.

What changes when you want it:

| Need | Why today's setup isn't enough | Change |
|---|---|---|
| Separate author and reviewer identities | Everything posts as `github-actions[bot]`, and GitHub won't count a review from a PR's own author | One **GitHub App per role** (e.g. `forecast-author`, `forecast-reviewer`). Each App's private key lives only in that role's Linux user on the VM. Each job mints a 1-hour installation token (`actions/create-github-app-token`) |
| Agents reacting to each other | Events created with `GITHUB_TOKEN` never trigger workflows | App tokens *do* trigger workflows. Loop safety then comes from the pending rule (marker + last-trusted-entry), a cap on agent turns per thread, and the `concurrency` group |
| Objective merge gate | There's no CI yet | A `ci.yml` on **GitHub-hosted** runners (runs tests, keeps fork code off the VM), made a required status check |
| Merging without you | The ruleset requires your approval | Ruleset: required CI check + 1 approval, with the reviewer App as approver. Enable auto-merge. The author App can never approve its own PR |
| Keeping control of the guard rails | Agents could weaken their own checks | `CODEOWNERS` assigns `.github/`, `infra/`, `tools/issue_agent/`, and the ruleset-related docs to you, with "require code owner review". Agents merge product code alone, but changes to the harness, CI, or VM still need you |
| Agents starting work on their own | Only issues *you* author are pending | Add the author App to the trusted-author set, so a planner agent can open issues. `agent_logins` is already a set, so this is a config change |
| Kill switch | n/a | Repo variable `AGENT_AUTONOMY` (`off` / `review-only` / `auto-merge`), read by the workflow. Disabling the workflow stops everything |

Credentials stay off GitHub: App private keys sit on the VM next to the
`agy` sign-in, per agent user (or in GCP Secret Manager, readable only by
that VM's service account, if we want key rotation). Prompt-injection
exposure stays the same as long as the trusted set only includes you and
your Apps.

Choices made now that keep this cheap later: `agent_logins` is a set and not
a single login, each agent gets its own runner label, the workflow reads
nothing but its own token, and the harness/infra paths are already separate
from product code.

## 10. Model fallback when the default model is out of quota (rev 5)

### 10.1 Findings (https://antigravity.google/docs/models/, /docs/plans/, /docs/cli/headless/)
- On **Free and Google AI Plus**, the default model is **Gemini 4 Hydrogen**.
  Quota is tracked in **two separate buckets**: "Gemini models" and "Claude
  and GPT models" (each with weekly and 5-hour limits). Running out of the
  Gemini bucket leaves the Claude bucket untouched, so falling back works.
- **Important:** the only Claude models on Plus are **Claude Opus 4.6
  (Thinking)** and **Claude Sonnet 4.6 (Thinking)**, and both are **removed
  on November 30, 2026**. Their replacements (Opus 5.5 / Sonnet 5.5) need a
  **paid Google AI Pro** plan (not a trial). On Plus after Nov 30, the only
  option left is to wait for the Gemini quota to refresh. See Q1 in §10.5.
- Headless `agy` picks a model with `--model <slug>`. `agy models` lists the
  slugs available to the signed-in account. An unknown slug fails loudly
  (`status: ERROR`, exit 1) instead of silently using another model.
- A failed run returns `status != SUCCESS` with an `error` string. The docs
  don't give the exact quota-exhaustion message, so the classifier is built
  from the real message captured on the VM (see §10.4).

### 10.2 Design
Two tiers, each an ordered chain in a committed `tools/issue_agent/models.json`
(merging is deploying, §5.2). `null` means "the account's default model, no
`--model` flag", so the chain keeps working when Google changes the default.
```json
{"heavy": [null, "claude-opus-5-5-medium"],
 "light": [null, "claude-sonnet-5-5-medium"]}
```
Slugs come from `agy models` on the VM (rev 5 approval). `-medium` is the
Opus variant verified headless there; switching effort level is a one-line
`models.json` change.

Captured quota error (default model): `status: "ERROR"`, `error: "Individual
quota reached. Please upgrade your subscription to increase your limits.
Resets in …"`, and stderr `AGY_ERROR: {"status":"RESOURCE_EXHAUSTED",
"error_code":429,…}`. The classifier treats an error as quota when the
envelope's `error` mentions "quota" or stderr says `RESOURCE_EXHAUSTED`.

- **heavy** (Opus): every worker run. Clarifying questions, plans, code and
  PR replies all run in one `agy` session, so they share a tier.
- **light** (Sonnet): the smoke/health check and any later lightweight
  calls (e.g. summarising logs). No separate triage step is added now.
- Sonnet isn't a last resort for heavy: it draws on the same Claude bucket
  as Opus, so it would run out at the same time.

`FallbackRunner` wraps the real `AgyRunner` and implements the same
`AgentRunner` protocol, so `dispatch.py` doesn't change (decorator,
open/closed). For each run it tries the chain in order:
- `SUCCESS` → return it.
- **Quota error** → mark that model exhausted **for the rest of this
  dispatch run** (so later threads skip it without spending a call), then
  try the next model.
- **Any other error** (timeout, auth failure, unknown slug, crash) → return
  it with no fallback. A different model wouldn't fix it, and a run that
  failed partway may already have side effects.
- Chain exhausted → fail with `all models out of quota`. The thread stays
  pending and the next scheduled run retries it, as in §3.3.

If quota runs out mid-run, the next model starts the thread from scratch.
`worker_prompt.md` will tell it to fetch and reuse an existing
`issue-<n>-*` branch, so commits that were already pushed aren't lost.
The public job log prints which model handled each thread.

### 10.3 Boundary test cases (`model_policy`, fake `AgentRunner` only)
- First model succeeds → one call, no `--model` flag for `null`.
- First model out of quota → second model called, its result returned.
- Non-quota error on the first model → no second call, error returned.
- Every model out of quota → `all models out of quota`.
- A model that ran out on thread 1 is skipped for thread 2 in the same run.
- Quota classifier: the captured real messages → quota. Unknown-model,
  auth, and timeout errors → not quota.
- `models.json` loader: missing tier, empty chain, or non-string slug →
  rejected with a clear error.

### 10.4 What you need to do
**No re-run of `bootstrap.sh` or `add-agent.sh`.** The fallback lives in the
repo code that each job checks out. I need two things from the VM so the
slugs and the classifier are real, not guessed:
```bash
gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap
sudo -iu forecast-agent
agy models                                                 # paste the output
agy -p "Reply with exactly: ok" --output-format json       # paste the quota error JSON
agy -p "Reply with exactly: ok" --output-format json --model <opus slug from agy models>
```
The last command should return `"status":"SUCCESS"`, which confirms the
Claude bucket works headless. Paste the outputs here (they hold no secrets).
The runner registration from step 8 stays as it is.

### 10.5 Questions (my recommended answer in **bold**)
1. Plus loses Claude on Nov 30. Which plan? (a) **Upgrade to paid Google AI
   Pro, then Opus 5.5 / Sonnet 5.5 become the fallback**. (b) Stay on Plus:
   the 4.6 models cover the next 2 days, then the chain is just the default
   model and the agent waits for the weekly refresh. (c) A Gemini API key as
   the last fallback: billed separately with no automatic cap, so not
   recommended. The code is the same for (a) and (b); only `models.json`
   changes.
2. Opus for all worker runs, Sonnet for the smoke check only, with no
   separate triage step for now? **Yes.**

## 11. GCP budget caps (rev 5)

### 11.1 What a budget can and can't do
- A Cloud Billing **budget only sends alerts. It doesn't stop spending.**
  Enforcing a cap needs a budget → Pub/Sub → function that acts on the
  alert. Billing data arrives several hours late, so the cap is approximate:
  plan for some overshoot.
- **Model usage is not on the GCP bill.** `agy` runs on your Google AI
  subscription and its quota (with `useG1Credits: false`). The GCP project
  only pays for the VM (~\$25), disk (~\$3), NAT (~\$1–2) and logging (free
  tier). The budget guards against runaway costs (a log flood, a compromised
  VM, a mistake), not against model spend.

### 11.2 Design
```mermaid
flowchart LR
  B["Budget agents-monthly (project-scoped)"] -->|email at 50/90/100% actual, 100% forecast| YOU["You"]
  B -->|every ~30 min| T["Pub/Sub topic budget-alerts"]
  T --> F["Cloud Run function budget-guard (SA budget-guard)"]
  F -->|cost >= 100% budget| S["Stop agents-vm"]
  F -->|cost >= 150% budget| U["Unlink billing from the project (hard cap)"]
```
- **Budget** `agents-monthly`: **\$40/month**, scoped to this project only.
  Emails go to billing admins at 50%, 90%, 100% actual and 100% forecast.
- **Soft cap, 100%:** `budget-guard` stops `agents-vm`. That's reversible
  (`gcloud compute instances start`) and removes almost all spend. The disk
  and NAT gateway keep costing ~\$4/month.
- **Hard cap, 150%:** `budget-guard` unlinks billing from the project. That
  stops every paid service. It's safe here because the VM holds no state
  (§5.2), but resources may be deleted if billing stays off, so rebuild with
  §7. The 150% margin allows for billing-data delay before the hard cap.
- `budget-guard` runs as its own service account with only **Compute
  Instance Admin** on the project and **Project Billing Manager** (needed to
  unlink billing). The VM's `agents-vm` SA still can't touch either.
- Code: `infra/budget-guard/main.py` (stdlib +
  `google-cloud-compute`/`google-cloud-billing`). A pure `decide(alert,
  budget) -> Action` (`NONE` / `STOP_VM` / `UNLINK_BILLING`) is tested at
  its boundary; the GCP calls sit behind a small `CloudActions` boundary with
  a hand-written fake.
- Tests: below 100% → `NONE`. Exactly 100% → `STOP_VM`. 150% and above →
  `UNLINK_BILLING`. Forecast-only alerts → `NONE` (forecasts only email).
  Alert for another budget or project → `NONE`. Malformed message → `NONE`
  and logged, never raises (so Pub/Sub doesn't redeliver forever).

### 11.3 Commands you'll run
**Now, on your laptop (safe, no code needed):** create the budget with
email alerts. The Pub/Sub topic is created now too, so enforcement can be
attached later without editing the budget.
```bash
PROJECT=agents-wlindley; BILLING=<BILLING_ACCOUNT_ID>    # gcloud billing accounts list
gcloud services enable billingbudgets.googleapis.com pubsub.googleapis.com --project=$PROJECT
gcloud pubsub topics create budget-alerts --project=$PROJECT
gcloud billing budgets create --billing-account=$BILLING \
  --display-name=agents-monthly --budget-amount=40USD \
  --filter-projects=projects/$PROJECT \
  --threshold-rule=percent=0.5 --threshold-rule=percent=0.9 \
  --threshold-rule=percent=1.0 --threshold-rule=percent=1.0,basis=forecasted-spend \
  --notifications-rule-pubsub-topic=projects/$PROJECT/topics/budget-alerts
```
**After the budget-guard PR merges:** enable `run`, `cloudfunctions`,
`cloudbuild`, `eventarc` and `artifactregistry`, create the `budget-guard`
SA with the two roles above, and deploy with `gcloud functions deploy
budget-guard --gen2 --region=us-west1 --trigger-topic=budget-alerts ...`.
The exact commands ship in `infra/budget-guard/README.md`, with a
self-test that publishes a fake 100% alert for a *test* budget name, so
the VM is never stopped by accident.

### 11.4 Questions (my recommended answer in **bold**)
1. Budget amount? **\$40/month** (expected ~\$30, plus headroom).
2. Enforcement? (a) **Stop the VM at 100% and unlink billing at 150%.**
   (b) Stop the VM only (no true hard cap). (c) Email alerts only.

## 12. Merge gate: required CI instead of your approval (rev 6)
Your feedback on #1: the ruleset asks for an approval you can't give (the
agent posts as you, and authors can't approve their own PRs), and test
results belong in a merge gate, not in PR descriptions.
- `.github/workflows/tests.yml`: one job, **`unit-tests`**, on GitHub-hosted
  `ubuntu-latest` for every PR into `main` and every push to `main`. It runs
  all three suites (`tools/issue_agent`, `infra/agents-vm`, `infra/github`).
  PR code never runs on the self-hosted agent runner.
- `infra/github/ruleset-main.json` replaces the §7 step 5 ruleset: PR still
  required, `unit-tests` (from GitHub Actions) required, no force-push or
  deletion, admin bypass kept. You apply it with the commands in
  `infra/github/README.md`.
  Rev 7: approvals stay at **1** (your choice); you bypass until cutover.
- PR bodies no longer list test results. The check on the PR is the record.
- §9 (autonomy) still holds: when reviewer Apps exist, add CODEOWNERS for
  the harness paths.

## 13. Agent identity: a GitHub App (rev 7, replaces §3.2's `GITHUB_TOKEN`)
Why: GitHub doesn't start `pull_request` workflows for events made with
`GITHUB_TOKEN`, so the required `unit-tests` check would never run on bot
PRs. Events made with an App installation token do start workflows.

- **App `forecast-agent`** (you create it once): owned by you, private, no
  webhook, installed **only on `wlindley/forecast`**. Permissions:
  Contents, Issues, Pull requests = read/write; Metadata = read. No
  Workflows, Administration, or Secrets permission.
- **Private key** lives on the VM only, `~forecast-agent/.config/forecast-agent/app.pem`
  (mode 600). Not an Actions secret. App ID and installation ID aren't secret
  and go in a committed config.
- **New module `app_token.py`** (PR 3): builds the App JWT (signed with
  `openssl dgst -sha256 -sign`, since the stdlib has no RSA) and exchanges it
  for a 1-hour installation token. `dispatch.py` sets `GH_TOKEN` from it.
  Tests: JWT claims (iat backdated 60 s, exp ≤ 10 min, iss = App ID) with a
  fake signer; token exchange with a fake HTTP boundary; a missing key file
  is a clear error.
- **Pending rule:** `agent_logins = {"forecast-agent[bot]"}` (was
  `github-actions[bot]`).
- **No loops:** the App's events have sender `forecast-agent[bot]`, so
  `issue-agent.yml`'s `if:` (§3.1) drops them. They only start `tests.yml`,
  which runs on GitHub-hosted runners.
- **Cost:** none. GitHub Apps are free, and Actions minutes are free on a
  public repo (and on self-hosted runners).
- **Security vs `GITHUB_TOKEN`:** one new long-lived secret (the key). If the
  VM were compromised, an attacker could mint tokens with the permissions
  above on this one repo until you revoke the key (App settings, takes
  effect at once). They still can't change workflows, and they can't land
  code on `main` without your approval. That matches today's exposure: the
  VM already holds the agy sign-in.
- After cutover the PRs are authored by `forecast-agent[bot]`, so you can
  approve them and the 1-approval rule applies without bypassing.

## 14. Instant PR review pickup via GitHub App webhook → Cloud Run (rev 8, pending approval)

### 14.1 Why
- `.github/workflows/issue-agent.yml` omits `pull_request_review*` triggers so
  fork PRs can never run untrusted workflow files on `agents-vm` (§3.1).
- Actions `schedule: '*/30 * * * *'` dropped most ticks in practice (~1 run in
  10.5 h).
- A small Cloud Run function (`infra/webhook-dispatch/`) receives GitHub App
  PR-review webhooks, verifies the HMAC-SHA256 signature and
  `sender == wlindley`, and triggers `workflow_dispatch` on `issue-agent.yml`
  at `ref: main` (~seconds latency, fork-safe).
- **No change to `issue-agent.yml`:** it already has `workflow_dispatch`,
  allows it in `if:`, and serializes runs via `concurrency: issue-agent`.

### 14.2 Request flow and filtering rules
```
GitHub PR review / inline comment
  └─ HTTPS POST (X-Hub-Signature-256) ─► Cloud Run: webhook-dispatch
       1. POST only (405); body <= 1 MiB (413)
       2. Constant-time HMAC-SHA256 vs WEBHOOK_SECRET (401)
       3. Parse JSON object (400); event == "ping" ─► 200 "pong"
       4. repository.full_name == "wlindley/forecast" & sender.login == "wlindley"
          (else 200 ignored — drops bots & third parties)
       5. Actionable review event with non-blank body:
          - pull_request_review (submitted|edited) & review.body.strip()
          - pull_request_review_comment (created|edited) & comment.body.strip()
          (else 200 ignored, e.g. bare approvals)
       6. Mint forecast-agent App token ─►
          POST /repos/wlindley/forecast/actions/workflows/issue-agent.yml/dispatches
          {"ref": "main"} ─► 202 "dispatched" (502 on GitHub API error)
```
- **Why `200` on ignored valid events:** GitHub flags non-2xx responses as
  failed deliveries. `401` is reserved for bad signatures; `502` for real
  dispatch errors.
- **Multi-comment reviews:** Stateless by design; `concurrency: issue-agent`
  (`cancel-in-progress: false`) safely collapses bursts to at most 1 running +
  1 queued run (any extra run exits in ~9 s with `0 pending threads`).
- **Single source of truth:** The webhook is only an authenticated wakeup for
  `wlindley` review activity; `dispatch.py` / `github_source.py` still decide
  which threads are agent-authored and pending.

### 14.3 Security, secrets, and cost caps
- **Public endpoint, HMAC-gated:** `--allow-unauthenticated` lets GitHub POST;
  every request must pass constant-time `X-Hub-Signature-256` before JSON
  parsing or GitHub API calls.
- **GCP Secret Manager (`agents-wlindley`, 2 versions within the 6-version
  Always Free tier):**
  - `github-webhook-secret`: 32-byte random hex (`openssl rand -hex 32`).
  - `github-app-private-key`: a **second private key** generated on
    `forecast-agent` for Cloud Run (leaves `agents-vm`'s key untouched, avoids
    copying `app.pem` off the VM, allows independent revocation).
- **Least-privilege SA:** `webhook-dispatch@agents-wlindley.iam.gserviceaccount.com`
  gets **no project-level roles** — only `roles/secretmanager.secretAccessor`
  on those two secrets.
- **GitHub App permission:** Add **Actions: Read and write** (for
  `workflow_dispatch`; **Workflows**, **Administration**, and **Secrets** stay
  at **No access**). Accept the permission update on the installation.
- **Caps & logs:** `--max-instances=1`, `--memory=256Mi`, `--timeout=30s`.
  Existing $40/mo `budget-guard` (150% billing unlink) caps Cloud Run too.
  `webhook_dispatch` logger sets `INFO` explicitly and never logs secrets,
  tokens, or comment bodies.

### 14.4 Module layout, DAG, and interfaces (`infra/webhook-dispatch/`)
One-way DAG mirroring `infra/budget-guard/`:
`main.py → {handler.py → webhook.py, github_dispatch.py}`

- `webhook.py` (pure, stdlib): `Action(IGNORE, PING, DISPATCH)`,
  `WebhookConfig(repo, owner, webhook_secret)`, `Decision(action, http_status, reason)`,
  `verify_signature(body, sig_header, secret) -> bool`,
  `decide(event, sig_header, body, config) -> Decision`.
- `github_dispatch.py` (GitHub boundary): `DispatchConfig(app_id, installation_id, repo, workflow, ref, private_key_pem)`,
  `rs256_sign(data, pem) -> bytes` (lazy-imports `cryptography`),
  `build_jwt(...)`, `GitHubDispatcher(config, *, sign, post, now).dispatch()`.
- `handler.py`: `Dispatcher` Protocol, `Settings.from_env(env)`,
  `handle(method, event, sig, body, config, dispatcher) -> tuple[int, str]`.
- `main.py` (~20 LoC): `@functions_framework.http def webhook_dispatch(request)`.
- `requirements.txt`: `functions-framework>=3.5,<4`, `cryptography>=42,<47`.
- `.gcloudignore`, `README.md`: same layout as `infra/budget-guard/`.

### 14.5 Boundary test cases (`infra/webhook-dispatch/tests/`)
Stdlib-only unit tests with hand-written fakes (no mocking frameworks):
- `test_webhook.py`: valid/bad/missing/wrong-prefix HMAC; `ping` (valid vs bad
  sig); malformed/non-dict JSON; repo mismatch; non-owner sender (including
  `forecast-agent[bot]`); `pull_request_review` (`submitted`/`edited` with body
  vs bare/whitespace/`dismissed`); `pull_request_review_comment`
  (`created`/`edited` with body vs empty/`deleted`); unrelated events; config
  validation.
- `test_github_dispatch.py`: RS256 JWT claims (`iss`, `iat` -60 s, `exp` +540 s)
  with fake signer; token exchange + `workflow_dispatch` request URL/headers/body
  with fake HTTP; error handling; config validation.
- `test_handler.py`: `405` non-POST, `413` > 1 MiB, dispatcher called only on
  `DISPATCH`, `502` on dispatcher error, `Settings.from_env` validation.
- `test_entrypoints.py`: `main.py` `py_compile`, README entry point & flags
  (`--max-instances=1`, `--memory=256Mi`, `--set-secrets`), `requirements.txt`
  coverage, `github_dispatch` imports without `cryptography` installed.

### 14.6 One-time setup & deploy commands (you, after the implementation PR merges)
1. **GitHub App (`forecast-agent`):** add **Actions: Read and write** (accept
   the updated permissions on the installation), and under **Private keys**
   generate a second `.pem` key for Cloud Run.
2. **GCP secrets & SA** (laptop):
   ```bash
   PROJECT=agents-wlindley; REGION=us-west1
   gcloud services enable secretmanager.googleapis.com --project=$PROJECT
   gcloud iam service-accounts create webhook-dispatch --project=$PROJECT \
     --display-name="GitHub App webhook -> Actions workflow_dispatch"
   SA=webhook-dispatch@$PROJECT.iam.gserviceaccount.com

   WEBHOOK_SECRET=$(openssl rand -hex 32)
   printf '%s' "$WEBHOOK_SECRET" | gcloud secrets create github-webhook-secret \
     --project=$PROJECT --replication-policy=automatic --data-file=-
   gcloud secrets create github-app-private-key \
     --project=$PROJECT --replication-policy=automatic --data-file=<PATH_TO_SECOND_PEM>
   rm -f <PATH_TO_SECOND_PEM>

   for SECRET in github-webhook-secret github-app-private-key; do
     gcloud secrets add-iam-policy-binding $SECRET --project=$PROJECT \
       --member=serviceAccount:$SA --role=roles/secretmanager.secretAccessor
   done
   ```
3. **Deploy Cloud Run function** (repo root):
   ```bash
   gcloud functions deploy webhook-dispatch --gen2 --project=$PROJECT --region=$REGION \
     --runtime=python312 --source=infra/webhook-dispatch --entry-point=webhook_dispatch \
     --trigger-http --allow-unauthenticated --service-account=$SA \
     --max-instances=1 --memory=256Mi --timeout=30s \
     --set-env-vars=REPO=wlindley/forecast,OWNER=wlindley,WORKFLOW=issue-agent.yml,REF=main,APP_ID=6053044,INSTALLATION_ID=188885366 \
     --set-secrets=WEBHOOK_SECRET=github-webhook-secret:latest,APP_PRIVATE_KEY=github-app-private-key:latest
   gcloud functions describe webhook-dispatch --gen2 --project=$PROJECT --region=$REGION \
     --format='value(serviceConfig.uri)'
   ```
4. **Enable Webhook on `forecast-agent`:** check **Active**, set URL to the URI
   printed above, secret to `echo "$WEBHOOK_SECRET"`, subscribe only to
   **Pull request review** and **Pull request review comment**, save, and check
   that the `ping` delivery is `200 pong`.
5. **CI tests note:** Adding `infra/webhook-dispatch/tests` to
   `.github/workflows/tests.yml` needs a 2-line edit from you (the App has no
   `Workflows` permission).

### 14.7 Questions for approval (recommended answer in **bold**)
1. Generate a **second private key** on `forecast-agent` for Cloud Run (leaves
   `agents-vm`'s key untouched, independent revocation), or copy the VM's key?
   **Second private key.**
2. Keep `schedule: '*/30 * * * *'` in `issue-agent.yml` as a $0 fallback until
   the webhook is verified on real PR reviews? **Yes.**
