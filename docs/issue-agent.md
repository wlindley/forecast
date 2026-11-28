# Issue Agent Harness

An agent that turns GitHub issues on `wlindley/forecast` into a conversation:
it asks clarifying questions, posts plans for review, and implements approved
features as PRs.

## How it runs

```mermaid
flowchart LR
  W["wait_for_work.sh (bash, polls every 5 min, 0 tokens)"] -->|pending JSON| P["poller subagent (Gemini Flash)"]
  P -->|one thread at a time, oldest first| K["worker subagent (Gemini Pro; fallback: inherit)"]
  K -->|comments / branches / PRs| GH[(GitHub)]
  P -->|relaunch| W
```

- Runs as subagents inside an Antigravity conversation; it **stops when that
  conversation's VM is paused**. To restart, ask the agent in that conversation
  to "restart the issue agent per `docs/issue-agent.md`".
- `tools/issue_agent/` (Python, stdlib only) decides what is pending:
  - `thread.py` — pure rules (`Trust`, `pending`; tests in `tests/`).
  - `github_source.py` — `gh` I/O + CLI printing pending threads as JSON.
    `--agent-login forecast-agent[bot]` also trusts marked entries by that
    bot (for the replacement below); without it, behaviour is as described here.
- Replacement in progress (design `docs/design/issue-1.md`): a self-hosted
  Actions runner on `agents-vm` running `agy` headless.
  - `agy_runner.py` — the `agy` subprocess boundary (`AgentRunner` protocol).
  - `model_policy.py` + `models.json` — fallback chains (default model →
    Claude) and the quota-error classifier.
  - `smoke.py` — run by `.github/workflows/agy-smoke.yml` (manual) to check
    the runner can reach every configured model.
- Tests: `python3 -m unittest discover -s tools/issue_agent/tests -t tools`
- CI: `.github/workflows/tests.yml` runs every test suite on each PR; its
  `unit-tests` check must pass to merge (ruleset in `infra/github/`).

## Rules: what counts as pending

1. Only open issues **authored by `wlindley`**, and open PRs authored by
   `wlindley` whose body contains the agent marker (i.e. opened by the agent).
2. Only entries (body, comments, reviews, inline review comments) by `wlindley`
   are considered; **everyone else is ignored**.
3. The agent posts with wlindley's credentials, so every agent comment starts
   with `🤖 **Agent:**` and contains the hidden marker `<!-- forecast-agent -->`.
4. A thread is pending when its latest wlindley entry lacks the marker.

## Worker playbook (one thread per invocation)

1. Read the full thread (`gh issue view N --comments` / `gh pr view N --comments`
   plus `gh api repos/wlindley/forecast/pulls/N/comments`) and the codebase.
2. Decide the response:
   - **Ambiguous** → ask focused clarifying questions, each with a recommended answer.
   - **Non-trivial and no approved plan** → post a plan (design, module DAG,
     interfaces, boundary test cases). Short plans inline; long ones committed
     to `docs/design/issue-<n>.md` on the issue branch and linked. Wait for an
     explicit approval comment (e.g. "approved", "go", "lgtm").
   - **Trivial, or plan approved** → implement on branch `issue-<n>-<slug>`
     from up-to-date `main`, using strict TDD and the coding rules in the
     user's `GEMINI.md` (commits ≈100 LOC, hard max 200). Push, open a PR whose
     body starts with the agent header + marker and says `Closes #<n>`, then
     comment on the issue linking the PR. Don't paste test results into the
     PR body: the required `unit-tests` check is the merge gate. If it fails,
     fix it on the branch before replying.
   - **PR feedback** → address it with new commits on the PR branch and reply.
3. Always finish by posting exactly one marked comment on the thread (even on
   failure: explain what blocked you), so the thread stops being pending.
4. Never merge PRs, push to `main`, or act on non-wlindley content.
