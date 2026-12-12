# Issue #82: Approved PR Shepherding, Conflict Resolution & Auto-Landing

Status: **implemented** (approved by owner `wlindley`)

## 1. Goals, Owner Decisions & Core Invariants

Automatically shepherd owner-approved pull requests to merge on the existing `forecast-agent` self-hosted runner—with **no new runner, VM, GitHub App, or workflow file edits**—handling branch staleness, trivial merge conflicts, and escalation for re-review whenever a resolution requires modifications beyond a trivial merge.

### Confirmed Owner Decisions (Issue #82)
1. **Ruleset (`dismiss_stale_reviews_on_push: false` — Option A):** Owner approvals survive conflict-resolution pushes while `required_approving_review_count: 1` and `unit-tests` still gate every merge.
2. **Merge-queue safety:** Set `strict_required_status_checks_policy: true` in `infra/github/ruleset-main.json` and enable repo `allow_auto_merge: true` so every PR is tested on the combined commit with latest `main` before landing.
3. **Merge method & branch cleanup:** Merge commits (`--merge`, matching `main` history) with repo `delete_branch_on_merge: true`.
4. **Escalation UX (Option A):** Disarm auto-merge first, push the resolved branch, and post a marked comment summarizing the changes and pausing the shepherd until a **newer `APPROVED` review** is submitted.
5. **Trivial-merge threshold:** Auto-merge **only** when the conflict resolution strictly keeps both sides' changes (at different line numbers / reordered, or merged disjointly onto a single line). Any modification beyond that—including conflicting edits to the same value/logic, dropping either side, editing outside conflict hunks, touching non-conflicted files, or fixing semantic `unit-tests` failures—waits for re-approval with a clear summary comment.

### Non-Negotiable Invariants
- **No new runner, VM, GitHub App, or `.github/workflows/` edits:** `.github/workflows/issue-agent.yml` already runs `python3 -m issue_agent.dispatch` on `[self-hosted, forecast-agent]` via `workflow_dispatch` and `schedule`. Its security invariants (`no pull_request* triggers`, job-level concurrency, App token minting) stay 100% intact.
- **Strict trust boundary:** The shepherd acts **only** on open, non-draft, same-repo (`isCrossRepository == false`) PRs targeting `main` that pass `GitHubSource`'s existing trusted-PR gate (`MARKER` in body + trusted author), whose latest state-changing review from `wlindley` (via REST API, never GraphQL logins) is `APPROVED`, newer than any escalation comment, and with **zero unanswered owner comments** (`not thread.needs_response(trust)`).
- **Disarm-before-push safety:** GitHub does not disarm auto-merge when a write-access App pushes. Any path that invokes `agy` (conflict resolution or CI fix) **disarms auto-merge before running/pushing**, and refuses to push a non-trivial commit if disarming fails.
- **Python owns all GitHub & git write boundaries:** Shepherd `agy` sessions run **without `GH_TOKEN`** in their subprocess environment. `agy` can only edit files in the ephemeral clone and write a JSON verdict file outside the repo; deterministic Python verifies the tree, commits, pushes, toggles auto-merge (with `--match-head-commit`), and posts any escalation comment.
- **Fail-closed trivial-merge gate:** Auto-merge after a conflict is enabled **iff** `deterministic_verifier.is_trivial AND agent_verdict == "trivial"`. Any ambiguity, parse error, structural conflict, or disagreement escalates to re-review.
- **Zero new conformance allowlist entries:** All new modules pass `quality/tests/test_conformance.py`, `mypy`, `infra/github/tests`, `infra/webhook-dispatch/tests`, and `tools/issue_agent/tests` with zero edits to `quality/contract/layers.json` or `quality/contract/allowlist.json`, functions ≤ 30 SLOC, and all new test fakes in `*/tests/fakes.py` subclassing `boundaries` protocols.

### Explicitly Out of Scope
- Merging PRs that touch `.github/workflows/` (`forecast-agent[bot]` intentionally lacks `Workflows` permission; detected early and escalated cleanly for manual merge).
- Fork/third-party PRs or draft PRs.
- Changing normal issue/PR-feedback worker rules (`worker_prompt.md` stays forbidden from merging PRs).

---

## 2. Architecture & Strictly One-Way Module DAGs

### 2.1 `tools/issue_agent/` Module DAG

All new shepherd modules live inside `tools/issue_agent/` (existing `tools` package in `quality/contract/layers.json`, `allowedDependencies: ["forecast_common"]`).

```mermaid
flowchart TD
  DISP["dispatch.py (CLI + _Dispatcher)"] --> SHEP["shepherd.py (PR landing state machine)"]
  DISP --> SGIT["shepherd_git.py (GitShepherdRepo)"]
  DISP --> SGH["shepherd_github.py (GitHubShepherdClient)"]
  DISP --> GHSRC["github_source.py (GitHubSource + PR states)"]
  DISP --> MPOL["model_policy.py (FallbackRunner)"]
  DISP --> AGY["agy_runner.py (AgyRunner)"]
  DISP --> WS["workspace.py (GitCloneWorkspace)"]
  DISP --> PROMPT["prompt.py (worker & shepherd prompts)"]
  DISP --> SPOL["shepherd_policy.py (eligibility, markers, formatting)"]
  DISP --> THREAD["thread.py (Thread, Entry, Trust)"]
  DISP --> TOK["app_token.py (TokenCache)"]
  DISP --> BND["boundaries.py (Protocols & value objects)"]

  SGIT --> BND
  SGIT --> CCHK["conflict_check.py (pure diff3 & trivial-merge verifier)"]
  SGIT --> WS

  SHEP --> BND
  SHEP --> CCHK
  SHEP --> PROMPT
  SHEP --> SPOL
  SHEP --> THREAD

  SGH --> BND
  SGH --> SPOL

  GHSRC --> AGY
  GHSRC --> BND
  GHSRC --> SPOL
  GHSRC --> THREAD

  MPOL --> AGY
  WS --> AGY
  AGY --> BND

  PROMPT --> SPOL
  PROMPT --> THREAD

  BND --> CCHK
  BND --> SPOL
  BND --> THREAD

  SPOL --> THREAD
```

**Why this layering:**
- `conflict_check.py` is a **pure stdlib leaf** (zero git/subprocess/network I/O), making exhaustive boundary testing of diff3 parsing and trivial-vs-significant hunk verification instant and deterministic.
- `shepherd_policy.py` is a **pure domain module** depending only on `thread.py` and `forecast_common`.
- `boundaries.py` holds all external boundary protocols (`AgentRunner`, `ShepherdGit`, `ShepherdGitHub`, `ShepherdPRSource`) so every test fake in `tools/issue_agent/tests/fakes.py` inherits from `issue_agent.boundaries` cleanly (satisfying `tests_hygiene` with zero allowlist entries).
- `dispatch.py` stays thin and reuses its existing `ThreadPoolExecutor`, `GitCloneWorkspace`, private JSON logging, public-safe summary lines, and unified `in_flight` thread-number lock across both normal threads and shepherd PRs.

### 2.2 `infra/webhook-dispatch/` DAG (Unchanged Standalone Boundary)

`infra/webhook-dispatch/` deploys standalone to Cloud Functions gen2 (`allowedDependencies: []`) and keeps its existing 5-file DAG (`main.py -> {handler.py -> webhook.py, github_dispatch.py} -> validation.py`):
- `webhook.py`: extend `WebhookConfig` and event routing for bare approvals, `push` to `refs/heads/main`, and failed `unit-tests` `check_run` events.
- `handler.py`: parse optional `AGENT_LOGINS` env var (comma-separated) into `WebhookConfig.agent_logins`.
- `README.md`: update deploy flags and GitHub App webhook event subscriptions.

### 2.3 `infra/github/` (Repo & Ruleset Settings as Code)

- `infra/github/ruleset-main.json`: set `dismiss_stale_reviews_on_push: false` and `strict_required_status_checks_policy: true`.
- `infra/github/tests/test_ruleset.py`: pin both booleans alongside existing approval-count and `unit-tests` check assertions.
- `infra/github/README.md`: document the one-time owner commands to enable `allow_auto_merge: true` and `delete_branch_on_merge: true` and apply `ruleset-main.json`.

---

## 3. PR Eligibility & Shepherd State Machine

### 3.1 Eligibility Classification (`shepherd_policy.py`)

For each open trusted PR fetched by `GitHubSource.pull_request_states()`:

1. **Structural filter:** Must satisfy `not pr.is_draft`, `not pr.is_cross_repo`, `pr.base_ref == "main"`, and pass `GitHubSource._opened_by_agent`.
2. **Unanswered feedback takes precedence:** If `pr.thread.needs_response(trust)` is `True` (e.g., `wlindley` clicked **Approve** with a nit comment or left a follow-up comment), return `DEFER_TO_WORKER`. The normal PR-feedback worker addresses the comment and posts a marked reply first; once replied, `needs_response` becomes `False` and the shepherd resumes on the next poll/run.
3. **Latest owner review must be `APPROVED`:** Filter REST reviews (`pulls/{n}/reviews`) to `user.login == trust.owner`, non-null `submitted_at`, and `state in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}` (`COMMENTED` reviews do not revoke approval; they are covered by step 2). Sort by `(submitted_at, review_id)`; require the latest to be `APPROVED`.
4. **Escalation pause gate:** Scan `pr.thread.trusted_entries(trust)` for the latest agent entry containing `ESCALATION_MARKER_PREFIX = "<!-- forecast-agent-shepherd:re-review"`. If present and `latest_approval.submitted_at <= last_escalation.created_at`, return `PAUSED_FOR_REREVIEW`. A new `APPROVED` review from `wlindley` (`submitted_at > last_escalation.created_at`) automatically lifts the pause.
5. Otherwise, return `ELIGIBLE`.

### 3.2 Escalation Marker Format

Every shepherd escalation comment starts with the standard header and embeds the pause marker:

```markdown
🤖 **Agent:** Needs re-review on PR #<n>: <short reason>
<!-- forecast-agent -->
<!-- forecast-agent-shepherd:re-review head=<sha> -->

<deterministic reasons + agent summary + changed files>

Auto-merge has been disabled. Please review the update and submit a new **Approve** review when ready to land.
```

Clean updates and trivial conflict merges stay quiet (no comment spam; the merge commit is visible in the PR timeline).

### 3.3 Action State Machine (`shepherd.py`)

Executed inside an isolated `GitCloneWorkspace` for each `ELIGIBLE` PR (prioritized ahead of new issue threads in `_Dispatcher`, oldest PR number first):

```mermaid
flowchart TD
  START["Checkout origin/head_ref & verify HEAD == pr.head_oid"] --> WF{"Touches .github/workflows/?"}
  WF -- Yes --> ESC_WF["Disarm auto-merge + post manual-merge escalation"]
  WF -- No --> UTD{"origin/main ancestor of HEAD?"}

  UTD -- Yes --> CI{"unit-tests status on head_oid"}
  CI -- PASSED --> MERGE["gh pr merge --merge --match-head-commit"]
  CI -- PENDING --> ARM{"auto_merge_enabled?"}
  ARM -- Yes --> NOOP["No-op (waiting on CI)"]
  ARM -- No --> ENABLE["gh pr merge --auto --merge --match-head-commit (fallback to direct merge if already clean)"]
  CI -- FAILED --> FIX["Disarm auto-merge -> fetch job log tail -> offline agy CI fix -> commit & push -> ALWAYS escalate re-review"]

  UTD -- No (behind main) --> TRY["git -c merge.conflictStyle=diff3 merge --no-commit --no-ff origin/main"]
  TRY -- Exit 0 (clean) --> PUSH_CLEAN["git commit --no-edit -> git push -> enable auto-merge (--match-head-commit)"]
  TRY -- Conflict --> DISARM["1. Disarm auto-merge FIRST (abort if error)"]
  DISARM --> SNAP["2. Snapshot clean index blobs + diff3 hunks"]
  SNAP --> AGY["3. Run offline agy (no GH_TOKEN) -> write external verdict.json"]
  AGY --> CHECK{"Clean resolution + merge commit valid?"}
  CHECK -- No --> ABORT["git merge --abort -> post unresolved-conflict escalation"]
  CHECK -- Yes --> VERIFY["4. Deterministic verify_trivial_merge AND agent verdict == trivial"]
  VERIFY -- Both trivial --> PUSH_TRIV["git push -> enable auto-merge (--match-head-commit)"]
  VERIFY -- Either non-trivial --> RECHECK_DISARM["Re-verify auto-merge disarmed -> git push -> post re-review escalation + summary"]
```

**Race-condition & loop safeguards:**
- **`HEAD != pr.head_oid`:** Skip cleanly (`stale_head`); the next poll/run re-evaluates fresh state.
- **`--match-head-commit <sha>`:** Every `gh pr merge` / `--auto` call pins the exact commit SHA verified by the shepherd.
- **Double disarm guard:** Before pushing ANY non-trivial commit (conflict or CI fix), `disable_auto_merge` is called again to close any window where someone enabled auto-merge while `agy` was running. If disabling fails with an error other than "already disabled", the shepherd aborts **without pushing**.
- **No infinite loops:** Every failed/escalated outcome posts a `re-review` comment newer than the owner's approval, pausing the shepherd until `wlindley` submits a fresh `APPROVED` review.
- **Unified deduplication in `_Dispatcher`:** `_Dispatcher` tracks `in_flight` thread numbers across both normal threads and shepherd PRs (so a PR is never worked on by two workers simultaneously) and deduplicates shepherd PRs within one run by `ShepherdFingerprint = (head_oid, main_oid, check_status, auto_merge_enabled, last_approval_at)`. When `up_to_date and check_status == PENDING and auto_merge_enabled`, the PR is skipped before even opening a clone.

---

## 4. Deterministic Trivial-Merge Verifier (`conflict_check.py`)

This pure stdlib module enforces the owner's exact threshold independently of the LLM.

### 4.1 Pre-Resolution Snapshot (`MergeSnapshot`)

Captured right after `git merge --no-commit --no-ff origin/main` reports conflicts:
- `ours_sha`, `theirs_sha`, `base_sha`.
- `clean_blobs`: `{path: (mode, blob_sha)}` for every stage-0 path in `git ls-files -s`.
- `conflicted_paths`: all paths with unmerged stages (`git ls-files -u`).
- `structural_conflicts`: any conflicted path missing stage 1, 2, or 3 (delete/modify, add/add, rename/delete), having differing file modes across stages, non-regular-file mode (symlink/submodule), or NUL bytes (binary file).
- `diff3_files`: for every normal 3-stage text conflict, run `git merge-file -p --diff3 --object-id --marker-size=15 <ours_oid> <base_oid> <theirs_oid>` (using 15-char markers so literal 7-char `<<<<<<<` in source/tests never collides) and parse into `Diff3File(clean_segments, hunks)` where each `ConflictHunk` holds `(base, ours, theirs)` line tuples.

### 4.2 Post-Resolution Verification Rules (`verify_trivial_merge`)

A resolved merge tree is classified `is_trivial = True` **if and only if ALL** of the following hold:

1. **Zero structural conflicts** (`not snapshot.structural_conflicts`).
2. **Exact non-conflicted tree invariance:** Every path outside `snapshot.conflicted_paths` in the resolved tree has the exact same `(mode, blob_sha)` as `snapshot.clean_blobs`, and no files were added or deleted.
3. **No mode changes, binary writes, or leftover conflict markers** (`<<<<<<<`, `=======`, `>>>>>>>`) in any conflicted file.
4. **Non-conflicted regions preserved verbatim:** In every conflicted file `p`, all clean segments `K_0, K_1, ..., K_m` from `Diff3File` appear verbatim and in order in the resolved file (`K_0` as exact prefix, `K_m` as exact suffix), yielding extracted resolved lines `res_j` for each hunk `H_j`. Editing even one line outside a conflict hunk fails the check.
5. **Every conflict hunk `H_j = (base, ours, theirs)` passes `is_trivial_hunk(base, ours, theirs, res_j)`:**
   - Compute line-level opcodes `SequenceMatcher(None, base, ours)` and `SequenceMatcher(None, base, theirs)`.
   - Walk `base` indices `0..len(base)`:
     - **Pure insertions at base index `i`:**
       - Single-sided insertion (`ours` or `theirs` only): must appear verbatim in `res_j`.
       - Both-sided insertion (`A` from `ours`, `B` from `theirs`): `res_j` at slot `i` must have exact line multiset `Counter(actual) == Counter(A + B)` (allowing `A + B`, `B + A`, or sorted interleaving such as alphabetical imports/`REQUIRED_SUITES`, while forbidding adding, dropping, or editing any line).
     - **Line slices `[i1, i2)` modified/deleted:**
       - Touched by one side only: must match that side's replacement/deletion verbatim.
       - Identical replacement/deletion by both sides on `[i1, i2)`: deduplicated once verbatim.
       - **Single-line disjoint token merge** (`i2 - i1 == 1`, `len(ours_repl) == len(theirs_repl) == len(res_slice) == 1`): passes `is_trivial_single_line_merge`:
         - Leading indentation must match across `ours`, `theirs`, and `resolved` (protects Python block structure).
         - Tokenize non-whitespace tokens (identifiers, numbers, string literals, multi-char operators, punctuation) and compute `SequenceMatcher` opcodes `base_toks -> ours_toks` and `base_toks -> theirs_toks`.
         - Require disjoint edits on `base_toks` (no conflicting replacement/deletion of the same base token span unless identical); at any shared token insertion point `k`, resolved tokens must equal `ins_o + ins_t` or `ins_t + ins_o` verbatim.
       - Any other overlapping edit/delete → **non-trivial (`False`)**.

### 4.3 Concrete Examples

| Conflict scenario | Deterministic result | Action |
|---|---|---|
| Both PRs add entries to `REQUIRED_SUITES` or import statements (different order or sorted) | **Trivial** (exact line multiset at shared insert point) | Push + arm auto-merge |
| Base: `from m import a, b`; Ours: `+ , c`; Theirs: `+ , d`; Resolved: `from m import a, b, c, d` | **Trivial** (single-line disjoint token merge) | Push + arm auto-merge |
| Base: `def f(x):`; Ours: `def f(x: int):`; Theirs: `def f(x) -> int:`; Resolved: `def f(x: int) -> int:` | **Trivial** (disjoint token positions on one line) | Push + arm auto-merge |
| Base: `timeout = 30`; Ours: `timeout = 60`; Theirs: `timeout = 120`; Resolved: `60`, `120`, or `90` | **Significant** (conflicting replace of token `30`) | Disarm + push + escalate |
| Ours renames `foo(x)` to `foo(x, y)`; Theirs calls `foo(1)`; Resolved updates call to `foo(1, 0)` | **Significant** (invented args / edited outside conflict hunk) | Disarm + push + escalate |
| Delete/modify conflict, add/add conflict, binary conflict, or file modified outside conflicted set | **Significant** (structural / out-of-scope guard) | Disarm + push + escalate |
| Clean git merge, but `unit-tests` fails semantically on the combined commit | **Significant** (CI fix always requires code changes) | Disarm + fix + push + escalate |

---

## 5. Offline Shepherd Agent & Structured Verdict (`shepherd_prompt.md`, `prompt.py`)

- `dispatch.py` creates **two** `FallbackRunner` instances sharing the same `ModelChains.heavy`:
  1. `worker_runner`: `AgyRunner(make_subprocess_exec(env_factory))` (has `GH_TOKEN`, unchanged for normal issues & PR feedback).
  2. `shepherd_runner`: `AgyRunner(make_subprocess_exec(offline_env_factory))` where `offline_env_factory` explicitly strips `GH_TOKEN` and `GITHUB_TOKEN`.
- Before invoking `shepherd_runner`, `Shepherd` creates a temp directory outside `work_cwd` and passes `verdict_path = <tmp>/verdict.json` into the prompt.
- `shepherd_prompt.md` defines two focused templates (loaded by `prompt.py` with single-pass placeholder substitution, matching `worker_prompt()`):
  1. **Conflict-resolution prompt:** Gives PR metadata, trusted transcript, conflicted file paths, strict rubric (matching §4), instructions to resolve conflicts in place without pushing/merging/commenting, and schema for `verdict.json`:
     ```json
     {
       "verdict": "trivial" | "significant",
       "summary": "1-3 sentence plain-English summary of what changed beyond keeping both sides (or why trivial)."
     }
     ```
  2. **CI-failure fix prompt:** Gives PR metadata, trusted transcript, bounded `unit-tests` failure log tail (≤ 200 lines / 12 KB), and asks `agy` to fix the failure and write `{"verdict": "significant", "summary": "..."}` to `verdict_path`.
- `parse_agent_verdict(path)` validates strict JSON and enum values; missing, unreadable, or malformed files fail closed to `AgentVerdict(Verdict.SIGNIFICANT, "agent verdict missing or invalid")`.

---

## 6. Key Interfaces & Data Models

### 6.1 `tools/issue_agent/shepherd_policy.py`
```python
ESCALATION_MARKER_PREFIX = "<!-- forecast-agent-shepherd:re-review"
REQUIRED_CHECK_NAME = "unit-tests"
GITHUB_ACTIONS_APP_ID = 15368

class CheckStatus(Enum):
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"

class ReviewState(Enum):
    APPROVED = "APPROVED"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"
    DISMISSED = "DISMISSED"

class Eligibility(Enum):
    ELIGIBLE = "eligible"
    DEFER_TO_WORKER = "defer_to_worker"
    NOT_APPROVED = "not_approved"
    PAUSED_FOR_REREVIEW = "paused_for_rereview"
    INELIGIBLE = "ineligible"

@dataclass(frozen=True)
class ReviewDecision:
    author: str
    state: ReviewState
    submitted_at: datetime
    review_id: int

@dataclass(frozen=True)
class PullRequestState:
    thread: Thread
    head_ref: str
    head_oid: str
    base_ref: str
    is_draft: bool
    is_cross_repo: bool
    auto_merge_enabled: bool
    reviews: tuple[ReviewDecision, ...]
    check_status: CheckStatus
    failed_check_run_id: int | None = None

def classify_pr(pr: PullRequestState, trust: Trust) -> Eligibility: ...
def latest_owner_approval(pr: PullRequestState, owner: str) -> ReviewDecision | None: ...
def is_workflow_path(path: str) -> bool: ...
def format_escalation_comment(pr_number: int, head_oid: str, title: str, reasons: Sequence[str], summary: str, changed_files: Sequence[str]) -> str: ...
```

### 6.2 `tools/issue_agent/boundaries.py` (additions)
```python
class MergeOutcomeKind(Enum):
    CLEAN = "clean"
    CONFLICT = "conflict"

@dataclass(frozen=True)
class ResolvedTreeState:
    head_oid: str
    parents: tuple[str, ...]
    blobs: Mapping[str, tuple[str, str]]       # path -> (mode, blob_sha)
    resolved_texts: Mapping[str, bytes]        # conflicted_path -> raw bytes
    untracked_files: tuple[str, ...]
    unmerged_paths: tuple[str, ...]

class ShepherdGit(Protocol):
    def checkout_branch(self, cwd: str, branch: str) -> str: ...  # returns HEAD SHA
    def is_ancestor(self, cwd: str, ancestor: str, descendant: str) -> bool: ...
    def changed_files(self, cwd: str, rev_range: str) -> tuple[str, ...]: ...
    def start_merge(self, cwd: str, target_ref: str) -> MergeOutcomeKind: ...
    def snapshot_merge(self, cwd: str, ours_sha: str, theirs_sha: str) -> MergeSnapshot: ...
    def inspect_resolution(self, cwd: str, conflicted_paths: frozenset[str]) -> ResolvedTreeState: ...
    def commit_merge(self, cwd: str) -> str: ...                  # stages if MERGE_HEAD, returns commit SHA
    def commit_all(self, cwd: str, message: str) -> str | None: ...
    def abort_merge(self, cwd: str) -> None: ...
    def push_branch(self, cwd: str, branch: str) -> None: ...

class ShepherdGitHub(Protocol):
    def merge_pr(self, number: int, head_oid: str) -> None: ...
    def enable_auto_merge(self, number: int, head_oid: str) -> None: ...
    def disable_auto_merge(self, number: int) -> None: ...
    def comment_pr(self, number: int, body: str) -> None: ...
    def fetch_failed_job_log(self, check_run_id: int, *, max_lines: int = 200, max_bytes: int = 12_288) -> str: ...

class ShepherdPRSource(Protocol):
    def pull_request_states(self) -> list[PullRequestState]: ...
    def main_head_oid(self) -> str: ...
```

### 6.3 `tools/issue_agent/github_source.py` (additions)
- `pull_request_states() -> list[PullRequestState]`: lists open PRs with `number,title,url,author,body,createdAt,headRefName,headRefOid,baseRefName,isDraft,isCrossRepository,autoMergeRequest`; filters by `_opened_by_agent`; parses REST reviews into both `Entry` (for `Thread` feedback) and `ReviewDecision` (for `APPROVED`/`CHANGES_REQUESTED`/`DISMISSED` state); queries `repos/{repo}/commits/{head_oid}/check-runs?check_name=unit-tests&per_page=100` (filtered to `app.id == 15368`) only for PRs whose latest owner review is `APPROVED` (avoids wasted API calls on unapproved PRs!).
- `main_head_oid() -> str`: queries `repos/{repo}/git/ref/heads/main` (`object.sha`).
- Existing `pull_requests()` and `pending()` behavior remains 100% backward-compatible.

---

## 7. Instant Wakeups (`infra/webhook-dispatch/`) & Repo Settings (`infra/github/`)

### 7.1 Webhook Filter Rules (`infra/webhook-dispatch/webhook.py`)

| Event | Allowed `sender` | Condition | Result |
|---|---|---|---|
| `ping` | any (valid HMAC) | — | `200 pong` |
| `pull_request_review` | `owner` only | `action == "submitted"` AND `review.state.lower() == "approved"` (even with empty body) | `202 dispatched` |
| `pull_request_review` | `owner` only | `action in {"submitted", "edited"}` AND non-empty `review.body` | `202 dispatched` |
| `pull_request_review_comment` | `owner` only | `action in {"created", "edited"}` AND non-empty `comment.body` | `202 dispatched` |
| `push` | `owner` or `agent_logins` | `ref == f"refs/heads/{default_branch}"` AND `not deleted` | `202 dispatched` |
| `check_run` | `owner` or `agent_logins` | `action == "completed"`, `check_run.name == required_check`, `conclusion in {"failure", "timed_out"}`, non-empty `check_suite.head_branch != default_branch` | `202 dispatched` |
| Everything else | any (valid HMAC) | — | `200 ignored` |

- `Settings.from_env` reads optional `AGENT_LOGINS` (comma-separated, e.g. `forecast-agent[bot]`), defaulting to `frozenset()` so existing deployments stay compatible without crashing.
- Sender validation stays strict: `pull_request_review*` never admits `agent_logins`; `push` and `check_run` admit `owner` and `agent_logins` only, preventing third-party DoS/runner churn.

### 7.2 `infra/github/ruleset-main.json` & Repo Settings

- `ruleset-main.json` diff:
  - `"dismiss_stale_reviews_on_push": false` (was `true`)
  - `"strict_required_status_checks_policy": true` (was `false`)
  - Keeps `"required_approving_review_count": 1`, `unit-tests` pinned to GitHub Actions (`integration_id: 15368`), `deletion`, `non_fast_forward`, and admin bypass.
- One-time owner repo settings (documented in `infra/github/README.md`):
  - `allow_auto_merge: true`
  - `delete_branch_on_merge: true`

---

## 8. Boundary Test Plan

All unit tests run via `python3 tools/run_tests.py` with zero mocking frameworks and zero new allowlist entries:

1. **`tools/issue_agent/tests/test_conflict_check.py`** (pure unit tests):
   - Diff3 parser: single/multi-hunk files, 15-char markers containing literal 7-char `<<<<<<<` text, malformed/nested markers (fail closed).
   - Multi-line trivial merges: both sides insert lines (ours-then-theirs, theirs-then-ours, alphabetically sorted interleaving), single-sided edit + other-sided insert, identical edits deduplicated.
   - Single-line trivial merges: disjoint additions on import lines (`a, b` → `a, b, c, d`), disjoint edits at different positions on one signature (`def f(x: int) -> int:`), rejecting indentation changes and conflicting value replacements (`30 -> 60` vs `30 -> 120`).
   - Rejection cases: dropped change from either side, invented line/token, edited line outside conflict hunks, modified/added/deleted file outside conflicted set, structural conflicts (delete/modify, add/add, mode change, binary), leftover conflict markers, missing/invalid `verdict.json`.
2. **`tools/issue_agent/tests/test_shepherd_policy.py`** (pure unit tests):
   - Eligibility matrix: approved clean PR, unapproved PR, `CHANGES_REQUESTED` after `APPROVED`, `APPROVED` after `CHANGES_REQUESTED`, `COMMENTED` after `APPROVED` with vs without reply, draft PR, fork PR, non-`main` base, paused after `re-review` escalation, unpaused after newer `APPROVED` review, ignoring spoofed third-party approvals or unmarked bot comments.
   - Escalation comment formatting (carries `MARKER` + `re-review` marker + head SHA + reasons + summary).
3. **`tools/issue_agent/tests/test_shepherd_git.py`** (real temporary git repos):
   - Clean merge, 3-way text conflict snapshot with 15-char `diff3` markers, delete/modify and add/add structural conflict detection, verifying real git tree SHA equality before/after resolution, workflow path detection, abort on failure.
4. **`tools/issue_agent/tests/test_shepherd_github.py`** (fake `gh` runner):
   - `merge_pr`, `enable_auto_merge` (including `--match-head-commit` and clean-status fallback), `disable_auto_merge` (idempotent when already disabled, raises on real error), `comment_pr` via `--body-file`, `fetch_failed_job_log` truncation.
5. **`tools/issue_agent/tests/test_shepherd.py`** (boundary fakes in `tools/issue_agent/tests/fakes.py` subclassing `issue_agent.boundaries`):
   - Full state machine coverage: up-to-date passed → merge; up-to-date pending → arm auto-merge or no-op if already armed; behind clean → merge + push + arm (0 LLM calls); behind trivial conflict (both agree) → disarm, resolve, verify, push, re-arm; behind trivial deterministic + agent says significant → fail-closed escalate; behind significant conflict → disarm (incl. re-verify before push), push, escalate with summary; disarm failure → abort without pushing; `.github/workflows/` touch → immediate manual escalation; semantic `unit-tests` failure → disarm, fix, push, always escalate; stale `head_oid` → skip cleanly.
6. **`tools/issue_agent/tests/test_github_source.py` & `test_dispatch.py` & `test_prompt.py`**:
   - REST review state parsing + `check-runs` filtering (`integration_id == 15368`, latest run, pending/passed/failed).
   - `_Dispatcher` running shepherd PRs alongside normal threads, unified `in_flight` mutual exclusion, offline `shepherd_runner` (asserts `GH_TOKEN` stripped), fingerprint deduplication, zero-pending exit 0.
   - Shepherd prompt rendering (placeholder safety with `{...}` in titles/logs).
7. **`infra/webhook-dispatch/tests/test_webhook.py` & `test_handler.py`**:
   - Bare owner approval dispatches; bare non-approval comment still ignored; bot/stranger approval ignored; `push` to `refs/heads/main` by owner or `forecast-agent[bot]` dispatches; `push` to feature branch or deleted ref or stranger ignored; `check_run` failed `unit-tests` on PR branch by owner/bot dispatches; passing check / other check name / `main` branch / stranger ignored; `AGENT_LOGINS` env parsing.
8. **`infra/github/tests/test_ruleset.py`**:
   - Pins `dismiss_stale_reviews_on_push == False` and `strict_required_status_checks_policy == True` alongside existing assertions.
9. **Repo-wide gates:** `tools/issue_agent/tests/test_typecheck.py` (`mypy`), `quality/tests/test_conformance.py`, and `python3 tools/run_tests.py`.

---

## 9. Implementation & Rollout Plan

Split into two clean, small-commit PRs (each commit ≤ 200 LOC):

- **PR 1 (`issue-82-pr1-shepherd`):** `tools/issue_agent/` core shepherd (`conflict_check.py`, `shepherd_policy.py`, `boundaries.py`, `shepherd_prompt.md`, `prompt.py`, `shepherd_git.py`, `shepherd_github.py`, `github_source.py`, `shepherd.py`, `dispatch.py`, and full unit tests). Safe to merge before repo settings change (normal issue dispatch is unaffected if `allow_auto_merge` is still off).
- **PR 2 (`issue-82-pr2-infra`):** `infra/webhook-dispatch/` event extensions + tests, `infra/github/ruleset-main.json` + tests + README rollout commands, and mark `docs/design/issue-82.md` **implemented**.

### One-Time Owner Cutover Steps (after PR 2 merges)
1. Enable auto-merge and auto-delete branches on `wlindley/forecast`:
   ```bash
   gh api -X PATCH repos/wlindley/forecast -F allow_auto_merge=true -F delete_branch_on_merge=true
   ```
2. Apply updated `protect-main` ruleset:
   ```bash
   RULESET=$(gh api repos/wlindley/forecast/rulesets -q '.[] | select(.name=="protect-main") | .id')
   gh api -X PUT repos/wlindley/forecast/rulesets/$RULESET --input infra/github/ruleset-main.json
   ```
3. Redeploy Cloud Run `webhook-dispatch` adding `AGENT_LOGINS=forecast-agent[bot]` to `--set-env-vars`, and in the `forecast-agent` GitHub App settings (**Permissions & events**): under **Repository permissions**, set **Checks: Read-only** (which unlocks **Check run**), then under **Subscribe to events** additionally check **Push** and **Check run** (alongside existing **Pull request review** and **Pull request review comment**), save, and accept the updated permission on the `wlindley/forecast` installation.
