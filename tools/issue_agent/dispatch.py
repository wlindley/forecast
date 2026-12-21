from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, TextIO

from forecast_common.clock import SystemClock
from forecast_common.subprocess_util import format_cli_error
from forecast_common.validation import require_finite_float, require_pos_int
from issue_agent.agy_runner import AgyRunner, make_subprocess_exec, subprocess_exec
from issue_agent.app_token import DEFAULT_KEY_PATH, AppConfig, TokenCache
from issue_agent.boundaries import (
    AgentRunner, EnvFactory, ManualStepSource, MonotonicClock, RunResult,
    ShepherdPRSource, SubprocessExec, ThreadSource, WorkspaceFactory,
)
from issue_agent.github_source import GitHubSource, gh, make_gh_runner
from issue_agent.manual_step_github import GitHubManualStepClient
from issue_agent.manual_step_policy import (
    ClosedManualStepIssue, ManualStepEligibility, classify_closed_manual_step,
)
from issue_agent.manual_step_verifier import ManualStepVerifier, VerifyAction, VerifyResult
from issue_agent.model_policy import FallbackRunner, ModelChains
from issue_agent.prompt import worker_prompt
from issue_agent.shepherd import Shepherd, ShepherdAction, ShepherdResult
from issue_agent.shepherd_git import GitShepherdRepo
from issue_agent.shepherd_github import GitHubShepherdClient
from issue_agent.shepherd_policy import (
    CheckStatus,
    Eligibility,
    PullRequestState,
    classify_pr,
    has_bot_github_approval,
    latest_owner_approval,
)
from issue_agent.thread import Thread, Trust
from issue_agent.workspace import GitCloneWorkspace, StaticWorkspace

DEFAULT_MODELS = Path(__file__).with_name("models.json")
DEFAULT_LOG_DIR = Path.home() / "logs" / "agent-runs"
DEFAULT_MAX_WORKERS = 2
DEFAULT_POLL_INTERVAL_S = 30.0
DEFAULT_PICKUP_WINDOW_S = 45 * 60.0
DEFAULT_VERIFIER_TIMEOUT_S = 10 * 60
_DEFAULT_CLOCK = SystemClock()
_TOKEN_ENV_KEYS = frozenset({"GH_TOKEN", "GITHUB_TOKEN"})

Fingerprint = tuple[tuple[datetime, str], ...]
ShepherdFingerprint = tuple[str, str, CheckStatus, bool, datetime | None, bool]


@dataclass(frozen=True)
class DispatchConfig:
    max_workers: int = DEFAULT_MAX_WORKERS
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S
    pickup_window_s: float = DEFAULT_PICKUP_WINDOW_S

    def __post_init__(self) -> None:
        require_pos_int(self.max_workers, "max_workers")
        if require_finite_float(self.poll_interval_s, "poll_interval_s") < 0:
            raise ValueError("poll_interval_s must be >= 0")
        if require_finite_float(self.pickup_window_s, "pickup_window_s") < 0:
            raise ValueError("pickup_window_s must be >= 0")


class _TokenEnv:

    def __init__(self, cache: TokenCache):
        self._cache = cache

    def __call__(self) -> dict[str, str]:
        return {**os.environ, "GH_TOKEN": self._cache.token()}


class OfflineEnv:

    def __init__(self, base: Mapping[str, str] | None = None) -> None:
        self._base = base

    def __call__(self) -> dict[str, str]:
        src = os.environ if self._base is None else self._base
        return {k: v for k, v in src.items() if k not in _TOKEN_ENV_KEYS}


def _request_fingerprint(thread: Thread, trust: Trust) -> Fingerprint:
    return tuple((e.created_at, e.body) for e in thread.unanswered_requests(trust))


def _shepherd_fingerprint(pr: PullRequestState, main_oid: str, trust: Trust) -> ShepherdFingerprint:
    approval = latest_owner_approval(pr, trust)
    return (
        pr.head_oid,
        main_oid,
        pr.check_status,
        pr.auto_merge_enabled,
        approval.approved_at if approval is not None else None,
        has_bot_github_approval(pr, trust),
    )


def _write_log(log_dir: Path, stamp: datetime, thread: Thread,
               result: RunResult, duration_s: float) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    name = f"{stamp.strftime('%Y%m%dT%H%M%SZ')}-{thread.kind.value}-{thread.number}.json"
    path = log_dir / name
    record = {
        "timestamp": stamp.isoformat(),
        "kind": thread.kind.value,
        "number": thread.number,
        "url": thread.url,
        "model": result.model,
        "ok": result.ok,
        "error": result.error,
        "duration_s": round(duration_s, 2),
        "usage": dict(result.usage),
        "output": result.output,
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def _summary_line(thread: Thread, result: RunResult, duration_s: float) -> str:
    status = "ok" if result.ok else f"error ({result.error})"
    model = result.model or "(default)"
    tokens = result.usage.get("total_tokens", 0)
    return (f"{thread.kind.value} #{thread.number}: {status} "
            f"model={model} {duration_s:.1f}s {tokens} tokens")


def _write_shepherd_log(log_dir: Path, stamp: datetime, pr: PullRequestState,
                        result: ShepherdResult, duration_s: float) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    name = f"{stamp.strftime('%Y%m%dT%H%M%SZ')}-shepherd-{pr.thread.number}.json"
    path = log_dir / name
    record = {
        "timestamp": stamp.isoformat(),
        "kind": "shepherd",
        "number": pr.thread.number,
        "url": pr.thread.url,
        "head_oid": result.head_oid or pr.head_oid,
        "action": result.action.value,
        "model": result.model,
        "ok": result.ok,
        "error": result.error,
        "duration_s": round(duration_s, 2),
        "usage": dict(result.usage),
        "output": result.output,
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def _shepherd_summary_line(pr: PullRequestState, result: ShepherdResult, duration_s: float) -> str:
    status = "ok" if result.ok else f"error ({result.error})"
    model = result.model or "(none)"
    tokens = result.usage.get("total_tokens", 0)
    return (f"shepherd pr #{pr.thread.number}: {result.action.value} ({status}) "
            f"model={model} {duration_s:.1f}s {tokens} tokens")


def _write_verify_log(log_dir: Path, stamp: datetime, issue: ClosedManualStepIssue,
                      result: VerifyResult, duration_s: float) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    name = f"{stamp.strftime('%Y%m%dT%H%M%SZ')}-verify-{issue.thread.number}.json"
    path = log_dir / name
    record = {
        "timestamp": stamp.isoformat(),
        "kind": "issue",
        "number": issue.thread.number,
        "url": issue.thread.url,
        "action": f"manual_step_verify:{result.action.value}",
        "model": result.model,
        "ok": result.ok,
        "error": result.error,
        "duration_s": round(duration_s, 2),
        "usage": dict(result.usage),
        "output": result.output,
    }
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path


def _verify_summary_line(issue: ClosedManualStepIssue, result: VerifyResult, duration_s: float) -> str:
    status = "ok" if result.ok else f"error ({result.error})"
    model = result.model or "(none)"
    tokens = result.usage.get("total_tokens", 0)
    return (f"verify issue #{issue.thread.number}: {result.action.value} ({status}) "
            f"model={model} {duration_s:.1f}s {tokens} tokens")


@dataclass(frozen=True)
class _DispatchExtras:
    shepherd: Shepherd | None = None
    pr_source: ShepherdPRSource | None = None
    manual_step_verifier: ManualStepVerifier | None = None
    manual_step_source: ManualStepSource | None = None


class _Dispatcher:

    def __init__(
        self, source: ThreadSource, runner: AgentRunner, trust: Trust,
        workspace: WorkspaceFactory, log_dir: Path, config: DispatchConfig, *,
        out: TextIO, mono: MonotonicClock, utc_now: Callable[[], datetime],
        extras: _DispatchExtras | None = None,
    ):
        ext = extras or _DispatchExtras()
        self._source, self._runner, self._trust = source, runner, trust
        self._workspace, self._log_dir, self._config = workspace, log_dir, config
        self._out, self._mono, self._utc_now = out, mono, utc_now
        self._shepherd, self._pr_source = ext.shepherd, ext.pr_source
        self._verifier, self._manual_step_source = ext.manual_step_verifier, ext.manual_step_source
        self._out_lock = threading.Lock()
        self._queue: deque[Thread] = deque()
        self._shepherd_queue: deque[tuple[PullRequestState, str]] = deque()
        self._verify_queue: deque[ClosedManualStepIssue] = deque()
        self._in_flight: dict[Future[bool], int] = {}
        self._shepherd_futures: set[Future[bool]] = set()
        self._shepherd_actions: dict[int, ShepherdAction] = {}
        self._shepherd_stale_retries: set[int] = set()
        self._dispatched: dict[int, Fingerprint] = {}
        self._dispatched_shepherd: dict[int, ShepherdFingerprint] = {}
        self._dispatched_verify: dict[int, datetime] = {}
        self._failed = False

    def _emit(self, line: str) -> None:
        with self._out_lock:
            print(line, file=self._out)

    def _claimed_numbers(self) -> set[int]:
        return (
            set(self._in_flight.values())
            | {t.number for t in self._queue}
            | {pr.thread.number for pr, _ in self._shepherd_queue}
            | {item.thread.number for item in self._verify_queue}
        )

    def _acknowledge(self, thread: Thread) -> None:
        try:
            self._source.acknowledge(thread)
        except Exception as exc:
            self._emit(f"dispatch: warn: acknowledge {thread.kind.value} #{thread.number} "
                       f"failed ({type(exc).__name__})")

    def _enqueue_new(self, threads: list[Thread]) -> None:
        claimed = self._claimed_numbers()
        fresh: list[tuple[Thread, Fingerprint]] = []
        for thread in threads:
            if thread.number in claimed:
                continue
            fp = _request_fingerprint(thread, self._trust)
            if self._dispatched.get(thread.number) == fp:
                continue
            fresh.append((thread, fp))
        for thread, fp in fresh:
            self._acknowledge(thread)
            self._dispatched[thread.number] = fp
            self._queue.append(thread)

    def _enqueue_shepherd(self, prs: list[PullRequestState], main_oid: str) -> None:
        claimed = self._claimed_numbers()
        eligible = sorted(
            (p for p in prs if classify_pr(p, self._trust) is Eligibility.ELIGIBLE),
            key=lambda p: p.thread.number,
        )
        for pr in eligible:
            if pr.thread.number in claimed:
                continue
            fp = _shepherd_fingerprint(pr, main_oid, self._trust)
            if self._dispatched_shepherd.get(pr.thread.number) == fp:
                continue
            self._dispatched_shepherd[pr.thread.number] = fp
            self._shepherd_queue.append((pr, main_oid))
            claimed.add(pr.thread.number)

    def _enqueue_manual_steps(self, issues: list[ClosedManualStepIssue]) -> None:
        claimed = self._claimed_numbers()
        eligible = sorted(
            (i for i in issues if classify_closed_manual_step(i, self._trust) is ManualStepEligibility.ELIGIBLE),
            key=lambda i: i.thread.number,
        )
        for item in eligible:
            num = item.thread.number
            if num in claimed or self._dispatched_verify.get(num) == item.closed_at:
                continue
            self._dispatched_verify[num] = item.closed_at
            self._verify_queue.append(item)
            claimed.add(num)

    def _fill_slots(self, pool: ThreadPoolExecutor) -> None:
        if self._shepherd_queue and not self._shepherd_futures and len(self._in_flight) < self._config.max_workers:
            pr, main_oid = self._shepherd_queue.popleft()
            fut = pool.submit(self._run_shepherd, pr, main_oid)
            self._in_flight[fut] = pr.thread.number
            self._shepherd_futures.add(fut)
        while self._verify_queue and len(self._in_flight) < self._config.max_workers:
            item = self._verify_queue.popleft()
            self._in_flight[pool.submit(self._run_verify, item)] = item.thread.number
        while self._queue and len(self._in_flight) < self._config.max_workers:
            thread = self._queue.popleft()
            self._in_flight[pool.submit(self._run_thread, thread)] = thread.number

    def _refresh_shepherd_queue(self) -> None:
        while self._shepherd_queue:
            pr, _ = self._shepherd_queue.popleft()
            self._dispatched_shepherd.pop(pr.thread.number, None)
        prs, main_oid = self._poll_shepherd()
        self._enqueue_shepherd(prs, main_oid)

    def _reap(self, done: set[Future[bool]]) -> None:
        repoll_shepherd = False
        for fut in done:
            num = self._in_flight.pop(fut)
            self._failed = self._failed or not fut.result()
            if fut not in self._shepherd_futures:
                continue
            self._shepherd_futures.discard(fut)
            with self._out_lock:
                action = self._shepherd_actions.pop(num, None)
            if action is ShepherdAction.STALE_HEAD and num not in self._shepherd_stale_retries:
                self._shepherd_stale_retries.add(num)
                self._dispatched_shepherd.pop(num, None)
                repoll_shepherd = True
            elif action is ShepherdAction.MERGED and self._shepherd_queue:
                repoll_shepherd = True
        if repoll_shepherd:
            self._refresh_shepherd_queue()

    def _run_thread(self, thread: Thread) -> bool:
        start = self._mono()
        try:
            with self._workspace.open(f"{thread.kind.value}-{thread.number}") as work_cwd:
                result = self._runner.run(worker_prompt(thread, self._trust), work_cwd)
        except Exception as exc:
            result = RunResult(False, f"worker error ({type(exc).__name__})")
        duration = self._mono() - start
        _write_log(self._log_dir, self._utc_now(), thread, result, duration)
        self._emit(_summary_line(thread, result, duration))
        return result.ok

    def _run_shepherd(self, pr: PullRequestState, main_oid: str) -> bool:
        assert self._shepherd is not None
        start = self._mono()
        try:
            with self._workspace.open(f"shepherd-{pr.thread.number}") as work_cwd:
                result = self._shepherd.run(pr, work_cwd, main_oid)
        except Exception as exc:
            result = ShepherdResult(
                False, ShepherdAction.FAILED, f"shepherd error ({type(exc).__name__})",
                output=format_cli_error(exc), head_oid=pr.head_oid,
            )
        with self._out_lock:
            self._shepherd_actions[pr.thread.number] = result.action
        duration = self._mono() - start
        _write_shepherd_log(self._log_dir, self._utc_now(), pr, result, duration)
        self._emit(_shepherd_summary_line(pr, result, duration))
        return result.ok

    def _run_verify(self, issue: ClosedManualStepIssue) -> bool:
        assert self._verifier is not None
        start = self._mono()
        try:
            with self._workspace.open(f"verify-{issue.thread.number}") as work_cwd:
                result = self._verifier.verify(issue, work_cwd)
        except Exception as exc:
            result = VerifyResult(False, VerifyAction.ERROR, f"verifier error ({type(exc).__name__})")
        duration = self._mono() - start
        _write_verify_log(self._log_dir, self._utc_now(), issue, result, duration)
        self._emit(_verify_summary_line(issue, result, duration))
        return result.ok

    def _poll_more(self) -> list[Thread]:
        try:
            return self._source.pending()
        except Exception as exc:
            self._emit(f"dispatch: warn: poll failed ({type(exc).__name__})")
            return []

    def _poll_shepherd(self) -> tuple[list[PullRequestState], str]:
        if self._shepherd is None or self._pr_source is None:
            return [], ""
        try:
            prs = self._pr_source.pull_request_states()
            if not any(classify_pr(p, self._trust) is Eligibility.ELIGIBLE for p in prs):
                return [], ""
            return prs, self._pr_source.main_head_oid()
        except Exception as exc:
            self._emit(f"dispatch: warn: shepherd poll failed ({type(exc).__name__})")
            return [], ""

    def _poll_manual_steps(self) -> list[ClosedManualStepIssue]:
        if self._verifier is None or self._manual_step_source is None:
            return []
        try:
            return self._manual_step_source.closed_manual_step_issues()
        except Exception as exc:
            self._emit(f"dispatch: warn: manual-step poll failed ({type(exc).__name__})")
            return []

    def _can_poll(self, run_start: float, next_poll_at: float) -> bool:
        cfg = self._config
        if cfg.poll_interval_s <= 0 or self._queue or self._shepherd_queue or self._verify_queue:
            return False
        if len(self._in_flight) >= cfg.max_workers:
            return False
        now = self._mono()
        return (now - run_start) < cfg.pickup_window_s and (next_poll_at - run_start) < cfg.pickup_window_s

    def _enqueue_polled(self, threads: list[Thread]) -> None:
        prs, main_oid = self._poll_shepherd()
        self._enqueue_shepherd(prs, main_oid)
        self._enqueue_manual_steps(self._poll_manual_steps())
        self._enqueue_new(threads)

    def run(self) -> int:
        self._enqueue_polled(self._source.pending())
        if not self._queue and not self._shepherd_queue and not self._verify_queue:
            self._emit("dispatch: 0 pending threads")
            return 0
        run_start = self._mono() if self._config.poll_interval_s > 0 else 0.0
        next_poll_at = run_start + self._config.poll_interval_s
        with ThreadPoolExecutor(max_workers=self._config.max_workers) as pool:
            self._fill_slots(pool)
            while self._in_flight:
                timeout = max(0.0, next_poll_at - self._mono()) if self._can_poll(run_start, next_poll_at) else None
                done, _ = wait(set(self._in_flight), timeout=timeout, return_when=FIRST_COMPLETED)
                self._reap(done)
                if not done and self._in_flight and self._can_poll(run_start, next_poll_at):
                    self._enqueue_polled(self._poll_more())
                    next_poll_at = self._mono() + self._config.poll_interval_s
                self._fill_slots(pool)
        return 1 if self._failed else 0


def dispatch(
    source: ThreadSource,
    runner: AgentRunner,
    trust: Trust,
    cwd: str,
    log_dir: Path,
    *,
    max_workers: int = DEFAULT_MAX_WORKERS,
    workspace: WorkspaceFactory | None = None,
    poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
    pickup_window_s: float = DEFAULT_PICKUP_WINDOW_S,
    out: TextIO = sys.stdout,
    mono: MonotonicClock = time.monotonic,
    utc_now: Callable[[], datetime] = _DEFAULT_CLOCK.now_utc,
    shepherd: Shepherd | None = None,
    pr_source: ShepherdPRSource | None = None,
    manual_step_verifier: ManualStepVerifier | None = None,
    manual_step_source: ManualStepSource | None = None,
) -> int:
    config = DispatchConfig(max_workers, poll_interval_s, pickup_window_s)
    factory = workspace if workspace is not None else StaticWorkspace(cwd)
    extras = _DispatchExtras(shepherd, pr_source, manual_step_verifier, manual_step_source)
    return _Dispatcher(source, runner, trust, factory, log_dir, config,
                       out=out, mono=mono, utc_now=utc_now, extras=extras).run()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dispatch pending GitHub issue and PR threads.")
    p.add_argument("--repo", default="wlindley/forecast")
    p.add_argument("--owner", default="wlindley")
    p.add_argument("--agent-login", action="append", default=[], dest="agent_logins")
    p.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    p.add_argument("--cwd", default=".")
    p.add_argument("--app-config", type=Path, default=None)
    p.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    p.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    p.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL_S)
    p.add_argument("--pickup-window", type=float, default=DEFAULT_PICKUP_WINDOW_S)
    return p.parse_args(argv)


def build_verifier_runner(
    agy_exec: SubprocessExec,
    chains: ModelChains,
    timeout_s: int = DEFAULT_VERIFIER_TIMEOUT_S,
) -> FallbackRunner:
    return FallbackRunner(AgyRunner(agy_exec, timeout_s=require_pos_int(timeout_s, "timeout_s")), chains.heavy)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    env_factory: EnvFactory | None = None
    if args.app_config is not None:
        cfg = AppConfig.parse(args.app_config.read_text(), key_path=args.key_path)
        env_factory = _TokenEnv(TokenCache(cfg))
    chains = ModelChains.parse(args.models.read_text())
    trust = Trust(args.owner, args.agent_logins)
    gh_run = make_gh_runner(env_factory) if env_factory is not None else gh
    agy_exec = make_subprocess_exec(env_factory) if env_factory is not None else subprocess_exec
    source = GitHubSource(args.repo, args.owner, gh_run, agent_logins=args.agent_logins)
    runner = FallbackRunner(AgyRunner(agy_exec), chains.heavy)
    shepherd_runner = FallbackRunner(AgyRunner(make_subprocess_exec(OfflineEnv())), chains.heavy)
    manual_step_gh = GitHubManualStepClient(args.repo, gh_run)
    shepherd = Shepherd(
        GitShepherdRepo(env_factory=env_factory),
        GitHubShepherdClient(args.repo, gh_run),
        shepherd_runner,
        trust,
    )
    verifier = ManualStepVerifier(manual_step_gh, build_verifier_runner(agy_exec, chains), trust)
    workspace = GitCloneWorkspace(args.cwd, env_factory=env_factory)
    return dispatch(
        source, runner, trust, args.cwd, args.log_dir,
        max_workers=args.max_workers, workspace=workspace,
        poll_interval_s=args.poll_interval, pickup_window_s=args.pickup_window,
        shepherd=shepherd, pr_source=source,
        manual_step_verifier=verifier, manual_step_source=source,
    )


if __name__ == "__main__":
    sys.exit(main())
