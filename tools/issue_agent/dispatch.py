"""Orchestrator + CLI: handle pending owner threads in parallel.

User docs:
    python3 -m issue_agent.dispatch [--repo OWNER/REPO] [--owner LOGIN]
        [--agent-login BOT ...] [--app-config PATH] [--key-path PATH]
        [--models PATH] [--log-dir DIR] [--cwd DIR] [--max-workers N]
    Fetches pending threads oldest-first, acknowledges unanswered owner
    entries with an `eyes` reaction, runs up to `--max-workers` (default 2)
    agent sessions concurrently in isolated local git clones through the
    model fallback chain, writes raw output to private JSON files in
    `--log-dir`, and prints public-safe summary lines to stdout. Exits 0
    iff every dispatched thread succeeded (or none were pending).

Maintainer docs:
    Design §3.3, §5.3, §5.4, §13 & issue #20: public Actions logs must never
    contain raw `agy` stdout/stderr or exception payloads, so `_Dispatcher`
    splits output into private JSON files (one per `<stamp>-<kind>-<num>`)
    and lock-guarded public summary lines. `TokenCache` refreshes the 1-hour
    GitHub App token every 30 min and injects `GH_TOKEN` per subprocess
    without mutating `os.environ`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol, TextIO

from issue_agent.agy_runner import (
    AgentRunner, AgyRunner, RunResult, make_subprocess_exec, subprocess_exec,
)
from issue_agent.app_token import DEFAULT_KEY_PATH, AppConfig, TokenCache
from issue_agent.github_source import GitHubSource, gh, make_gh_runner
from issue_agent.model_policy import FallbackRunner, ModelChains
from issue_agent.prompt import worker_prompt
from issue_agent.thread import Thread, Trust
from issue_agent.workspace import EnvFactory, GitCloneWorkspace, StaticWorkspace, WorkspaceFactory

DEFAULT_MODELS = Path(__file__).with_name("models.json")
DEFAULT_LOG_DIR = Path.home() / "logs" / "agent-runs"
DEFAULT_MAX_WORKERS = 2


class ThreadSource(Protocol):
    def pending(self) -> list[Thread]: ...
    def acknowledge(self, thread: Thread) -> None: ...


@dataclass(frozen=True)
class DispatchConfig:
    max_workers: int = DEFAULT_MAX_WORKERS

    def __post_init__(self) -> None:
        if isinstance(self.max_workers, bool) or not isinstance(self.max_workers, int) or self.max_workers < 1:
            raise ValueError("max_workers must be an integer >= 1")


class _TokenEnv:
    """Builds a subprocess env mapping carrying a freshly cached App token."""

    def __init__(self, cache: TokenCache):
        self._cache = cache

    def __call__(self) -> dict[str, str]:
        return {**os.environ, "GH_TOKEN": self._cache.token()}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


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


class _Dispatcher:
    """Bounded worker pool running pending threads in isolated workspaces."""

    def __init__(
        self,
        source: ThreadSource,
        runner: AgentRunner,
        trust: Trust,
        workspace: WorkspaceFactory,
        log_dir: Path,
        config: DispatchConfig,
        *,
        out: TextIO,
        mono: Callable[[], float],
        utc_now: Callable[[], datetime],
    ):
        self._source, self._runner, self._trust = source, runner, trust
        self._workspace, self._log_dir, self._config = workspace, log_dir, config
        self._out, self._mono, self._utc_now = out, mono, utc_now
        self._out_lock = threading.Lock()

    def _emit(self, line: str) -> None:
        with self._out_lock:
            print(line, file=self._out)

    def _acknowledge(self, thread: Thread) -> None:
        try:
            self._source.acknowledge(thread)
        except Exception as exc:
            # Best-effort and public-safe: log only exception type, never raw stderr.
            self._emit(f"dispatch: warn: acknowledge {thread.kind.value} #{thread.number} "
                       f"failed ({type(exc).__name__})")

    def _run_thread(self, thread: Thread) -> bool:
        start = self._mono()
        try:
            with self._workspace.open(f"{thread.kind.value}-{thread.number}") as work_cwd:
                result = self._runner.run(worker_prompt(thread, self._trust), work_cwd)
        except Exception as exc:
            # Public-safe: never leak exception text (could contain tokens or stderr).
            result = RunResult(False, f"worker error ({type(exc).__name__})")
        duration = self._mono() - start
        _write_log(self._log_dir, self._utc_now(), thread, result, duration)
        self._emit(_summary_line(thread, result, duration))
        return result.ok

    def run(self) -> int:
        threads = self._source.pending()
        if not threads:
            self._emit("dispatch: 0 pending threads")
            return 0
        for thread in threads:
            self._acknowledge(thread)
        with ThreadPoolExecutor(max_workers=self._config.max_workers) as pool:
            futures = [pool.submit(self._run_thread, thread) for thread in threads]
            failed = any(not fut.result() for fut in futures)
        return 1 if failed else 0


def dispatch(
    source: ThreadSource,
    runner: AgentRunner,
    trust: Trust,
    cwd: str,
    log_dir: Path,
    *,
    max_workers: int = DEFAULT_MAX_WORKERS,
    workspace: WorkspaceFactory | None = None,
    out: TextIO = sys.stdout,
    mono: Callable[[], float] = time.monotonic,
    utc_now: Callable[[], datetime] = _utc_now,
) -> int:
    config = DispatchConfig(max_workers)
    factory = workspace if workspace is not None else StaticWorkspace(cwd)
    return _Dispatcher(source, runner, trust, factory, log_dir, config,
                       out=out, mono=mono, utc_now=utc_now).run()


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repo", default="wlindley/forecast")
    p.add_argument("--owner", default="wlindley")
    p.add_argument("--agent-login", action="append", default=[], dest="agent_logins")
    p.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    p.add_argument("--cwd", default=".")
    p.add_argument("--app-config", type=Path, default=None)
    p.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    p.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    return p.parse_args(argv)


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
    workspace = GitCloneWorkspace(args.cwd, env_factory=env_factory)
    return dispatch(
        source, runner, trust, args.cwd, args.log_dir,
        max_workers=args.max_workers,
        workspace=workspace,
    )


if __name__ == "__main__":
    sys.exit(main())
