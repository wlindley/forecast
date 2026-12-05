"""Orchestrator + CLI: handle every pending owner thread sequentially.

User docs:
    python3 -m issue_agent.dispatch [--repo OWNER/REPO] [--owner LOGIN]
        [--agent-login BOT ...] [--app-config PATH] [--key-path PATH]
        [--models PATH] [--log-dir DIR] [--cwd DIR]
    Fetches pending threads oldest-first, acknowledges their unanswered owner
    entries with an `eyes` reaction, runs one agent session per thread
    through the model fallback chain, writes full raw output to private JSON
    files in `--log-dir`, and prints a public-safe summary to stdout. Exits 0
    iff every pending thread succeeded (or none were pending).

Maintainer docs:
    Design §3.3, §5.3, §5.4, §13: public Actions logs on a public repo must
    never contain raw `agy` stdout/stderr, so `dispatch` splits output into
    private JSON run files (shipped to Cloud Logging by the Ops Agent) and
    short public summary lines. Every pending thread is acknowledged upfront
    (best-effort, so a failed reaction never blocks replying) before the
    slower agent runs begin. A failing thread never stops later threads.
    When `--app-config` is supplied, a 1-hour GitHub App installation token
    is minted into `GH_TOKEN` before polling or running `agy`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol, TextIO

from issue_agent.agy_runner import AgentRunner, AgyRunner, RunResult
from issue_agent.app_token import DEFAULT_KEY_PATH, AppConfig, installation_token
from issue_agent.github_source import GitHubSource
from issue_agent.model_policy import FallbackRunner, ModelChains
from issue_agent.prompt import worker_prompt
from issue_agent.thread import Thread, Trust

DEFAULT_MODELS = Path(__file__).with_name("models.json")
DEFAULT_LOG_DIR = Path.home() / "logs" / "agent-runs"


class ThreadSource(Protocol):
    def pending(self) -> list[Thread]: ...
    def acknowledge(self, thread: Thread) -> None: ...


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


def _acknowledge(source: ThreadSource, thread: Thread, out: TextIO) -> None:
    try:
        source.acknowledge(thread)
    except Exception as exc:
        # Best-effort and public-safe: log only the exception type, never raw stderr.
        print(f"dispatch: warn: acknowledge {thread.kind.value} #{thread.number} "
              f"failed ({type(exc).__name__})", file=out)


def dispatch(
    source: ThreadSource,
    runner: AgentRunner,
    trust: Trust,
    cwd: str,
    log_dir: Path,
    *,
    out: TextIO = sys.stdout,
    mono: Callable[[], float] = time.monotonic,
    utc_now: Callable[[], datetime] = _utc_now,
) -> int:
    threads = source.pending()
    if not threads:
        print("dispatch: 0 pending threads", file=out)
        return 0
    for thread in threads:
        _acknowledge(source, thread, out)
    failed = False
    for thread in threads:
        start = mono()
        result = runner.run(worker_prompt(thread, trust), cwd)
        duration = mono() - start
        _write_log(log_dir, utc_now(), thread, result, duration)
        print(_summary_line(thread, result, duration), file=out)
        failed = failed or not result.ok
    return 1 if failed else 0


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
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.app_config is not None:
        cfg = AppConfig.parse(args.app_config.read_text(), key_path=args.key_path)
        os.environ["GH_TOKEN"] = installation_token(cfg)
    chains = ModelChains.parse(args.models.read_text())
    trust = Trust(args.owner, args.agent_logins)
    source = GitHubSource(args.repo, args.owner, agent_logins=args.agent_logins)
    runner = FallbackRunner(AgyRunner(), chains.heavy)
    return dispatch(source, runner, trust, args.cwd, args.log_dir)


if __name__ == "__main__":
    sys.exit(main())
