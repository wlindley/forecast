from __future__ import annotations

import json
import subprocess
from typing import Callable, Mapping

from issue_agent.boundaries import AgentRunner, EnvFactory, RunResult, SubprocessExec

Exec = SubprocessExec

_KILL_GRACE_S = 30

__all__ = [
    "AgentRunner", "AgyRunner", "EnvFactory", "Exec", "RunResult",
    "SubprocessExec", "make_subprocess_exec", "subprocess_exec",
]


def subprocess_exec(
    argv: list[str],
    cwd: str,
    timeout: float,
    *,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(argv, cwd=cwd, timeout=timeout, env=env, capture_output=True, text=True)


def make_subprocess_exec(
    env_factory: EnvFactory,
    *,
    run: Callable[..., subprocess.CompletedProcess] = subprocess_exec,
) -> Exec:
    def _exec(argv: list[str], cwd: str, timeout: float) -> subprocess.CompletedProcess:
        return run(argv, cwd, timeout, env=env_factory())
    return _exec


class AgyRunner:
    def __init__(self, exec_: Exec = subprocess_exec, timeout_s: int = 45 * 60):
        self._exec, self._timeout_s = exec_, timeout_s

    def _argv(self, prompt: str, model: str | None) -> list[str]:
        argv = ["agy", "-p", prompt, "--output-format", "json",
                "--dangerously-skip-permissions", "--print-timeout", f"{self._timeout_s}s"]
        return argv + (["--model", model] if model else [])

    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
        try:
            done = self._exec(self._argv(prompt, model), cwd, self._timeout_s + _KILL_GRACE_S)
        except subprocess.TimeoutExpired:
            return RunResult(False, "timed out")
        except FileNotFoundError:
            return RunResult(False, "agy not found")
        return _parse(done)


def _parse(done: subprocess.CompletedProcess) -> RunResult:
    output = f"{done.stdout}\n{done.stderr}"
    try:
        env = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return RunResult(False, f"exit {done.returncode}, no JSON envelope", {}, output)
    ok = done.returncode == 0 and env.get("status") == "SUCCESS"
    error = "" if ok else env.get("error") or f"exit {done.returncode}, status {env.get('status')}"
    return RunResult(ok, error, env.get("usage") or {}, output)
