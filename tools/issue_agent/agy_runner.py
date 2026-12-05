"""External boundary: run the Antigravity CLI (`agy`) headless.

User docs:
    runner = AgyRunner()                     # real subprocess, 45 min cap
    result = runner.run(prompt, cwd, model=None)
    result.ok / result.error / result.usage / result.output
    `model=None` means the account's default model (no `--model` flag).

Maintainer docs:
    `AgentRunner` is the protocol higher layers (smoke, model_policy,
    dispatch) depend on, so they can be tested with a hand-written fake.
    `AgyRunner` itself only depends on an injectable `exec_` callable, the
    sole subprocess seam (`make_subprocess_exec` binds a per-call env factory
    so parallel workers inject fresh tokens without mutating `os.environ`). A run is ok only if agy exits 0 *and* its JSON
    envelope says SUCCESS. Every failure becomes a not-ok `RunResult`
    instead of an exception, so one bad run never aborts a batch.
    `output` keeps raw stdout+stderr: the quota classifier and the private
    log files need it, but it never goes to public job logs.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol

Exec = Callable[[list[str], str, float], subprocess.CompletedProcess]
EnvFactory = Callable[[], Mapping[str, str]]

# Grace on top of agy's own --print-timeout so agy can report its timeout itself.
_KILL_GRACE_S = 30


@dataclass(frozen=True)
class RunResult:
    ok: bool
    error: str = ""
    usage: Mapping = field(default_factory=dict)
    output: str = ""
    model: str | None = None


class AgentRunner(Protocol):
    def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult: ...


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
    """Return an `Exec` injecting a fresh environment mapping on every call."""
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
