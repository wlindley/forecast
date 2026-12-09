"""External judge boundary (`JudgeRunner`, `AgyJudgeRunner`, `FallbackJudgeRunner`).

User docs:
    Instantiate `FallbackJudgeRunner(AgyJudgeRunner(), DEFAULT_MODEL_CHAIN)` to
    run structured JSON code reviews through headless `agy` with automatic
    cross-family fallback (`Opus -> Sonnet -> Gemini`) on quota errors.

Maintainer docs:
    Depends on `code_review.models`, `code_review.telemetry`, and stdlib
    `subprocess`/`tempfile`. Runs `agy` inside an empty temp workspace without
    `--dangerously-skip-permissions` and with `--disable-slash-commands`.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from code_review.models import DEFAULT_MODEL_CHAIN
from code_review.telemetry import TokenUsage

_DEFAULT_TIMEOUT_S = 180
_KILL_GRACE_S = 30
_QUOTA_ERROR_MARKERS: tuple[str, ...] = ("quota", "rate limit", "rate_limit")
_QUOTA_OUTPUT_MARKER = "RESOURCE_EXHAUSTED"


class CommandRunner(ABC):
    """Abstract subprocess seam enabling deterministic unit tests without mocks."""

    @abstractmethod
    def run(self, argv: Sequence[str], *, cwd: Path, timeout_s: float) -> subprocess.CompletedProcess[str]: ...


class SubprocessCommandRunner(CommandRunner):
    """Thin production `CommandRunner` delegating to `subprocess.run`."""

    def run(self, argv: Sequence[str], *, cwd: Path, timeout_s: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(list(argv), cwd=cwd, timeout=timeout_s, capture_output=True, text=True, check=False)


@dataclass(frozen=True)
class JudgeResult:
    """Outcome of one structured-JSON LLM judge invocation."""

    ok: bool
    model_id: str
    payload: Mapping[str, Any] | None = None
    usage: TokenUsage = TokenUsage()
    error: str = ""
    raw_output: str = ""


class JudgeRunner(ABC):
    """Abstract boundary for executing one schema-constrained LLM judge prompt."""

    @abstractmethod
    def evaluate(self, prompt: str, json_schema: Mapping[str, Any], *, model: str | None = None) -> JudgeResult: ...


def is_quota_error(result: JudgeResult) -> bool:
    """Return True when `result` failed due to model quota exhaustion."""
    if result.ok:
        return False
    low_err = result.error.lower()
    return any(m in low_err for m in _QUOTA_ERROR_MARKERS) or _QUOTA_OUTPUT_MARKER in result.raw_output


def _extract_usage(raw_usage: Any) -> TokenUsage:
    if not isinstance(raw_usage, Mapping):
        return TokenUsage()
    return TokenUsage(
        input_tokens=max(0, int(raw_usage.get("input_tokens", 0) or 0)),
        output_tokens=max(0, int(raw_usage.get("output_tokens", 0) or 0)),
        cache_read_tokens=max(0, int(raw_usage.get("cache_read_tokens", 0) or 0)),
    )


def _extract_structured_payload(envelope: Mapping[str, Any]) -> Mapping[str, Any] | None:
    structured = envelope.get("structured_output")
    if isinstance(structured, Mapping):
        return dict(structured)
    response = envelope.get("response")
    if isinstance(response, Mapping):
        return dict(response)
    if not isinstance(response, str) or not response.strip():
        return None
    text = response.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:]).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _parse_agy_envelope(done: subprocess.CompletedProcess[str], model_id: str) -> JudgeResult:
    raw_output = f"{done.stdout}\n{done.stderr}"
    lines = [ln for ln in done.stdout.strip().splitlines() if ln.strip()]
    try:
        envelope = json.loads(lines[-1]) if lines else None
    except ValueError:
        envelope = None
    if not isinstance(envelope, Mapping):
        return JudgeResult(False, model_id, None, TokenUsage(), f"exit {done.returncode}, no JSON envelope", raw_output)
    usage = _extract_usage(envelope.get("usage"))
    if done.returncode != 0 or envelope.get("status") != "SUCCESS":
        err = str(envelope.get("error") or f"exit {done.returncode}, status {envelope.get('status')}")
        return JudgeResult(False, model_id, None, usage, err, raw_output)
    payload = _extract_structured_payload(envelope)
    if payload is None:
        return JudgeResult(False, model_id, None, usage, "missing structured JSON payload", raw_output)
    return JudgeResult(True, model_id, payload, usage, "", raw_output)


class AgyJudgeRunner(JudgeRunner):
    """Headless `agy` judge invoking `--output-format json --json-schema` in an isolated dir."""

    def __init__(self, runner: CommandRunner | None = None, *, timeout_s: int = _DEFAULT_TIMEOUT_S) -> None:
        self._runner: CommandRunner = runner or SubprocessCommandRunner()
        self._timeout_s = timeout_s

    def evaluate(self, prompt: str, json_schema: Mapping[str, Any], *, model: str | None = None) -> JudgeResult:
        model_id = model or "default"
        with tempfile.TemporaryDirectory(prefix="code-review-agy-") as tmp:
            tmp_path = Path(tmp)
            schema_file = tmp_path / "schema.json"
            schema_file.write_text(json.dumps(dict(json_schema), sort_keys=True), encoding="utf-8")
            work_dir = tmp_path / "empty"
            work_dir.mkdir()
            argv = [
                "agy", "-p", prompt, "--output-format", "json", "--json-schema", str(schema_file),
                "--disable-slash-commands", "--print-timeout", f"{self._timeout_s}s",
            ]
            if model:
                argv.extend(["--model", model])
            try:
                done = self._runner.run(argv, cwd=work_dir, timeout_s=self._timeout_s + _KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                return JudgeResult(False, model_id, error="timed out")
            except FileNotFoundError:
                return JudgeResult(False, model_id, error="agy not found")
        return _parse_agy_envelope(done, model_id)


class FallbackJudgeRunner(JudgeRunner):
    """`JudgeRunner` decorator trying `model_chain` in order and skipping quota-exhausted models."""

    def __init__(self, inner: JudgeRunner, model_chain: Sequence[str] = DEFAULT_MODEL_CHAIN) -> None:
        if not model_chain:
            raise ValueError("model_chain must be non-empty")
        self._inner = inner
        self._chain = tuple(model_chain)
        self._exhausted: set[str] = set()

    @property
    def primary_model_id(self) -> str:
        return self._chain[0]

    def evaluate(self, prompt: str, json_schema: Mapping[str, Any], *, model: str | None = None) -> JudgeResult:
        candidates = (model,) if model else self._chain
        for candidate in candidates:
            if candidate in self._exhausted:
                continue
            result = replace(self._inner.evaluate(prompt, json_schema, model=candidate), model_id=candidate)
            if result.ok or not is_quota_error(result):
                return result
            self._exhausted.add(candidate)
        return JudgeResult(False, self._chain[-1], error="all models out of quota")
