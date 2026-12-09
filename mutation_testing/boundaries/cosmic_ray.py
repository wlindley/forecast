"""Cosmic Ray + pytest subprocess adapter implementing `MutationRunner`.

User docs:
    Use `CosmicRayMutationRunner()` in nightly workflows (requires `cosmic-ray`
    and `pytest` installed in the active Python environment).

Maintainer docs:
    Depends on `forecast_common.{subprocess_util,validation}`,
    `mutation_testing.models`, and `mutation_testing.boundaries.runner`.
    Runs every module in an isolated temporary copy of the repository so
    timeouts or crashes never leave mutated files in the caller's checkout.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from forecast_common.subprocess_util import RunCommand, format_process_error
from forecast_common.validation import require_non_empty_str

from mutation_testing.boundaries.runner import (
    ModuleMutationOutcome,
    ModuleMutationRequest,
    MutationRunner,
    MutationRunnerError,
    MutationToolInfo,
)
from mutation_testing.models import MAX_SURVIVORS_PER_MODULE, SurvivingMutant

_VERSION_RE = re.compile(r"(\d+\.\d+(?:\.\d+)*)")
_COPY_IGNORE = shutil.ignore_patterns(
    ".git", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", "venv", "env", "build", "dist", ".coverage*",
)
_PYTEST_IGNORES: tuple[str, ...] = ("*test_typecheck.py", "*test_conformance.py", "*test_site.py")
_MAX_DIFF_SUMMARY_LEN = 140


def _summarize_diff(raw_diff: object, fallback: str) -> str:
    lines = raw_diff if isinstance(raw_diff, list) else str(raw_diff or "").splitlines()
    removed = [ln.strip() for ln in lines if isinstance(ln, str) and ln.startswith("-") and not ln.startswith("---")]
    added = [ln.strip() for ln in lines if isinstance(ln, str) and ln.startswith("+") and not ln.startswith("+++")]
    parts = [p for p in (removed[0] if removed else "", added[0] if added else "") if p]
    text = " | ".join(parts) if parts else fallback
    return text[:_MAX_DIFF_SUMMARY_LEN].strip() or fallback


def _extract_survivor(work_item: Mapping[str, Any], work_result: Mapping[str, Any]) -> SurvivingMutant:
    mutations = work_item.get("mutations")
    first = mutations[0] if isinstance(mutations, list) and mutations and isinstance(mutations[0], Mapping) else {}
    start_pos = first.get("start_pos")
    raw_line = start_pos[0] if isinstance(start_pos, list) and start_pos else 1
    line = raw_line if isinstance(raw_line, int) and not isinstance(raw_line, bool) and raw_line >= 1 else 1
    operator = str(first.get("operator_name") or "unknown").strip() or "unknown"
    return SurvivingMutant(line=line, operator=operator, summary=_summarize_diff(work_result.get("diff"), operator))


def parse_cosmic_ray_dump(ndjson_text: str) -> ModuleMutationOutcome:
    """Parse `cosmic-ray dump` NDJSON output into counts and capped surviving mutants."""
    killed = survived = timeout = incompetent = 0
    survivors: list[SurvivingMutant] = []
    for raw_line in ndjson_text.splitlines():
        if not raw_line.strip():
            continue
        pair = json.loads(raw_line)
        if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], Mapping):
            raise MutationRunnerError(f"Malformed cosmic-ray dump entry: {raw_line[:120]}")
        work_item, work_result = pair[0], pair[1]
        if not isinstance(work_result, Mapping):
            continue
        w_out = str(work_result.get("worker_outcome") or "").lower()
        t_out = str(work_result.get("test_outcome") or "").lower()
        if w_out == "timeout" or t_out == "timeout":
            timeout += 1
        elif t_out == "killed":
            killed += 1
        elif t_out == "survived":
            survived += 1
            survivors.append(_extract_survivor(work_item, work_result))
        else:
            incompetent += 1
    survivors.sort(key=lambda s: (s.line, s.operator, s.summary))
    return ModuleMutationOutcome(killed, survived, timeout, incompetent, tuple(survivors[:MAX_SURVIVORS_PER_MODULE]))


def render_cosmic_ray_toml(request: ModuleMutationRequest, python_bin: str = sys.executable) -> str:
    """Build a per-module Cosmic Ray TOML config running pytest on the owning suite."""
    ignores = " ".join(f"--ignore-glob={pat}" for pat in _PYTEST_IGNORES)
    test_cmd = f"{shlex.quote(python_bin)} -m pytest -q -x --no-header --tb=no {shlex.quote(request.test_suite_dir)} {ignores}"
    return (
        "[cosmic-ray]\n"
        f"module-path = {json.dumps(request.module_path)}\n"
        f"timeout = {request.per_mutant_timeout_seconds:.2f}\n"
        "excluded-modules = []\n"
        f"test-command = {json.dumps(test_cmd)}\n\n"
        "[cosmic-ray.distributor]\n"
        'name = "local"\n'
    )


def _build_env(work_repo: Path, pythonpath_entries: tuple[str, ...]) -> dict[str, str]:
    env = dict(os.environ)
    entries = [str((work_repo / entry).resolve()) for entry in pythonpath_entries]
    if env.get("PYTHONPATH"):
        entries.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(entries)
    env["STATUS_PAGE_SKIP_CODE_QUALITY_TESTS"] = "1"
    return env


class CosmicRayMutationRunner(MutationRunner):
    """Subprocess adapter executing `cosmic-ray` in an isolated temporary workspace."""

    def __init__(
        self, *, cosmic_ray_bin: str = "cosmic-ray", python_bin: str = sys.executable,
        run_cmd: RunCommand = subprocess.run,
    ) -> None:
        self._cosmic_ray_bin = require_non_empty_str(cosmic_ray_bin, "cosmic_ray_bin", trimmed=True)
        self._python_bin = require_non_empty_str(python_bin, "python_bin", trimmed=True)
        self._run_cmd = run_cmd
        self._cached_info: MutationToolInfo | None = None

    def tool_info(self) -> MutationToolInfo:
        if self._cached_info is not None:
            return self._cached_info
        try:
            proc = self._run_cmd((self._cosmic_ray_bin, "--version"), capture_output=True, text=True, check=False)
        except OSError as exc:
            raise MutationRunnerError(f"Unable to execute {self._cosmic_ray_bin!r}: {exc}") from exc
        if proc.returncode != 0:
            raise MutationRunnerError(f"cosmic-ray --version failed: {format_process_error(proc)}")
        match = _VERSION_RE.search((proc.stdout or "") + " " + (proc.stderr or ""))
        if not match:
            raise MutationRunnerError(f"Unable to parse cosmic-ray version from output: {proc.stdout!r}")
        self._cached_info = MutationToolInfo("cosmic-ray", match.group(1))
        return self._cached_info

    def _exec_step(
        self, argv: tuple[str, ...], *, cwd: Path, env: Mapping[str, str], timeout: float, label: str
    ) -> subprocess.CompletedProcess[str]:
        proc = self._run_cmd(argv, cwd=cwd, env=dict(env), capture_output=True, text=True, check=False, timeout=timeout)
        if proc.returncode != 0:
            raise MutationRunnerError(f"{label} failed: {format_process_error(proc)}")
        return proc

    def run_module(self, request: ModuleMutationRequest) -> ModuleMutationOutcome:
        with tempfile.TemporaryDirectory(prefix="forecast-mut-") as tmp:
            work_repo = Path(tmp) / "repo"
            shutil.copytree(request.repo_dir.resolve(), work_repo, ignore=_COPY_IGNORE)
            cfg_path, session_path = Path(tmp) / "cosmic-ray.toml", Path(tmp) / "session.sqlite"
            cfg_path.write_text(render_cosmic_ray_toml(request, self._python_bin), encoding="utf-8")
            env = _build_env(work_repo, request.pythonpath_entries)
            try:
                self._exec_step((self._cosmic_ray_bin, "init", str(cfg_path), str(session_path)), cwd=work_repo, env=env, timeout=request.module_timeout_seconds, label="cosmic-ray init")
                self._exec_step((self._cosmic_ray_bin, "exec", str(cfg_path), str(session_path)), cwd=work_repo, env=env, timeout=request.module_timeout_seconds, label="cosmic-ray exec")
            except subprocess.TimeoutExpired:
                return ModuleMutationOutcome(0, 0, 0, 0, (), timed_out_budget=True)
            dump = self._exec_step((self._cosmic_ray_bin, "dump", str(session_path)), cwd=work_repo, env=env, timeout=30.0, label="cosmic-ray dump")
            return parse_cosmic_ray_dump(dump.stdout or "")
