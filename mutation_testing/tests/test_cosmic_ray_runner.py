"""Boundary tests for `mutation_testing.boundaries.{runner,cosmic_ray}`."""
from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from mutation_testing.boundaries import (
    CosmicRayMutationRunner,
    ModuleMutationRequest,
    MutationRunnerError,
    parse_cosmic_ray_dump,
    render_cosmic_ray_toml,
)


def _dump_line(line: int, op: str, test_out: str, worker_out: str = "normal", diff: str = "") -> str:
    item = {"mutations": [{"module_path": "a.py", "operator_name": op, "start_pos": [line, 0]}]}
    res = {"worker_outcome": worker_out, "test_outcome": test_out, "diff": diff}
    return json.dumps([item, res])


class CosmicRayRunnerTest(unittest.TestCase):
    def test_render_toml_and_parse_dump_counts_caps_and_sorts_survivors(self) -> None:
        req = ModuleMutationRequest(Path("."), "tools/issue_agent/worker.py", "tools", "tools/issue_agent/tests", (".", "tools"), 15.0, 120.0)
        toml = render_cosmic_ray_toml(req, python_bin="/usr/bin/python3")
        self.assertIn('module-path = "tools/issue_agent/worker.py"', toml)
        self.assertIn("--ignore-glob=*test_typecheck.py", toml)
        self.assertIn("tools/issue_agent/tests", toml)

        lines = [
            _dump_line(10, "core/Add", "killed"),
            _dump_line(20, "core/Sub", "killed", worker_out="timeout"),
            _dump_line(30, "core/Incomp", "incompetent"),
            json.dumps([{"mutations": []}, None]),
        ]
        for idx in range(12):
            diff = f"--- a\n+++ b\n- x > {idx}\n+ x >= {idx}\n"
            lines.append(_dump_line(50 - idx, f"core/Op{idx}", "survived", diff=diff))
        outcome = parse_cosmic_ray_dump("\n".join(lines))
        self.assertEqual((outcome.killed, outcome.survived, outcome.timeout, outcome.incompetent), (1, 12, 1, 1))
        self.assertEqual(len(outcome.survivors), 10)
        self.assertEqual(outcome.survivors[0].line, 39)
        self.assertIn("- x > 11 | + x >= 11", outcome.survivors[0].summary)

    def test_runner_version_execution_isolation_and_timeout_budget(self) -> None:
        seen_cmds: list[tuple[str, ...]] = []
        seen_envs: list[dict[str, str]] = []
        seen_cwds: list[Path] = []
        dump_out = "\n".join([
            _dump_line(12, "core/ReplaceGtWithGtE", "survived", diff="- a > b\n+ a >= b"),
            _dump_line(18, "core/Add", "killed"),
        ])

        def fake_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            argv = tuple(cmd)
            seen_cmds.append(argv)
            if "env" in kwargs:
                seen_envs.append(dict(kwargs["env"]))
            if "cwd" in kwargs:
                seen_cwds.append(Path(kwargs["cwd"]))
            if argv[1] == "--version":
                return subprocess.CompletedProcess(argv, 0, "cosmic-ray 8.3.9\n", "")
            if argv[1] == "dump":
                return subprocess.CompletedProcess(argv, 0, dump_out, "")
            return subprocess.CompletedProcess(argv, 0, "", "")

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            (repo / "pkg").mkdir(parents=True)
            (repo / "pkg/mod.py").write_text("x = 1\n", encoding="utf-8")
            (repo / ".git").mkdir()
            (repo / ".git/HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

            runner = CosmicRayMutationRunner(run_cmd=fake_run)
            info = runner.tool_info()
            self.assertEqual(info.version_key, "cosmic-ray:8.3.9")
            self.assertEqual(runner.tool_info(), info)  # cached
            req = ModuleMutationRequest(repo, "pkg/mod.py", "pkg", "pkg/tests", (".", "tools"), 15.0, 60.0)
            outcome = runner.run_module(req)
            self.assertFalse(outcome.timed_out_budget)
            self.assertEqual((outcome.killed, outcome.survived), (1, 1))
            self.assertEqual([c[1] for c in seen_cmds], ["--version", "init", "exec", "dump"])
            self.assertNotEqual(seen_cwds[0].resolve(), repo.resolve())
            self.assertFalse(seen_cwds[0].exists())  # temp workspace cleaned up
            self.assertEqual(seen_envs[0]["STATUS_PAGE_SKIP_CODE_QUALITY_TESTS"], "1")

            def timeout_run(cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
                if cmd[1] == "exec":
                    raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
                return subprocess.CompletedProcess(cmd, 0, "8.3.9", "")

            timed_out = CosmicRayMutationRunner(run_cmd=timeout_run).run_module(req)
            self.assertTrue(timed_out.timed_out_budget)

    def test_runner_raises_clear_error_on_missing_tool_or_failure(self) -> None:
        def missing_run(_cmd: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError("no such binary")

        with self.assertRaises(MutationRunnerError):
            CosmicRayMutationRunner(run_cmd=missing_run).tool_info()

        with self.assertRaises(MutationRunnerError):
            parse_cosmic_ray_dump('{"not": "a pair"}\n')


if __name__ == "__main__":
    unittest.main()
