"""Boundary tests for `mutation_testing.scheduler`."""
from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from mutation_testing.models import DiscoveredTarget, ModuleMutationRecord
from mutation_testing.scheduler import plan_rotation

_NOW = datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc)
_SHA = "a" * 40
_M1, _M2 = "1" * 64, "2" * 64
_T1, _T2 = "3" * 64, "4" * 64
_TOOL = "cosmic-ray:8.3.9"


def _target(path: str, *, sloc: int = 50, m_sha: str = _M1, t_sha: str = _T1) -> DiscoveredTarget:
    return DiscoveredTarget(path, "status_page", sloc, "status_page/tests", (".",), m_sha, t_sha)


def _record(path: str, days_ago: float, *, m_sha: str = _M1, t_sha: str = _T1, tool: str = _TOOL) -> ModuleMutationRecord:
    return ModuleMutationRecord(
        path, "status_page", _SHA, _NOW - timedelta(days=days_ago), m_sha, t_sha, tool, 8, 2, 0, (),
    )


class SchedulerTest(unittest.TestCase):
    def test_prioritizes_unmeasured_then_changed_then_stale_and_skips_fresh(self) -> None:
        targets = (
            _target("a_fresh.py"), _target("b_unmeasured_cold.py"), _target("c_unmeasured_hot.py"),
            _target("d_code_changed.py", m_sha=_M2), _target("e_tests_changed.py", t_sha=_T2),
            _target("f_tool_changed.py"), _target("g_stale_cold_old.py"), _target("h_stale_hot.py"),
        )
        existing = {
            "a_fresh.py": _record("a_fresh.py", 13.9), "d_code_changed.py": _record("d_code_changed.py", 2.0, m_sha=_M1),
            "e_tests_changed.py": _record("e_tests_changed.py", 5.0, t_sha=_T1),
            "f_tool_changed.py": _record("f_tool_changed.py", 1.0, tool="cosmic-ray:8.3.8"),
            "g_stale_cold_old.py": _record("g_stale_cold_old.py", 100.0), "h_stale_hot.py": _record("h_stale_hot.py", 20.0),
        }
        ranks = {
            "a_fresh.py": 0.9, "b_unmeasured_cold.py": 0.1, "c_unmeasured_hot.py": 0.8,
            "d_code_changed.py": 0.7, "e_tests_changed.py": 0.4, "f_tool_changed.py": 0.9,
            "g_stale_cold_old.py": 0.0, "h_stale_hot.py": 0.9,
        }
        plan = plan_rotation(targets, existing, ranks, _NOW, tool_version=_TOOL, stale_days=14)
        self.assertEqual([s.target.path for s in plan.skipped], ["a_fresh.py"])
        self.assertEqual(
            [(d.target.path, d.tier, d.reason) for d in plan.due],
            [
                ("c_unmeasured_hot.py", 0, "unmeasured"), ("b_unmeasured_cold.py", 0, "unmeasured"),
                ("f_tool_changed.py", 1, "tool_changed"), ("d_code_changed.py", 1, "code_changed"),
                ("e_tests_changed.py", 1, "tests_changed"), ("h_stale_hot.py", 2, "stale"),
                ("g_stale_cold_old.py", 2, "stale"),
            ],
        )

    def test_force_and_stale_boundary_override_fresh_skip(self) -> None:
        t = _target("x.py")
        at_boundary = {"x.py": _record("x.py", days_ago=14.0)}
        plan_stale = plan_rotation((t,), at_boundary, {"x.py": 0.0}, _NOW, tool_version=_TOOL, stale_days=14)
        self.assertEqual(len(plan_stale.due), 1)
        self.assertEqual(plan_stale.due[0].reason, "stale")
        self.assertGreater(plan_stale.due[0].priority_score, 0.0)

        fresh = {"x.py": _record("x.py", days_ago=1.0)}
        plan_forced = plan_rotation((t,), fresh, {"x.py": 0.5}, _NOW, tool_version=_TOOL, stale_days=14, force=True)
        self.assertEqual(plan_forced.skipped, ())
        self.assertEqual(plan_forced.due[0].reason, "forced")
        self.assertEqual(plan_forced.to_dict()["dueCount"], 1)


if __name__ == "__main__":
    unittest.main()
