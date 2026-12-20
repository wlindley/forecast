from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone

from issue_agent.boundaries import MergeOutcomeKind, ResolvedTreeState, RunResult
from issue_agent.conflict_check import MergeSnapshot, parse_diff3
from issue_agent.shepherd import Shepherd, ShepherdAction
from issue_agent.shepherd_policy import (
    ESCALATION_MARKER_PREFIX,
    CheckStatus,
    PullRequestState,
    ReviewDecision,
    ReviewState,
)
from issue_agent.tests.fakes import (
    FakeShepherdGit,
    FakeShepherdGitHub,
    VerdictFakeRunner,
)
from issue_agent.thread import MARKER, Entry, EntryKind, Kind, Thread, Trust

OWNER = "wlindley"
BOT = "forecast-agent[bot]"
TRUST = Trust(OWNER, {BOT})
OURS = "a" * 40
THEIRS = "b" * 40
MERGED = "d" * 40
M15_L, M15_B, M15_E, M15_R = "<" * 15, "|" * 15, "=" * 15, ">" * 15


def make_pr(
    *,
    check_status: CheckStatus = CheckStatus.PASSED,
    auto_merge_enabled: bool = False,
    failed_check_run_id: int | None = None,
) -> PullRequestState:
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    thread = Thread(Kind.PULL_REQUEST, 42, "Ship feature", "https://example.test/pr/42",
                    (Entry(BOT, f"{MARKER}\nPR body", t0),))
    return PullRequestState(
        thread=thread, head_ref="issue-10-feature", head_oid=OURS, base_ref="main",
        is_draft=False, is_cross_repo=False, auto_merge_enabled=auto_merge_enabled,
        reviews=(ReviewDecision(OWNER, ReviewState.APPROVED, t1, 1),),
        check_status=check_status, failed_check_run_id=failed_check_run_id,
    )


def make_conflict_snapshot() -> MergeSnapshot:
    diff3 = parse_diff3(
        f"top\n{M15_L} ours\nfrom m import a, b, c\n{M15_B} base\nfrom m import a, b\n"
        f"{M15_E}\nfrom m import a, b, d\n{M15_R} theirs\n"
    )
    assert diff3 is not None
    return MergeSnapshot(
        ours_sha=OURS, theirs_sha=THEIRS, base_sha="c" * 40,
        clean_blobs={"clean.py": ("100644", "1" * 40)},
        conflicted_paths=frozenset({"app.py"}),
        structural_conflicts=(),
        diff3_files={"app.py": diff3},
        conflicted_modes={"app.py": "100644"},
    )


def make_resolved_state(content: bytes, *, extra_blobs: dict[str, tuple[str, str]] | None = None) -> ResolvedTreeState:
    blobs = {"clean.py": ("100644", "1" * 40), "app.py": ("100644", "2" * 40), **(extra_blobs or {})}
    return ResolvedTreeState(MERGED, (OURS, THEIRS), blobs, {"app.py": content}, (), ())


class ShepherdFastPathTest(unittest.TestCase):
    def test_up_to_date_passed_merges_directly_without_llm(self) -> None:
        git, gh, runner = FakeShepherdGit(), FakeShepherdGitHub(), VerdictFakeRunner()
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(check_status=CheckStatus.PASSED), "/w", THEIRS)
        self.assertEqual(res.action, ShepherdAction.MERGED)
        self.assertEqual(gh.merged, [(42, OURS)])
        self.assertEqual(gh.approved, [])
        self.assertEqual(runner.calls, [])

    def test_up_to_date_pending_arms_or_noops(self) -> None:
        git, gh, runner = FakeShepherdGit(), FakeShepherdGitHub(), VerdictFakeRunner()
        res1 = Shepherd(git, gh, runner, TRUST).run(make_pr(check_status=CheckStatus.PENDING), "/w", THEIRS)
        self.assertEqual(res1.action, ShepherdAction.ARMED_AUTO_MERGE)
        self.assertEqual(gh.auto_enabled, [(42, OURS)])

        gh2 = FakeShepherdGitHub()
        res2 = Shepherd(git, gh2, runner, TRUST).run(
            make_pr(check_status=CheckStatus.PENDING, auto_merge_enabled=True), "/w", THEIRS
        )
        self.assertEqual(res2.action, ShepherdAction.NOOP)
        self.assertEqual(gh2.auto_enabled, [])

    def test_behind_clean_merge_pushes_and_arms_without_llm(self) -> None:
        git = FakeShepherdGit(up_to_date=False, merge_outcome=MergeOutcomeKind.CLEAN)
        gh, runner = FakeShepherdGitHub(), VerdictFakeRunner()
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.UPDATED_CLEAN))
        self.assertEqual(git.pushed, ["issue-10-feature"])
        self.assertEqual(gh.auto_enabled, [(42, MERGED)])
        self.assertEqual(runner.calls, [])

    def test_behind_clean_skips_redundant_enable_auto_merge_when_already_armed(self) -> None:
        git = FakeShepherdGit(up_to_date=False, merge_outcome=MergeOutcomeKind.CLEAN)
        gh, runner = FakeShepherdGitHub(), VerdictFakeRunner()
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(auto_merge_enabled=True), "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.UPDATED_CLEAN))
        self.assertEqual(git.pushed, ["issue-10-feature"])
        self.assertEqual(gh.auto_enabled, [])

    def test_missing_branch_or_stale_merge_race_returns_stale_head(self) -> None:
        runner = VerdictFakeRunner()
        res_missing = Shepherd(FakeShepherdGit(missing_branch=True), FakeShepherdGitHub(), runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res_missing.ok, res_missing.action), (True, ShepherdAction.STALE_HEAD))

        res_merge = Shepherd(FakeShepherdGit(), FakeShepherdGitHub(stale_merge=True), runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res_merge.ok, res_merge.action), (True, ShepherdAction.STALE_HEAD))

        res_enable = Shepherd(
            FakeShepherdGit(up_to_date=False, merge_outcome=MergeOutcomeKind.CLEAN),
            FakeShepherdGitHub(stale_enable=True),
            runner,
            TRUST,
        ).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res_enable.ok, res_enable.action), (True, ShepherdAction.STALE_HEAD))

    def test_stale_head_skips_and_workflow_pr_escalates_immediately(self) -> None:
        git_stale = FakeShepherdGit(head_oid="f" * 40)
        gh, runner = FakeShepherdGitHub(), VerdictFakeRunner()
        res = Shepherd(git_stale, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual(res.action, ShepherdAction.STALE_HEAD)
        self.assertEqual(gh.events, [])

        git_wf = FakeShepherdGit(changed=(".github/workflows/ci.yml",))
        res_wf = Shepherd(git_wf, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual(res_wf.action, ShepherdAction.ESCALATED)
        self.assertEqual(gh.auto_disabled, [42])
        self.assertIn(ESCALATION_MARKER_PREFIX, gh.comments[0][1])
        self.assertIn("Manual merge is required for this PR.", gh.comments[0][1])
        self.assertNotIn("manual-step issue", gh.comments[0][1])
        self.assertEqual(runner.calls, [])


class ShepherdConflictAndCiTest(unittest.TestCase):
    def test_trivial_conflict_both_agree_disarms_pushes_and_rearms(self) -> None:
        git = FakeShepherdGit(
            up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT,
            snapshot=make_conflict_snapshot(),
            resolved_state=make_resolved_state(b"top\nfrom m import a, b, c, d\n"),
        )
        gh = FakeShepherdGitHub()
        runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "trivial", "summary": "Merged imports."}))
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.RESOLVED_TRIVIAL))
        self.assertEqual(gh.auto_disabled, [42])
        self.assertEqual(git.pushed, ["issue-10-feature"])
        self.assertEqual(gh.auto_enabled, [(42, MERGED)])
        self.assertEqual(gh.comments, [])

    def test_deterministic_trivial_but_agent_significant_fails_closed(self) -> None:
        git = FakeShepherdGit(
            up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT,
            snapshot=make_conflict_snapshot(),
            resolved_state=make_resolved_state(b"top\nfrom m import a, b, c, d\n"),
        )
        gh = FakeShepherdGitHub()
        runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "significant", "summary": "Subtle semantic issue."}))
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.ESCALATED))
        self.assertEqual(gh.auto_disabled, [42, 42])
        self.assertEqual(git.pushed, ["issue-10-feature"])
        self.assertEqual(gh.auto_enabled, [])
        self.assertIn("Subtle semantic issue.", gh.comments[0][1])

    def test_significant_conflict_or_disarm_failure_protects_auto_merge(self) -> None:
        git = FakeShepherdGit(
            up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT,
            snapshot=make_conflict_snapshot(),
            resolved_state=make_resolved_state(b"top\nfrom m import a, b, c, d\n", extra_blobs={"clean.py": ("100644", "9" * 40)}),
        )
        gh = FakeShepherdGitHub()
        runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "trivial", "summary": "Also updated clean.py"}))
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.ESCALATED))
        self.assertEqual(gh.auto_enabled, [])
        self.assertIn("modified non-conflicted files: clean.py", gh.comments[0][1])

        git2 = FakeShepherdGit(
            up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT,
            snapshot=make_conflict_snapshot(),
            resolved_state=make_resolved_state(b"top\nfrom m import a, b, c, d\n", extra_blobs={"clean.py": ("100644", "9" * 40)}),
        )
        gh2 = FakeShepherdGitHub(fail_disable_on=frozenset({2}))
        res2 = Shepherd(git2, gh2, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res2.ok, res2.action), (False, ShepherdAction.FAILED))
        self.assertEqual(git2.pushed, [])

    def test_failed_agent_or_leftover_markers_aborts_without_pushing(self) -> None:
        git = FakeShepherdGit(
            up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT,
            snapshot=make_conflict_snapshot(),
            resolved_state=make_resolved_state(b"<<<<<<< HEAD\na\n=======\nb\n>>>>>>> main\n"),
        )
        gh = FakeShepherdGitHub()
        runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "trivial", "summary": "done"}))
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.ESCALATED))
        self.assertEqual(git.pushed, [])
        self.assertEqual(git.aborted, 1)
        self.assertIn("leftover conflict markers", gh.comments[0][1])

    def test_ci_failure_disarms_fixes_pushes_and_always_escalates(self) -> None:
        git = FakeShepherdGit(up_to_date=True, changed=("app.py",))
        gh = FakeShepherdGitHub(job_log="AssertionError: expected 1 got 2")
        runner = VerdictFakeRunner(
            result=RunResult(True, model="opus"),
            verdict_payload=json.dumps({"verdict": "significant", "summary": "Fixed off-by-one bug."}),
        )
        pr = make_pr(check_status=CheckStatus.FAILED, failed_check_run_id=777)
        res = Shepherd(git, gh, runner, TRUST).run(pr, "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.ESCALATED))
        self.assertEqual(gh.auto_disabled, [42, 42])
        self.assertEqual(git.pushed, ["issue-10-feature"])
        self.assertEqual(gh.auto_enabled, [])
        self.assertIn("AssertionError: expected 1 got 2", runner.calls[0][0])
        self.assertIn("Fixed off-by-one bug.", gh.comments[0][1])

    def test_tier2_mechanical_test_adaptation_rearms_while_red_line_escalates(self) -> None:
        snap = MergeSnapshot(
            ours_sha=OURS, theirs_sha=THEIRS, base_sha="c" * 40,
            clean_blobs={"pkg/tests/test_x.py": ("100644", "1" * 40)},
            conflicted_paths=frozenset({"app.py"}),
            structural_conflicts=(),
            diff3_files={"app.py": make_conflict_snapshot().diff3_files["app.py"]},
            conflicted_modes={"app.py": "100644"},
        )
        before = b"import unittest\nclass T(unittest.TestCase):\n    def test_a(self) -> None:\n        save(ref)\n        self.assertTrue(ok)\n"
        after = b"import unittest\nclass T(unittest.TestCase):\n    def test_a(self) -> None:\n        save((ref,))\n        self.assertTrue(ok)\n"
        state = ResolvedTreeState(
            MERGED,
            (OURS, THEIRS),
            {"pkg/tests/test_x.py": ("100644", "9" * 40), "app.py": ("100644", "2" * 40)},
            {"app.py": b"top\nfrom m import a, b, c, d\n", "pkg/tests/test_x.py": after},
            (),
            (),
            {"pkg/tests/test_x.py": before},
        )
        git = FakeShepherdGit(up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT, snapshot=snap, resolved_state=state)
        gh = FakeShepherdGitHub()
        runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "trivial", "summary": "Merged imports and updated test tuple."}))
        res = Shepherd(git, gh, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res.ok, res.action), (True, ShepherdAction.RESOLVED_TRIVIAL))
        self.assertEqual(gh.auto_enabled, [(42, MERGED)])

        red_diff3 = parse_diff3(f"{M15_L} ours\na\n{M15_B} base\n{M15_E}\nb\n{M15_R} theirs\n")
        assert red_diff3 is not None
        snap_red = MergeSnapshot(
            ours_sha=OURS, theirs_sha=THEIRS, base_sha="c" * 40,
            clean_blobs={}, conflicted_paths=frozenset({"AGENTS.md"}),
            structural_conflicts=(), diff3_files={"AGENTS.md": red_diff3},
            conflicted_modes={"AGENTS.md": "100644"},
        )
        state_red = ResolvedTreeState(MERGED, (OURS, THEIRS), {"AGENTS.md": ("100644", "2" * 40)}, {"AGENTS.md": b"a\nb\n"}, (), ())
        git_red = FakeShepherdGit(up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT, snapshot=snap_red, resolved_state=state_red)
        gh_red = FakeShepherdGitHub()
        res_red = Shepherd(git_red, gh_red, runner, TRUST).run(make_pr(), "/w", THEIRS)
        self.assertEqual((res_red.ok, res_red.action), (True, ShepherdAction.ESCALATED))
        self.assertEqual(gh_red.auto_enabled, [])
        self.assertIn("hard red-line path touched: AGENTS.md", gh_red.comments[0][1])


def make_owner_pr(
    *,
    check_status: CheckStatus = CheckStatus.PASSED,
    auto_merge_enabled: bool = False,
    bot_approved: bool = False,
    failed_check_run_id: int | None = None,
) -> PullRequestState:
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    t2 = datetime(2026, 1, 1, 0, 6, tzinfo=timezone.utc)
    entries = (
        Entry(OWNER, "Manual PR body", t0, kind=EntryKind.ISSUE_BODY),
        Entry(OWNER, "approved", t1, kind=EntryKind.ISSUE_COMMENT, source_id=1),
    )
    reviews = (ReviewDecision(BOT, ReviewState.APPROVED, t2, 9),) if bot_approved else ()
    thread = Thread(Kind.PULL_REQUEST, 42, "Manual fix", "https://example.test/pr/42", entries)
    return PullRequestState(
        thread=thread, head_ref="manual-fix", head_oid=OURS, base_ref="main",
        is_draft=False, is_cross_repo=False, auto_merge_enabled=auto_merge_enabled,
        reviews=reviews, check_status=check_status, failed_check_run_id=failed_check_run_id,
    )


class ShepherdOwnerCountersignTest(unittest.TestCase):
    def test_owner_pr_countersigns_up_to_date_paths_and_skips_duplicate(self) -> None:
        git, runner = FakeShepherdGit(), VerdictFakeRunner()
        gh_pass = FakeShepherdGitHub()
        res_pass = Shepherd(git, gh_pass, runner, TRUST).run(make_owner_pr(), "/w", THEIRS)
        self.assertEqual((res_pass.ok, res_pass.action), (True, ShepherdAction.MERGED))
        self.assertEqual(gh_pass.events, ["approve:42", "merge:42"])
        self.assertIn(MARKER, gh_pass.approved[0][1])

        gh_pend = FakeShepherdGitHub()
        res_pend = Shepherd(git, gh_pend, runner, TRUST).run(make_owner_pr(check_status=CheckStatus.PENDING), "/w", THEIRS)
        self.assertEqual(res_pend.action, ShepherdAction.ARMED_AUTO_MERGE)
        self.assertEqual(gh_pend.events, ["approve:42", "enable:42"])

        gh_auto = FakeShepherdGitHub()
        res_auto = Shepherd(git, gh_auto, runner, TRUST).run(
            make_owner_pr(check_status=CheckStatus.PENDING, auto_merge_enabled=True), "/w", THEIRS,
        )
        self.assertEqual(res_auto.action, ShepherdAction.ARMED_AUTO_MERGE)
        self.assertEqual(gh_auto.events, ["approve:42"])

        gh_noop = FakeShepherdGitHub()
        res_noop = Shepherd(git, gh_noop, runner, TRUST).run(
            make_owner_pr(check_status=CheckStatus.PENDING, auto_merge_enabled=True, bot_approved=True), "/w", THEIRS,
        )
        self.assertEqual(res_noop.action, ShepherdAction.NOOP)
        self.assertEqual(gh_noop.events, [])

        gh_dup = FakeShepherdGitHub()
        res_dup = Shepherd(git, gh_dup, runner, TRUST).run(make_owner_pr(bot_approved=True), "/w", THEIRS)
        self.assertEqual(res_dup.action, ShepherdAction.MERGED)
        self.assertEqual(gh_dup.events, ["merge:42"])

    def test_owner_pr_countersigns_behind_clean_and_trivial_conflict(self) -> None:
        git_clean = FakeShepherdGit(up_to_date=False, merge_outcome=MergeOutcomeKind.CLEAN)
        gh_clean = FakeShepherdGitHub()
        res_clean = Shepherd(git_clean, gh_clean, VerdictFakeRunner(), TRUST).run(make_owner_pr(), "/w", THEIRS)
        self.assertEqual(res_clean.action, ShepherdAction.UPDATED_CLEAN)
        self.assertEqual(gh_clean.events, ["approve:42", "enable:42"])

        git_triv = FakeShepherdGit(
            up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT,
            snapshot=make_conflict_snapshot(),
            resolved_state=make_resolved_state(b"top\nfrom m import a, b, c, d\n"),
        )
        gh_triv = FakeShepherdGitHub()
        triv_runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "trivial", "summary": "ok"}))
        res_triv = Shepherd(git_triv, gh_triv, triv_runner, TRUST).run(make_owner_pr(), "/w", THEIRS)
        self.assertEqual(res_triv.action, ShepherdAction.RESOLVED_TRIVIAL)
        self.assertEqual(gh_triv.events, ["disable:42", "approve:42", "enable:42"])

    def test_owner_pr_never_countersigns_on_escalations(self) -> None:
        triv_runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "trivial", "summary": "ok"}))
        gh_wf = FakeShepherdGitHub()
        res_wf = Shepherd(FakeShepherdGit(changed=(".github/workflows/ci.yml",)), gh_wf, triv_runner, TRUST).run(make_owner_pr(), "/w", THEIRS)
        self.assertEqual(res_wf.action, ShepherdAction.ESCALATED)
        self.assertEqual(gh_wf.approved, [])

        git_sig = FakeShepherdGit(
            up_to_date=False, merge_outcome=MergeOutcomeKind.CONFLICT,
            snapshot=make_conflict_snapshot(),
            resolved_state=make_resolved_state(b"top\nfrom m import a, b, c, d\n"),
        )
        sig_runner = VerdictFakeRunner(verdict_payload=json.dumps({"verdict": "significant", "summary": "big"}))
        gh_sig = FakeShepherdGitHub()
        res_sig = Shepherd(git_sig, gh_sig, sig_runner, TRUST).run(make_owner_pr(), "/w", THEIRS)
        self.assertEqual(res_sig.action, ShepherdAction.ESCALATED)
        self.assertEqual(gh_sig.approved, [])

        gh_ci = FakeShepherdGitHub()
        res_ci = Shepherd(FakeShepherdGit(up_to_date=True, changed=("a.py",)), gh_ci, sig_runner, TRUST).run(
            make_owner_pr(check_status=CheckStatus.FAILED, failed_check_run_id=777), "/w", THEIRS,
        )
        self.assertEqual(res_ci.action, ShepherdAction.ESCALATED)
        self.assertEqual(gh_ci.approved, [])


if __name__ == "__main__":
    unittest.main()
