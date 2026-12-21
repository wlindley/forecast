import io
import json
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path

from issue_agent.agy_runner import RunResult
from issue_agent.dispatch import (
    OfflineEnv,
    _parse_args,
    _shepherd_fingerprint,
    dispatch,
)
from issue_agent.manual_step_policy import MANUAL_STEP_LABEL, MANUAL_STEP_MARKER, ClosedManualStepIssue
from issue_agent.manual_step_verifier import ManualStepVerifier
from issue_agent.shepherd import Shepherd
from issue_agent.shepherd_policy import (
    CheckStatus,
    PullRequestState,
    ReviewDecision,
    ReviewState,
    format_escalation_comment,
)
from issue_agent.tests.fakes import (
    FakeClock,
    FakeManualStepGitHub,
    FakeManualStepSource,
    FakeShepherdGit,
    FakeShepherdGitHub,
    FakeShepherdPRSource,
    FakeSource,
    FakeWorkspace,
    SequenceFakeRunner as FakeRunner,
    SlowFakeRunner,
    VerdictFakeRunner,
)
from issue_agent.thread import MARKER, Entry, EntryKind, Kind, Thread, Trust

OWNER = "wlindley"
TRUST = Trust(OWNER, {"forecast-agent[bot]"})


def make_thread(number: int, body: str = "do it", extra: tuple[Entry, ...] = ()) -> Thread:
    e = Entry(OWNER, body, datetime(2026, 1, 1, 0, number, tzinfo=timezone.utc))
    return Thread(Kind.ISSUE, number, f"Issue {number}", f"https://example.test/{number}", (e, *extra))


class DispatchTest(unittest.TestCase):
    def test_no_pending_threads_does_nothing_and_exits_zero(self):
        runner = FakeRunner([])
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(FakeSource([]), runner, TRUST, "/w", Path(td), out=out)
            self.assertEqual(rc, 0)
            self.assertEqual(runner.calls, [])
            self.assertEqual(list(Path(td).iterdir()), [])
            self.assertIn("0 pending", out.getvalue())

    def test_runs_threads_in_order_logs_privately_and_hides_raw_output(self):
        t1, t2 = make_thread(2, "first"), make_thread(5, "second")
        r1 = RunResult(True, "", {"total_tokens": 42}, "SECRET RAW OUTPUT 1", model=None)
        r2 = RunResult(True, "", {"total_tokens": 99}, "SECRET RAW OUTPUT 2", model="opus")
        runner = FakeRunner([r1, r2])
        out = io.StringIO()
        ticks = iter([10.0, 12.5, 20.0, 21.0])
        now = lambda: datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(FakeSource([t1, t2]), runner, TRUST, "/w", Path(td),
                          max_workers=1, poll_interval_s=0,
                          out=out, mono=lambda: next(ticks), utc_now=now)
            self.assertEqual(rc, 0)
            self.assertEqual(len(runner.calls), 2)
            self.assertIn("#2", runner.calls[0][0])
            self.assertIn("#5", runner.calls[1][0])
            summary = out.getvalue()
            self.assertNotIn("SECRET RAW OUTPUT", summary)
            self.assertIn("(default)", summary)
            self.assertIn("opus", summary)
            self.assertIn("42 tokens", summary)
            logs = sorted(Path(td).glob("*.json"))
            self.assertEqual(len(logs), 2)
            record = json.loads(logs[0].read_text())
            self.assertEqual(record["output"], "SECRET RAW OUTPUT 1")
            self.assertEqual(record["number"], 2)

    def test_first_failure_still_runs_second_and_exits_one(self):
        t1, t2 = make_thread(1), make_thread(2)
        runner = FakeRunner([RunResult(False, "boom", {}, "err"), RunResult(True)])
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(FakeSource([t1, t2]), runner, TRUST, "/w", Path(td),
                          poll_interval_s=0, out=out)
            self.assertEqual(rc, 1)
            self.assertEqual(len(runner.calls), 2)
            self.assertIn("boom", out.getvalue())

    def test_acknowledges_all_pending_threads_before_running_agent(self):
        events: list[str] = []
        t1, t2 = make_thread(2), make_thread(5)
        source = FakeSource([t1, t2], events=events)
        runner = FakeRunner([RunResult(True), RunResult(True)], events=events)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, runner, TRUST, "/w", Path(td),
                          poll_interval_s=0, out=out)
            self.assertEqual(rc, 0)
            self.assertEqual(events[:2], ["ack:2", "ack:5"])
            self.assertEqual(events[2:], ["run", "run"])

    def test_acknowledge_failure_warns_safely_and_does_not_block_dispatch(self):
        t1, t2 = make_thread(1), make_thread(2)
        source = FakeSource([t1, t2], fail_ack={1})
        runner = FakeRunner([RunResult(True), RunResult(True)])
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, runner, TRUST, "/w", Path(td),
                          poll_interval_s=0, out=out)
            self.assertEqual(rc, 0)
            self.assertEqual(source.acked, [2])
            self.assertEqual(len(runner.calls), 2)
            self.assertIn("RuntimeError", out.getvalue())
            self.assertNotIn("secret error body", out.getvalue())


class ParallelDispatchTest(unittest.TestCase):
    def test_runs_concurrently_in_distinct_workspaces_and_cleans_up(self):
        barrier = threading.Barrier(2, timeout=2.0)
        ws = FakeWorkspace()
        seen_cwds = []
        lock = threading.Lock()

        class BarrierRunner:
            def run(self, prompt, cwd, model=None):
                with lock:
                    seen_cwds.append(cwd)
                barrier.wait()
                return RunResult(True)

        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(FakeSource([make_thread(1), make_thread(2)]), BarrierRunner(),
                          TRUST, "/src", Path(td), max_workers=2, workspace=ws,
                          poll_interval_s=0, out=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertEqual(set(seen_cwds), {"/work/issue-1", "/work/issue-2"})
            self.assertEqual(set(ws.closed), {"/work/issue-1", "/work/issue-2"})

    def test_caps_concurrent_workers_at_max_workers(self):
        active = 0
        peak = 0
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=2.0)

        class TrackingRunner:
            def run(self, prompt, cwd, model=None):
                nonlocal active, peak
                with lock:
                    active += 1
                    peak = max(peak, active)
                if "#3" not in prompt:
                    barrier.wait()
                with lock:
                    active -= 1
                return RunResult(True)

        threads = [make_thread(1), make_thread(2), make_thread(3)]
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(FakeSource(threads), TrackingRunner(), TRUST, "/src", Path(td),
                          max_workers=2, workspace=FakeWorkspace(),
                          poll_interval_s=0, out=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertEqual(peak, 2)

    def test_worker_exception_does_not_cancel_sibling_and_cleans_up(self):
        barrier = threading.Barrier(2, timeout=2.0)
        ws = FakeWorkspace()
        out = io.StringIO()

        class FailingSiblingRunner:
            def run(self, prompt, cwd, model=None):
                barrier.wait()
                if "#1" in prompt:
                    raise RuntimeError("secret crash payload")
                return RunResult(True)

        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(FakeSource([make_thread(1), make_thread(2)]), FailingSiblingRunner(),
                          TRUST, "/src", Path(td), max_workers=2, workspace=ws,
                          poll_interval_s=0, out=out)
            self.assertEqual(rc, 1)
            self.assertEqual(set(ws.closed), {"/work/issue-1", "/work/issue-2"})
            self.assertIn("RuntimeError", out.getvalue())
            self.assertNotIn("secret crash payload", out.getvalue())

    def test_repoll_picks_up_mid_run_thread_acks_it_and_avoids_double_run(self):
        t1, t2 = make_thread(1), make_thread(2)
        barrier = threading.Barrier(2, timeout=2.0)
        source = FakeSource([], polls=[[t1], [t1, t2], [t1, t2]])
        ran = []
        lock = threading.Lock()

        class WaitForSiblingRunner:
            def run(self, prompt, cwd, model=None):
                with lock:
                    ran.append(cwd)
                barrier.wait()
                return RunResult(True)

        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, WaitForSiblingRunner(), TRUST, "/src", Path(td),
                          max_workers=2, workspace=FakeWorkspace(),
                          poll_interval_s=0.01, pickup_window_s=10.0, out=io.StringIO())
            self.assertEqual(rc, 0)
            self.assertEqual(source.acked, [1, 2])
            self.assertEqual(sorted(ran), ["/work/issue-1", "/work/issue-2"])

    def test_failed_thread_not_spin_retried_until_new_owner_comment(self):
        t1 = make_thread(1, "initial")
        t1_edited = make_thread(1, "initial", (
            Entry(OWNER, "follow-up", datetime(2026, 1, 1, 1, 0, tzinfo=timezone.utc)),
        ))
        t2 = make_thread(2, "slow")
        release_t2 = threading.Event()
        runs = []
        lock = threading.Lock()

        class RetryCheckRunner:
            def run(self, prompt, cwd, model=None):
                with lock:
                    runs.append(cwd)
                if cwd == "/work/issue-2":
                    release_t2.wait(timeout=2.0)
                    return RunResult(True)
                if "follow-up" in prompt:
                    release_t2.set()
                    return RunResult(True)
                return RunResult(False, "first attempt failed")

        source = FakeSource([], polls=[[t1, t2], [t1, t2], [t1_edited, t2]])
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, RetryCheckRunner(), TRUST, "/src", Path(td),
                          max_workers=2, workspace=FakeWorkspace(),
                          poll_interval_s=0.01, pickup_window_s=10.0, out=io.StringIO())
            self.assertEqual(rc, 1)
            self.assertEqual(runs.count("/work/issue-1"), 2)
            self.assertEqual(source.acked, [1, 2, 1])

    def test_stops_picking_up_after_pickup_window_and_finishes_in_flight(self):
        clock = FakeClock(0.0)
        t1, t2 = make_thread(1), make_thread(2)
        second_poll = threading.Event()
        release = threading.Event()

        class WindowSource(FakeSource):
            def pending(self):
                res = super().pending()
                if self.poll_count == 2:
                    clock.set(5.0)
                    second_poll.set()
                return res

        class SlowRunner:
            def run(self, prompt, cwd, model=None):
                second_poll.wait(timeout=2.0)
                release.wait(timeout=0.05)
                return RunResult(True)

        source = WindowSource([], polls=[[t1], [t1], [t1, t2]])
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, SlowRunner(), TRUST, "/src", Path(td),
                          max_workers=2, workspace=FakeWorkspace(),
                          poll_interval_s=0.01, pickup_window_s=1.0,
                          out=io.StringIO(), mono=clock)
            self.assertEqual(rc, 0)
            self.assertEqual(source.poll_count, 2)
            self.assertEqual(source.acked, [1])

    def test_transient_repoll_failure_warns_safely_without_aborting_in_flight(self):
        t1 = make_thread(1)
        out = io.StringIO()
        polled_twice = threading.Event()

        class FailingSecondPoll(FakeSource):
            def pending(self):
                if self.poll_count >= 1:
                    polled_twice.set()
                return super().pending()

        source = FailingSecondPoll([], polls=[[t1], RuntimeError("secret poll token")])

        class WaitPollRunner:
            def run(self, prompt, cwd, model=None):
                polled_twice.wait(timeout=2.0)
                return RunResult(True)

        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, WaitPollRunner(), TRUST, "/src", Path(td),
                          max_workers=2, workspace=FakeWorkspace(),
                          poll_interval_s=0.01, pickup_window_s=10.0, out=out)
            self.assertEqual(rc, 0)
            self.assertIn("RuntimeError", out.getvalue())
            self.assertNotIn("secret poll token", out.getvalue())

    def test_rejects_invalid_concurrency_or_intervals(self):
        with tempfile.TemporaryDirectory() as td:
            for kwargs in (
                {"max_workers": 0},
                {"max_workers": -1},
                {"max_workers": True},
                {"poll_interval_s": -1},
                {"pickup_window_s": -0.5},
            ):
                with self.assertRaises(ValueError):
                    dispatch(FakeSource([]), FakeRunner([]), TRUST, "/w", Path(td),
                             out=io.StringIO(), **kwargs)

    def test_parse_args_defaults_and_overrides(self):
        defaults = _parse_args([])
        self.assertEqual((defaults.max_workers, defaults.poll_interval, defaults.pickup_window),
                         (2, 30.0, 2700.0))
        custom = _parse_args(["--max-workers", "3", "--poll-interval", "0", "--pickup-window", "600"])
        self.assertEqual((custom.max_workers, custom.poll_interval, custom.pickup_window),
                         (3, 0.0, 600.0))


def _make_approved_pr(number: int, *, extra: tuple[Entry, ...] = ()) -> PullRequestState:
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    entries = (Entry("forecast-agent[bot]", f"{MARKER}\nPR #{number}", t0), *extra)
    thread = Thread(Kind.PULL_REQUEST, number, f"PR {number}", f"https://example.test/pr/{number}", entries)
    return PullRequestState(
        thread=thread, head_ref=f"issue-{number}-fix", head_oid="a" * 40, base_ref="main",
        is_draft=False, is_cross_repo=False, auto_merge_enabled=False,
        reviews=(ReviewDecision(OWNER, ReviewState.APPROVED, t1, number),),
        check_status=CheckStatus.PASSED,
    )


class ShepherdDispatchTest(unittest.TestCase):
    def test_offline_env_strips_github_tokens(self) -> None:
        env = OfflineEnv({"PATH": "/usr/bin", "GH_TOKEN": "secret1", "GITHUB_TOKEN": "secret2"})()
        self.assertEqual(env, {"PATH": "/usr/bin"})

    def test_shepherd_runs_prioritized_ahead_of_issues_and_logs_privately(self) -> None:
        ws = FakeWorkspace()
        pr = _make_approved_pr(9)
        git, gh = FakeShepherdGit(), FakeShepherdGitHub()
        shepherd = Shepherd(git, gh, VerdictFakeRunner(), TRUST)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([make_thread(10)]), FakeRunner([RunResult(True)]), TRUST, "/src", Path(td),
                max_workers=1, workspace=ws, poll_interval_s=0, out=out,
                shepherd=shepherd, pr_source=FakeShepherdPRSource([pr]),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ws.opened, ["/work/shepherd-9", "/work/issue-10"])
            self.assertEqual(gh.merged, [(9, "a" * 40)])
            self.assertIn("shepherd pr #9: merged (ok)", out.getvalue())
            shepherd_logs = list(Path(td).glob("*-shepherd-9.json"))
            self.assertEqual(len(shepherd_logs), 1)
            self.assertEqual(json.loads(shepherd_logs[0].read_text())["action"], "merged")

    def test_pr_with_unanswered_comment_defers_to_worker_and_deduplicates_on_repoll(self) -> None:
        comment = Entry(OWNER, "fix this nit", datetime(2026, 1, 1, 0, 6, tzinfo=timezone.utc))
        deferred_pr = _make_approved_pr(7, extra=(comment,))
        eligible_pr = _make_approved_pr(8)
        git, gh = FakeShepherdGit(), FakeShepherdGitHub()
        shepherd = Shepherd(git, gh, VerdictFakeRunner(), TRUST)
        pr_source = FakeShepherdPRSource([deferred_pr, eligible_pr])
        ws = FakeWorkspace()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([deferred_pr.thread]), SlowFakeRunner(), TRUST, "/src", Path(td),
                max_workers=2, workspace=ws, poll_interval_s=0.01, pickup_window_s=10.0,
                out=io.StringIO(), shepherd=shepherd, pr_source=pr_source,
            )
            self.assertEqual(rc, 0)
            self.assertIn("/work/pr-7", ws.opened)
            self.assertEqual(ws.opened.count("/work/shepherd-8"), 1)
            self.assertEqual(gh.merged, [(8, "a" * 40)])

    def test_zero_pending_and_zero_eligible_exits_zero(self) -> None:
        out = io.StringIO()
        shepherd = Shepherd(FakeShepherdGit(), FakeShepherdGitHub(), VerdictFakeRunner(), TRUST)
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([]), FakeRunner([]), TRUST, "/w", Path(td), out=out,
                shepherd=shepherd, pr_source=FakeShepherdPRSource([]),
            )
            self.assertEqual(rc, 0)
            self.assertIn("0 pending", out.getvalue())

    def _owner_pr(
        self,
        number: int,
        *extra: Entry,
        check_status: CheckStatus = CheckStatus.PASSED,
        reviews: tuple[ReviewDecision, ...] = (),
    ) -> PullRequestState:
        t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        entries = (Entry(OWNER, f"Manual PR #{number}", t0, kind=EntryKind.ISSUE_BODY), *extra)
        thread = Thread(Kind.PULL_REQUEST, number, f"Manual {number}", f"https://example.test/pr/{number}", entries)
        return PullRequestState(
            thread=thread, head_ref=f"manual-{number}", head_oid="a" * 40, base_ref="main",
            is_draft=False, is_cross_repo=False, auto_merge_enabled=False,
            reviews=reviews, check_status=check_status,
        )

    def test_shepherd_fingerprint_tracks_bot_approval(self) -> None:
        t5 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
        t8 = datetime(2026, 1, 1, 0, 8, tzinfo=timezone.utc)
        approved_c = Entry(OWNER, "approved", t5, kind=EntryKind.ISSUE_COMMENT, source_id=1)
        without_bot = self._owner_pr(11, approved_c, check_status=CheckStatus.PENDING)
        with_bot = self._owner_pr(
            11, approved_c, check_status=CheckStatus.PENDING,
            reviews=(ReviewDecision("forecast-agent[bot]", ReviewState.APPROVED, t8, 9),),
        )
        self.assertNotEqual(
            _shepherd_fingerprint(without_bot, "m" * 40, TRUST),
            _shepherd_fingerprint(with_bot, "m" * 40, TRUST),
        )

    def test_owner_pr_pickup_dedup_and_reapproval_after_escalation(self) -> None:
        t5 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
        t8 = datetime(2026, 1, 1, 0, 8, tzinfo=timezone.utc)
        t10 = datetime(2026, 1, 1, 0, 10, tzinfo=timezone.utc)
        approved_c = Entry(OWNER, "approved", t5, kind=EntryKind.ISSUE_COMMENT, source_id=1)
        esc = Entry(
            "forecast-agent[bot]",
            format_escalation_comment(12, "a" * 40, "ci", ["failed"], "fixed", ["a.py"]),
            t8, kind=EntryKind.ISSUE_COMMENT, source_id=2,
        )
        reapproved_c = Entry(OWNER, "approved", t10, kind=EntryKind.ISSUE_COMMENT, source_id=3)
        pr_ready = self._owner_pr(11, approved_c)
        pr_paused = self._owner_pr(12, approved_c, esc)
        pr_resumed = self._owner_pr(12, approved_c, esc, reapproved_c)
        git, gh = FakeShepherdGit(), FakeShepherdGitHub()
        shepherd = Shepherd(git, gh, VerdictFakeRunner(), TRUST)
        pr_source = FakeShepherdPRSource(polls=[[pr_ready, pr_paused], [pr_ready, pr_resumed]])
        ws = FakeWorkspace()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([make_thread(10)]), SlowFakeRunner(), TRUST, "/src", Path(td),
                max_workers=2, workspace=ws, poll_interval_s=0.01, pickup_window_s=10.0,
                out=io.StringIO(), shepherd=shepherd, pr_source=pr_source,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ws.opened.count("/work/shepherd-11"), 1)
            self.assertEqual(ws.opened.count("/work/shepherd-12"), 1)
            self.assertEqual([n for n, _ in gh.approved], [11, 12])
            self.assertEqual(gh.merged, [(11, "a" * 40), (12, "a" * 40)])

    def test_shepherds_serialize_and_refresh_queue_after_merge_while_issue_runs_concurrently(self) -> None:
        pr1, pr2 = _make_approved_pr(11), _make_approved_pr(12)
        lock = threading.Lock()
        active_shepherds = 0
        peak_shepherds = 0
        issue_ran_with_shepherd = False
        issue_entered = threading.Event()
        release_shepherd = threading.Event()

        class TrackingShepherdGit(FakeShepherdGit):
            def checkout_branch(self, cwd: str, branch: str) -> str:
                nonlocal active_shepherds, peak_shepherds
                with lock:
                    active_shepherds += 1
                    peak_shepherds = max(peak_shepherds, active_shepherds)
                if branch == "issue-11-fix":
                    issue_entered.wait(timeout=2.0)
                    release_shepherd.set()
                return super().checkout_branch(cwd, branch)

        class TrackingShepherdGitHub(FakeShepherdGitHub):
            def merge_pr(self, number: int, head_oid: str) -> None:
                nonlocal active_shepherds
                super().merge_pr(number, head_oid)
                with lock:
                    active_shepherds -= 1

        class OverlapIssueRunner:
            def run(self, prompt: str, cwd: str, model: str | None = None) -> RunResult:
                nonlocal issue_ran_with_shepherd
                del prompt, cwd, model
                with lock:
                    issue_ran_with_shepherd = active_shepherds > 0
                issue_entered.set()
                release_shepherd.wait(timeout=2.0)
                return RunResult(True)

        gh = TrackingShepherdGitHub()
        shepherd = Shepherd(TrackingShepherdGit(), gh, VerdictFakeRunner(), TRUST)
        pr_source = FakeShepherdPRSource(polls=[[pr1, pr2], [pr2]])
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([make_thread(50)]), OverlapIssueRunner(), TRUST, "/src", Path(td),
                max_workers=2, workspace=FakeWorkspace(), poll_interval_s=0, out=io.StringIO(),
                shepherd=shepherd, pr_source=pr_source,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(peak_shepherds, 1)
            self.assertTrue(issue_ran_with_shepherd)
            self.assertEqual(pr_source.calls, 2)
            self.assertEqual(gh.merged, [(11, "a" * 40), (12, "a" * 40)])

    def test_shepherd_stale_head_retries_once_without_spinning_and_logs_errors_privately(self) -> None:
        import subprocess
        pr = _make_approved_pr(15)
        ws = FakeWorkspace()
        stale_shepherd = Shepherd(FakeShepherdGit(missing_branch=True), FakeShepherdGitHub(), VerdictFakeRunner(), TRUST)
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([]), FakeRunner([]), TRUST, "/src", Path(td),
                max_workers=2, workspace=ws, poll_interval_s=0, out=io.StringIO(),
                shepherd=stale_shepherd, pr_source=FakeShepherdPRSource([pr]),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ws.opened.count("/work/shepherd-15"), 2)

        class CrashingGitHub(FakeShepherdGitHub):
            def merge_pr(self, number: int, head_oid: str) -> None:
                del number, head_oid
                raise subprocess.CalledProcessError(1, ["gh", "pr", "merge"], stderr="secret-stderr-detail")

        out = io.StringIO()
        crash_shepherd = Shepherd(FakeShepherdGit(), CrashingGitHub(), VerdictFakeRunner(), TRUST)
        with tempfile.TemporaryDirectory() as td:
            rc_err = dispatch(
                FakeSource([]), FakeRunner([]), TRUST, "/src", Path(td),
                max_workers=2, workspace=FakeWorkspace(), poll_interval_s=0, out=out,
                shepherd=crash_shepherd, pr_source=FakeShepherdPRSource([pr]),
            )
            self.assertEqual(rc_err, 1)
            self.assertIn("CalledProcessError", out.getvalue())
            self.assertNotIn("secret-stderr-detail", out.getvalue())
            logs = list(Path(td).glob("*-shepherd-15.json"))
            self.assertEqual(len(logs), 1)
            self.assertIn("secret-stderr-detail", json.loads(logs[0].read_text())["output"])


def _make_closed_manual_step(number: int, closed_minute: int = 10) -> ClosedManualStepIssue:
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    t_close = datetime(2026, 1, 1, 0, closed_minute, tzinfo=timezone.utc)
    entries = (Entry("forecast-agent[bot]", f"{MARKER}\n{MANUAL_STEP_MARKER}\nsteps", t0),)
    thread = Thread(Kind.ISSUE, number, f"Manual {number}", f"https://example.test/{number}", entries)
    return ClosedManualStepIssue(thread, frozenset({MANUAL_STEP_LABEL}), t_close, OWNER, "COMPLETED")


class ManualStepDispatchTest(unittest.TestCase):
    def test_verifies_closed_manual_step_logs_ops_compatible_record_and_deduplicates(self) -> None:
        issue = _make_closed_manual_step(175, closed_minute=10)
        gh = FakeManualStepGitHub()
        payload = json.dumps({"verdict": "passed", "summary": "Verified.", "checks": []})
        v_runner = VerdictFakeRunner(
            RunResult(True, model="sonnet", usage={"total_tokens": 77}, output="PRIVATE VERIFY OUTPUT"),
            payload,
        )
        verifier = ManualStepVerifier(gh, v_runner, TRUST)
        ms_source = FakeManualStepSource(polls=[[issue], [issue]])
        ws = FakeWorkspace()
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([make_thread(10)]), SlowFakeRunner(), TRUST, "/src", Path(td),
                max_workers=2, workspace=ws, poll_interval_s=0.01, pickup_window_s=10.0, out=out,
                manual_step_verifier=verifier, manual_step_source=ms_source,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(ws.opened.count("/work/verify-175"), 1)
            self.assertIn("verify issue #175: passed (ok)", out.getvalue())
            self.assertNotIn("PRIVATE VERIFY OUTPUT", out.getvalue())
            logs = list(Path(td).glob("*-verify-175.json"))
            self.assertEqual(len(logs), 1)
            record = json.loads(logs[0].read_text())
            self.assertEqual(record["kind"], "issue")
            self.assertEqual(record["action"], "manual_step_verify:passed")
            self.assertEqual(record["number"], 175)

    def test_manual_step_poll_failure_warns_safely_without_aborting(self) -> None:
        gh = FakeManualStepGitHub()
        verifier = ManualStepVerifier(gh, VerdictFakeRunner(), TRUST)
        ms_source = FakeManualStepSource(polls=[RuntimeError("secret gh error")])
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(
                FakeSource([]), FakeRunner([]), TRUST, "/w", Path(td), out=out,
                manual_step_verifier=verifier, manual_step_source=ms_source,
            )
            self.assertEqual(rc, 0)
            self.assertIn("RuntimeError", out.getvalue())
            self.assertNotIn("secret gh error", out.getvalue())

    def test_build_verifier_runner_enforces_shorter_timeout(self) -> None:
        from issue_agent.dispatch import DEFAULT_VERIFIER_TIMEOUT_S, build_verifier_runner
        from issue_agent.model_policy import ModelChains
        from issue_agent.tests.fakes import FakeExec

        self.assertEqual(DEFAULT_VERIFIER_TIMEOUT_S, 600)
        fake = FakeExec(stdout='{"status": "SUCCESS"}\n')
        chains = ModelChains(("m1",), ("m1",))
        res = build_verifier_runner(fake, chains).run("verify", "/w")
        self.assertTrue(res.ok)
        argv, cwd, timeout = fake.calls[0]
        self.assertEqual(cwd, "/w")
        self.assertEqual(timeout, 630)
        self.assertIn("600s", argv)
        with self.assertRaises(ValueError):
            build_verifier_runner(fake, chains, timeout_s=0)


if __name__ == "__main__":
    unittest.main()
