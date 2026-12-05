import io
import json
import tempfile
import threading
import unittest
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from issue_agent.agy_runner import RunResult
from issue_agent.dispatch import _parse_args, dispatch
from issue_agent.thread import Entry, Kind, Thread, Trust

OWNER = "wlindley"
TRUST = Trust(OWNER, {"forecast-agent[bot]"})


def make_thread(number: int, body: str = "do it", extra: tuple[Entry, ...] = ()) -> Thread:
    e = Entry(OWNER, body, datetime(2026, 1, 1, 0, number, tzinfo=timezone.utc))
    return Thread(Kind.ISSUE, number, f"Issue {number}", f"https://example.test/{number}", (e, *extra))


class FakeWorkspace:
    def __init__(self):
        self._lock = threading.Lock()
        self.opened: list[str] = []
        self.closed: list[str] = []

    @contextmanager
    def open(self, thread_id: str):
        path = f"/work/{thread_id}"
        with self._lock:
            self.opened.append(path)
        try:
            yield path
        finally:
            with self._lock:
                self.closed.append(path)


class FakeSource:
    def __init__(self, threads, *, events=None, fail_ack=frozenset()):
        self._threads = list(threads)
        self._events = events if events is not None else []
        self._fail_ack = set(fail_ack)
        self.acked = []

    def pending(self):
        return list(self._threads)

    def acknowledge(self, thread):
        self._events.append(f"ack:{thread.number}")
        if thread.number in self._fail_ack:
            raise RuntimeError("secret error body should not leak")
        self.acked.append(thread.number)


class FakeRunner:
    def __init__(self, results, *, events=None):
        self._results = iter(results)
        self._events = events if events is not None else []
        self._lock = threading.Lock()
        self.calls = []

    def run(self, prompt, cwd, model=None):
        with self._lock:
            self.calls.append((prompt, cwd))
            self._events.append("run")
            result = next(self._results)
        return result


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
                          max_workers=1, out=out, mono=lambda: next(ticks), utc_now=now)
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
            rc = dispatch(FakeSource([t1, t2]), runner, TRUST, "/w", Path(td), out=out)
            self.assertEqual(rc, 1)
            self.assertEqual(len(runner.calls), 2)
            self.assertIn("boom", out.getvalue())

    def test_acknowledges_all_pending_threads_before_running_agent(self):
        events = []
        t1, t2 = make_thread(2), make_thread(5)
        source = FakeSource([t1, t2], events=events)
        runner = FakeRunner([RunResult(True), RunResult(True)], events=events)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, runner, TRUST, "/w", Path(td), out=out)
            self.assertEqual(rc, 0)
            self.assertEqual(events[:2], ["ack:2", "ack:5"])
            self.assertEqual(events[2:], ["run", "run"])

    def test_acknowledge_failure_warns_safely_and_does_not_block_dispatch(self):
        t1, t2 = make_thread(1), make_thread(2)
        source = FakeSource([t1, t2], fail_ack={1})
        runner = FakeRunner([RunResult(True), RunResult(True)])
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as td:
            rc = dispatch(source, runner, TRUST, "/w", Path(td), out=out)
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
                          out=io.StringIO())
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
                          max_workers=2, workspace=FakeWorkspace(), out=io.StringIO())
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
                          TRUST, "/src", Path(td), max_workers=2, workspace=ws, out=out)
            self.assertEqual(rc, 1)
            self.assertEqual(set(ws.closed), {"/work/issue-1", "/work/issue-2"})
            self.assertIn("RuntimeError", out.getvalue())
            self.assertNotIn("secret crash payload", out.getvalue())

    def test_rejects_invalid_max_workers(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in (0, -1, True):
                with self.assertRaises(ValueError):
                    dispatch(FakeSource([]), FakeRunner([]), TRUST, "/w", Path(td),
                             max_workers=bad, out=io.StringIO())

    def test_parse_args_max_workers_default_and_override(self):
        self.assertEqual(_parse_args([]).max_workers, 2)
        self.assertEqual(_parse_args(["--max-workers", "3"]).max_workers, 3)


if __name__ == "__main__":
    unittest.main()
