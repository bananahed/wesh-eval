"""Tests for the non-blocking background-writer repository (async adapter)."""

from __future__ import annotations

import threading
import time

import pytest

from wesh_eval.models import Span, SpanType, TokenUsage, Trace, TraceStatus


@pytest.fixture
def inner(tmp_path):
    from wesh_eval.storage.sqlite import SQLiteRepository

    return SQLiteRepository(path=str(tmp_path / "bg.db"))


@pytest.fixture
def bg(inner):
    from wesh_eval.storage.background import BackgroundRepository

    r = BackgroundRepository(inner)
    yield r
    r.close()


def _trace(**kw):
    kw.setdefault("agent_id", "a")
    kw.setdefault("source", "inline")
    return Trace(**kw)


class TestNonBlocking:
    def test_writes_are_fire_and_forget_and_eventually_consistent(self, bg):
        t = _trace(id="T1")
        bg.insert_trace(t)
        for i in range(5):
            bg.insert_span(
                Span(trace_id="T1", name=f"s{i}", type=SpanType.CHAT, sequence=i)
            )
        # after flush, everything is durably written and ordered
        bg.flush()
        assert bg.get_trace("T1") is not None
        spans = bg.get_spans("T1")
        assert [s.name for s in spans] == ["s0", "s1", "s2", "s3", "s4"]

    def test_write_does_not_block_on_slow_backend(self, tmp_path):
        """A slow inner backend must not stall the caller's write."""
        from wesh_eval.storage.background import BackgroundRepository

        class _SlowRepo:
            def __init__(self):
                self.written = []

            def insert_span(self, span):
                time.sleep(0.2)  # simulate a slow DB commit
                self.written.append(span.id)

            def close(self):
                pass

        slow = _SlowRepo()
        bg = BackgroundRepository(slow)
        start = time.perf_counter()
        bg.insert_span(Span(trace_id="T", name="s", type=SpanType.CHAT))
        elapsed = time.perf_counter() - start
        # the enqueue returns almost instantly, well under the 0.2s backend cost
        assert elapsed < 0.05
        bg.flush()  # now the slow write has completed
        assert len(slow.written) == 1
        bg.close()

    def test_reads_are_consistent_after_pending_writes(self, bg):
        # a read enqueued right after writes still observes them (FIFO worker)
        t = _trace(id="T2")
        bg.insert_trace(t)
        bg.insert_span(Span(trace_id="T2", name="x", type=SpanType.CHAT))
        # no explicit flush — the read is serialized behind the writes
        assert len(bg.get_spans("T2")) == 1

    def test_worker_survives_write_error(self, tmp_path):
        """A failing fire-and-forget write must not kill the worker."""
        from wesh_eval.storage.background import BackgroundRepository

        class _FlakyRepo:
            def __init__(self):
                self.count = 0

            def insert_span(self, span):
                self.count += 1
                if self.count == 1:
                    raise RuntimeError("transient db error")

            def get_spans(self, tid):
                return ["ok"]

            def close(self):
                pass

        flaky = _FlakyRepo()
        bg = BackgroundRepository(flaky)
        bg.insert_span(Span(trace_id="T", name="a", type=SpanType.CHAT))  # fails, swallowed
        bg.insert_span(Span(trace_id="T", name="b", type=SpanType.CHAT))  # succeeds
        bg.flush()
        # worker still alive and serving reads
        assert bg.get_spans("T") == ["ok"]
        assert flaky.count == 2
        bg.close()


class TestRunAsync:
    def test_run_async_executes_off_thread(self, bg):
        ran = {}

        def work():
            ran["thread"] = threading.current_thread().name

        bg.run_async(work)
        bg.flush()
        assert ran["thread"] == "wesh-eval-writer"


class TestProtocol:
    def test_conforms_to_repository_protocol(self, bg):
        from wesh_eval.storage.base import Repository

        assert isinstance(bg, Repository)

    def test_inner_exposed(self, bg, inner):
        assert bg.inner is inner


class TestFactoryWiring:
    def test_async_flag_wraps_in_background(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval import storage
        from wesh_eval.storage.background import BackgroundRepository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        storage.reset_repository()
        cfg = cfgmod.get_config()
        cfg.storage.sqlite_path = str(tmp_path / "f.db")
        cfg.capture.async_writes = True

        repo = storage.get_repository(cfg)
        assert isinstance(repo, BackgroundRepository)
        # cached singleton — same instance on next call
        assert storage.get_repository(cfg) is repo
        storage.reset_repository()
        cfgmod.reset_config()

    def test_sync_by_default(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval import storage
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        storage.reset_repository()
        cfg = cfgmod.get_config()
        cfg.storage.sqlite_path = str(tmp_path / "s.db")
        repo = storage.get_repository(cfg)
        assert isinstance(repo, SQLiteRepository)
        cfgmod.reset_config()


class TestEndTraceOffload:
    def test_finalization_runs_off_hot_path_and_completes_after_flush(
        self, tmp_path, monkeypatch
    ):
        from wesh_eval import config as cfgmod
        from wesh_eval import lifecycle, storage

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        storage.reset_repository()
        cfg = cfgmod.get_config()
        cfg.storage.sqlite_path = str(tmp_path / "e.db")
        cfg.capture.async_writes = True
        repo = storage.get_repository(cfg)

        t = lifecycle.start_trace("agent-x", repo=repo)
        lifecycle.on_span_complete(
            t,
            Span(trace_id=t.id, name="s", type=SpanType.EXECUTE_TOOL, tool_name="x"),
            repo=repo,
        )
        # end_trace returns immediately (offloaded); results appear after flush
        result = lifecycle.end_trace(t, output={"done": True}, repo=repo)
        assert result.id == t.id

        storage.flush()
        stored = repo.get_trace(t.id)
        assert stored.status in (TraceStatus.OK, TraceStatus.CONTRACT_VIOLATION)
        assert stored.output == {"done": True}
        # structural ledger (always-on) ran off-thread
        assert stored.total_duration_ms is not None
        storage.reset_repository()
        cfgmod.reset_config()


def test_public_flush_is_noop_when_sync(monkeypatch, tmp_path):
    import wesh_eval as w
    from wesh_eval import storage

    monkeypatch.chdir(tmp_path)
    storage.reset_repository()
    # no cached bg repo -> flush is a harmless no-op
    w.flush()
