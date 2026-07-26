"""Non-blocking background-writer repository (spec 01 §3 — deployment concern).

Instrumentation should sit *on top of* an agent without slowing it down. The
default repositories commit to SQLite/Mongo synchronously on the caller's thread;
for latency-sensitive agents that overhead lands directly in their hot path.

`BackgroundRepository` wraps any Repository and moves the work off the caller's
thread:

  - **Writes** (insert_trace/insert_span/bump_rollups/finalize/save_*) are
    *fire-and-forget*: they enqueue an operation and return immediately. The
    agent never waits on a DB commit.
  - **Reads** (get_trace/get_spans/list_*) are submitted through the *same* FIFO
    queue and block on a Future. Because a single worker drains the queue in
    order, a read observes every write enqueued before it — consistent, no races.
  - **run_async(fn)** offloads arbitrary work (used to move end_trace's
    contract+ledger finalization off the hot path).
  - **flush()** blocks until the queue is drained; **close()** stops the worker.
    An atexit hook flushes so nothing is lost when a script exits.

It implements the full Repository Protocol, so nothing downstream changes — the
API, contracts, ledger, and UI cannot tell a background writer is in use.
"""

from __future__ import annotations

import atexit
import queue
import threading
from concurrent.futures import Future
from datetime import datetime
from typing import Any, Callable

from ..models import (
    ContractResult,
    ContractStat,
    FindingStat,
    LedgerFinding,
    MessageRecord,
    ModelStat,
    Span,
    SpanType,
    Trace,
    TraceStats,
    TraceStatus,
)
from .base import Repository

# Sentinel to stop the worker.
_STOP = object()


class _Task:
    __slots__ = ("fn", "future")

    def __init__(self, fn: Callable[[], Any], future: Future | None):
        self.fn = fn
        self.future = future  # None for fire-and-forget writes


class BackgroundRepository:
    """Wrap a Repository so writes are fire-and-forget on a worker thread."""

    def __init__(self, inner: Repository, *, max_queue: int = 0) -> None:
        self._inner = inner
        # max_queue=0 -> unbounded. A bound applies backpressure (a very fast
        # producer will block instead of exhausting memory) — opt-in.
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._closed = threading.Event()
        self._worker = threading.Thread(
            target=self._run, name="wesh-eval-writer", daemon=True
        )
        self._worker.start()
        atexit.register(self._atexit)

    @property
    def inner(self) -> Repository:
        """The wrapped synchronous repository.

        Work offloaded via ``run_async`` runs ON the worker thread, so it must
        use this inner repo directly for any reads/writes — going back through
        the wrapper's queue from the worker would deadlock (blocking on a Future
        only this thread can fulfil).
        """
        return self._inner

    # ------------------------------------------------------------------ #
    # worker loop
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is _STOP:
                    return
                task: _Task = item
                try:
                    result = task.fn()
                    if task.future is not None:
                        task.future.set_result(result)
                except Exception as exc:  # never let the worker die
                    if task.future is not None:
                        task.future.set_exception(exc)
                    # else: fire-and-forget write failed — swallow so the agent
                    # is never affected by our persistence errors.
            finally:
                self._q.task_done()

    def _enqueue_write(self, fn: Callable[[], Any]) -> None:
        """Fire-and-forget: enqueue and return immediately."""
        if self._closed.is_set():
            # after close(), fall back to synchronous so nothing is silently lost
            fn()
            return
        self._q.put(_Task(fn, None))

    def _submit(self, fn: Callable[[], Any]) -> Any:
        """Enqueue and block on the result (used for reads + explicit sync work)."""
        if self._closed.is_set():
            return fn()
        fut: Future = Future()
        self._q.put(_Task(fn, fut))
        return fut.result()

    # ------------------------------------------------------------------ #
    # lifecycle control
    # ------------------------------------------------------------------ #
    def run_async(self, fn: Callable[[], Any]) -> None:
        """Offload arbitrary work to the worker (fire-and-forget)."""
        self._enqueue_write(fn)

    def flush(self) -> None:
        """Block until every queued operation has been processed."""
        self._q.join()

    def close(self) -> None:
        """Flush, stop the worker, and delegate close to the inner repo."""
        if self._closed.is_set():
            return
        self.flush()
        self._closed.set()
        self._q.put(_STOP)
        self._worker.join(timeout=5.0)
        self._inner.close()

    def _atexit(self) -> None:  # pragma: no cover - process shutdown
        try:
            if not self._closed.is_set():
                self.flush()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # writes — fire-and-forget
    # ------------------------------------------------------------------ #
    def insert_trace(self, trace: Trace) -> None:
        self._enqueue_write(lambda: self._inner.insert_trace(trace))

    def insert_span(self, span: Span) -> None:
        self._enqueue_write(lambda: self._inner.insert_span(span))

    def bump_trace_rollups(
        self, trace_id: str, *, cost: float, tokens: int, spans: int
    ) -> None:
        self._enqueue_write(
            lambda: self._inner.bump_trace_rollups(
                trace_id, cost=cost, tokens=tokens, spans=spans
            )
        )

    def finalize_trace(
        self,
        trace_id: str,
        *,
        status: TraceStatus,
        output: Any,
        total_duration_ms: float,
        ended_at: datetime,
    ) -> None:
        self._enqueue_write(
            lambda: self._inner.finalize_trace(
                trace_id,
                status=status,
                output=output,
                total_duration_ms=total_duration_ms,
                ended_at=ended_at,
            )
        )

    def finalize_status(self, trace_id: str, status: TraceStatus) -> None:
        self._enqueue_write(lambda: self._inner.finalize_status(trace_id, status))

    def save_contract_results(
        self, trace_id: str, results: list[ContractResult]
    ) -> None:
        self._enqueue_write(
            lambda: self._inner.save_contract_results(trace_id, results)
        )

    def save_ledger_findings(
        self, trace_id: str, findings: list[LedgerFinding]
    ) -> None:
        self._enqueue_write(
            lambda: self._inner.save_ledger_findings(trace_id, findings)
        )

    # ------------------------------------------------------------------ #
    # reads — serialized through the queue (consistent after pending writes)
    # ------------------------------------------------------------------ #
    def get_trace(self, trace_id: str) -> Trace | None:
        return self._submit(lambda: self._inner.get_trace(trace_id))

    def get_spans(self, trace_id: str) -> list[Span]:
        return self._submit(lambda: self._inner.get_spans(trace_id))

    def list_traces(
        self,
        *,
        agent_id: str | None = None,
        status: TraceStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Trace]:
        return self._submit(
            lambda: self._inner.list_traces(
                agent_id=agent_id, status=status, limit=limit, offset=offset
            )
        )

    def query_spans(
        self,
        *,
        tool_name: str | None = None,
        type: SpanType | None = None,
    ) -> list[Span]:
        return self._submit(
            lambda: self._inner.query_spans(tool_name=tool_name, type=type)
        )

    def query_messages(
        self,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        direction: str | None = None,
        role: str | None = None,
        contains: str | None = None,
        limit: int = 100,
    ) -> list[MessageRecord]:
        return self._submit(
            lambda: self._inner.query_messages(
                trace_id=trace_id,
                span_id=span_id,
                direction=direction,
                role=role,
                contains=contains,
                limit=limit,
            )
        )

    def get_contract_results(self, trace_id: str) -> list[ContractResult]:
        return self._submit(lambda: self._inner.get_contract_results(trace_id))

    def get_ledger_findings(self, trace_id: str) -> list[LedgerFinding]:
        return self._submit(lambda: self._inner.get_ledger_findings(trace_id))

    def list_agents(self) -> list[str]:
        return self._submit(lambda: self._inner.list_agents())

    # --- aggregates: reads, so they queue behind pending writes like the rest --- #
    def finding_stats(
        self,
        *,
        agent_id: str | None = None,
        kind_prefix: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[FindingStat]:
        return self._submit(
            lambda: self._inner.finding_stats(
                agent_id=agent_id,
                kind_prefix=kind_prefix,
                since=since,
                until=until,
                limit=limit,
            )
        )

    def contract_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ContractStat]:
        return self._submit(
            lambda: self._inner.contract_stats(
                agent_id=agent_id, since=since, until=until, limit=limit
            )
        )

    def trace_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> TraceStats:
        return self._submit(
            lambda: self._inner.trace_stats(agent_id=agent_id, since=since, until=until)
        )

    def model_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ModelStat]:
        return self._submit(
            lambda: self._inner.model_stats(
                agent_id=agent_id, since=since, until=until, limit=limit
            )
        )
