"""Trace lifecycle — incremental per-artefact writes (spec 01 §2, D3).

The DB is updated as each artefact completes, never in one end-of-run flush and
never token-by-token:

    start_trace   -> insert_trace(RUNNING)                       (1 row)
    on_span_complete(span) -> insert_span + bump_trace_rollups   (per span)
    end_trace     -> finalize_trace, then run contracts/ledger   (D4)

Contracts and the evidence ledger run once, on completion (D4) — the ledger needs
the full trajectory and this keeps the run path at $0.
"""

from __future__ import annotations

from typing import Any, Callable

from .config import get_config
from .models import Span, Trace, TraceStatus
from ._util import utcnow
from .storage import Repository, get_repository

# Finalize hook: set by the contracts/ledger layer so lifecycle stays decoupled
# from those engines (they import lifecycle, not the reverse). Signature:
#   (repo, trace) -> TraceStatus | None
# Returning a status lets the hook override OK (e.g. CONTRACT_VIOLATION).
FinalizeHook = Callable[[Repository, Trace], TraceStatus | None]
_finalize_hooks: list[FinalizeHook] = []


def register_finalize_hook(hook: FinalizeHook) -> None:
    """Register a post-finalize hook (contracts/ledger/regression wire in here)."""
    if hook not in _finalize_hooks:
        _finalize_hooks.append(hook)


_pipeline_loaded = False


def _ensure_pipeline_registered() -> None:
    """Import the pipeline module once so its finalize hook self-registers.

    Function-level import avoids an import cycle (pipeline imports lifecycle).
    """
    global _pipeline_loaded
    if not _pipeline_loaded:
        import wesh_eval.pipeline  # noqa: F401  (registers _finalize_hook on import)

        _pipeline_loaded = True


def start_trace(
    agent_id: str,
    *,
    metadata: dict[str, Any] | None = None,
    source: str = "inline",
    input: Any | None = None,
    repo: Repository | None = None,
) -> Trace:
    """Create a RUNNING trace and persist it (1 row)."""
    repo = repo or get_repository()
    trace = Trace(
        agent_id=agent_id,
        metadata=metadata or {},
        source=source,
        input=input,
        status=TraceStatus.RUNNING,
    )
    repo.insert_trace(trace)
    return trace


def on_span_complete(trace: Trace, span: Span, *, repo: Repository | None = None) -> None:
    """Persist a completed span immediately and bump the trace rollups (D3).

    Respects content-capture config: when disabled, content fields are stripped
    before write (spec 02 §5).
    """
    repo = repo or get_repository()
    span.finalize()

    if not get_config().capture.content:
        span.input_messages = None
        span.output_messages = None
        span.system_instructions = None

    # Assign monotonic sequence within the trace as spans land.
    span.sequence = trace.span_count
    repo.insert_span(span)

    cost = span.cost_usd or 0.0
    tokens = span.tokens.total if span.tokens else 0
    repo.bump_trace_rollups(trace.id, cost=cost, tokens=tokens, spans=1)

    # Keep the in-memory trace rollups in sync for callers holding the object.
    trace.span_count += 1
    trace.total_cost_usd += cost
    trace.total_tokens += tokens


def _run_finalization(repo: Repository, trace: Trace, status: TraceStatus) -> None:
    """Persist finalization + run contract/ledger hooks. Runs either inline
    (sync repos) or on the background worker thread (async repos). Must use a
    synchronous repo so hook reads/writes don't re-enter a worker queue."""
    repo.finalize_trace(
        trace.id,
        status=status,
        output=trace.output,
        total_duration_ms=trace.total_duration_ms,
        ended_at=trace.ended_at,
    )
    final_status = status
    for hook in _finalize_hooks:
        result = hook(repo, trace)
        if result is not None and result != final_status:
            final_status = result
    if final_status != status:
        repo.finalize_status(trace.id, final_status)
        trace.status = final_status


def end_trace(
    trace: Trace,
    *,
    output: Any | None = None,
    status: TraceStatus = TraceStatus.OK,
    repo: Repository | None = None,
) -> Trace:
    """Finalize a trace, then run finalize hooks (contracts/ledger, D4).

    When the repository supports non-blocking writes (``run_async``), the entire
    finalization — including the deterministic contract + evidence-ledger pass —
    is offloaded to the writer thread so it never sits on the caller's hot path.
    The trace is returned immediately (eventually consistent); call ``flush()``
    before reading results if you need them synchronously (e.g. a CI gate).
    """
    repo = repo or get_repository()
    _ensure_pipeline_registered()
    ended_at = utcnow()
    total_duration_ms = (ended_at - trace.created_at).total_seconds() * 1000.0

    trace.output = output
    trace.ended_at = ended_at
    trace.total_duration_ms = total_duration_ms
    trace.status = status

    run_async = getattr(repo, "run_async", None)
    if run_async is not None:
        # Offload finalization to the worker; operate on the INNER sync repo so
        # hook reads/writes don't deadlock re-entering the worker's own queue.
        inner = getattr(repo, "inner", repo)
        run_async(lambda: _run_finalization(inner, trace, status))
        return trace  # eventually consistent — hooks run off the hot path

    # Synchronous path: run finalization inline, then return the refreshed trace.
    _run_finalization(repo, trace, status)
    refreshed = repo.get_trace(trace.id)
    return refreshed or trace
