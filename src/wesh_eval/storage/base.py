"""Repository abstraction (spec 01 §1.2 / §2 / §3.3).

One Protocol, two shipped backends (SQLite default, MongoDB optional). Adding a
backend = implementing this Protocol; users may ship their own (BYO adapter).
Both backends must pass the shared test suite (tests/repository_contract/).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Protocol, runtime_checkable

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


@runtime_checkable
class Repository(Protocol):
    # --- writes (incremental, spec 01 §2) --- #
    def insert_trace(self, trace: Trace) -> None: ...

    def insert_span(self, span: Span) -> None: ...

    def bump_trace_rollups(
        self, trace_id: str, *, cost: float, tokens: int, spans: int
    ) -> None: ...

    def finalize_trace(
        self,
        trace_id: str,
        *,
        status: TraceStatus,
        output: Any,
        total_duration_ms: float,
        ended_at: datetime,
    ) -> None: ...

    def finalize_status(self, trace_id: str, status: TraceStatus) -> None: ...

    def save_contract_results(
        self, trace_id: str, results: list[ContractResult]
    ) -> None: ...

    def save_ledger_findings(
        self, trace_id: str, findings: list[LedgerFinding]
    ) -> None: ...

    # --- reads (API/UI/regression) --- #
    def get_trace(self, trace_id: str) -> Trace | None: ...

    def get_spans(self, trace_id: str) -> list[Span]: ...  # ordered by sequence

    def list_traces(
        self,
        *,
        agent_id: str | None = None,
        status: TraceStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Trace]: ...

    def query_spans(
        self,
        *,
        tool_name: str | None = None,
        type: SpanType | None = None,
    ) -> list[Span]: ...

    def query_messages(
        self,
        *,
        trace_id: str | None = None,
        span_id: str | None = None,
        direction: str | None = None,  # "input" | "output"
        role: str | None = None,
        contains: str | None = None,  # case-insensitive substring over the text
        limit: int = 100,
    ) -> list[MessageRecord]: ...

    def get_contract_results(self, trace_id: str) -> list[ContractResult]: ...

    def get_ledger_findings(self, trace_id: str) -> list[LedgerFinding]: ...

    def list_agents(self) -> list[str]: ...

    # --- aggregates (spec 05 §3) --- #
    # Cross-trace rollups, implemented natively per backend (SQL GROUP BY /
    # Mongo $group) rather than folded client-side, so both are equally usable at
    # scale — folding for one and grouping for the other would be parity in name
    # only. Ordering is part of the contract: cost first (that is the ranking that
    # makes the list actionable), name last so ties are stable across backends.

    def finding_stats(
        self,
        *,
        agent_id: str | None = None,
        kind_prefix: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[FindingStat]: ...

    def contract_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ContractStat]: ...

    def trace_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> TraceStats: ...

    def model_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ModelStat]: ...

    def close(self) -> None: ...
