"""MongoDB repository backend — extra: [mongo] (spec 01 §3.2).

Collections `traces`, `spans`, `contract_results`, `ledger_findings` mirror the
models 1:1 as documents. Same indexes as SQLite ({trace_id:1, sequence:1},
tool_name, type). Rollup bumps use $inc. Natural fit for nested content payloads.

Implements the same Repository Protocol as SQLite and must pass the same shared
test suite (tests/repository_contract/) so behavior is identical (spec 01 §3.3).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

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
from .._util import new_ulid, utcnow
from ._content import describe_message


class MongoRepository:
    """Implements the Repository Protocol over MongoDB."""

    def __init__(
        self,
        uri: str = "mongodb://localhost:27017",
        db: str = "wesh_eval",
        *,
        client: Any | None = None,
    ) -> None:
        if client is None:
            try:
                from pymongo import MongoClient
            except ImportError as e:  # pragma: no cover - optional extra
                raise ImportError(
                    "MongoDB backend requires the [mongo] extra: "
                    "pip install wesh-eval[mongo]"
                ) from e
            client = MongoClient(uri)
        self._client = client
        self._db = client[db]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self._db.spans.create_index([("trace_id", 1), ("sequence", 1)])
        self._db.spans.create_index("tool_name")
        self._db.spans.create_index("type")
        self._db.traces.create_index("agent_id")
        self._db.traces.create_index("status")
        self._db.contract_results.create_index("trace_id")
        self._db.ledger_findings.create_index("trace_id")
        # Aggregate indexes — the same set migration 006 adds on SQLite, so a
        # fleet query is index-backed on either backend (spec 05 §3.4).
        self._db.traces.create_index("created_at")
        self._db.ledger_findings.create_index([("agent_id", 1), ("created_at", 1)])
        self._db.ledger_findings.create_index("kind")
        self._db.contract_results.create_index([("agent_id", 1), ("created_at", 1)])
        self._db.contract_results.create_index("contract_name")

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #
    def insert_trace(self, trace: Trace) -> None:
        doc = trace.model_dump(mode="json")
        doc["_id"] = trace.id
        # store spans/results separately; keep the trace doc lean
        doc.pop("contract_results", None)
        doc.pop("ledger_findings", None)
        self._db.traces.insert_one(doc)

    def insert_span(self, span: Span) -> None:
        doc = span.model_dump(mode="json")
        doc["_id"] = span.id
        self._db.spans.insert_one(doc)

    def bump_trace_rollups(
        self, trace_id: str, *, cost: float, tokens: int, spans: int
    ) -> None:
        self._db.traces.update_one(
            {"_id": trace_id},
            {
                "$inc": {
                    "total_cost_usd": cost,
                    "total_tokens": tokens,
                    "span_count": spans,
                }
            },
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
        self._db.traces.update_one(
            {"_id": trace_id},
            {
                "$set": {
                    "status": status.value,
                    "output": output,
                    "total_duration_ms": total_duration_ms,
                    "ended_at": ended_at.isoformat(),
                }
            },
        )

    def finalize_status(self, trace_id: str, status: TraceStatus) -> None:
        self._db.traces.update_one(
            {"_id": trace_id}, {"$set": {"status": status.value}}
        )

    def _agent_of(self, trace_id: str) -> str | None:
        """Resolve a trace's agent for the denormalized aggregate key (D17).

        Mongo has no cheap join, so grouping by agent needs the key on the rows
        being grouped. One indexed read per *trace* in the finalize path buys a
        single-stage $group instead of a $lookup on every aggregate.
        """
        doc = self._db.traces.find_one({"_id": trace_id}, {"agent_id": 1})
        return doc.get("agent_id") if doc else None

    def save_contract_results(
        self, trace_id: str, results: list[ContractResult]
    ) -> None:
        if not results:
            return
        now = utcnow().isoformat()
        agent_id = self._agent_of(trace_id)
        docs = []
        for r in results:
            d = r.model_dump()
            d["_id"] = new_ulid()
            d["trace_id"] = trace_id
            d["agent_id"] = agent_id
            d["created_at"] = now
            docs.append(d)
        self._db.contract_results.insert_many(docs)

    def save_ledger_findings(
        self, trace_id: str, findings: list[LedgerFinding]
    ) -> None:
        if not findings:
            return
        now = utcnow().isoformat()
        agent_id = self._agent_of(trace_id)
        docs = []
        for f in findings:
            d = f.model_dump()
            d["_id"] = new_ulid()
            d["trace_id"] = trace_id
            d["agent_id"] = agent_id
            d["created_at"] = now
            docs.append(d)
        self._db.ledger_findings.insert_many(docs)

    # ------------------------------------------------------------------ #
    # reads
    # ------------------------------------------------------------------ #
    def _to_trace(self, doc: dict) -> Trace:
        doc = dict(doc)
        doc.pop("_id", None)
        doc["contract_results"] = self.get_contract_results(doc["id"])
        doc["ledger_findings"] = self.get_ledger_findings(doc["id"])
        return Trace(**doc)

    def _to_span(self, doc: dict) -> Span:
        doc = dict(doc)
        doc.pop("_id", None)
        return Span(**doc)

    def get_trace(self, trace_id: str) -> Trace | None:
        doc = self._db.traces.find_one({"_id": trace_id})
        return self._to_trace(doc) if doc else None

    def get_spans(self, trace_id: str) -> list[Span]:
        cur = self._db.spans.find({"trace_id": trace_id}).sort("sequence", 1)
        return [self._to_span(d) for d in cur]

    def list_traces(
        self,
        *,
        agent_id: str | None = None,
        status: TraceStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Trace]:
        query: dict[str, Any] = {}
        if agent_id is not None:
            query["agent_id"] = agent_id
        if status is not None:
            query["status"] = status.value
        cur = (
            self._db.traces.find(query)
            .sort("created_at", -1)
            .skip(offset)
            .limit(limit)
        )
        return [self._to_trace(d) for d in cur]

    def query_spans(
        self,
        *,
        tool_name: str | None = None,
        type: SpanType | None = None,
    ) -> list[Span]:
        query: dict[str, Any] = {}
        if tool_name is not None:
            query["tool_name"] = tool_name
        if type is not None:
            query["type"] = type.value
        cur = self._db.spans.find(query).sort([("trace_id", 1), ("sequence", 1)])
        return [self._to_span(d) for d in cur]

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
        """Search captured prompts/responses.

        Messages are already document fields on each span here (no separate
        collection is needed — that's what SQLite's span_messages table exists to
        emulate), so this flattens them on read. The derived role/text/tool_name
        come from the same helpers the SQLite index is built with, so both
        backends answer a given search identically (spec 01 §3.3).

        Filters that map to document fields are pushed into the query; `role` and
        `contains` are applied while flattening, which means a broad search scans
        spans. Acceptable for the local-analysis scale this backend targets; a
        text index over a materialized message collection is the escape hatch if
        that ever stops being true.
        """
        query: dict[str, Any] = {}
        if trace_id is not None:
            query["trace_id"] = trace_id
        if span_id is not None:
            query["_id"] = span_id

        directions = ("input", "output") if direction is None else (direction,)
        needle = contains.lower() if contains else None
        out: list[MessageRecord] = []
        cur = self._db.spans.find(query).sort([("trace_id", 1), ("_id", 1)])
        for doc in cur:
            for d in directions:
                messages = doc.get(f"{d}_messages") or []
                for position, message in enumerate(messages):
                    msg_role, text, tool_name = describe_message(message)
                    if role is not None and msg_role != role:
                        continue
                    if needle is not None and needle not in text.lower():
                        continue
                    out.append(
                        MessageRecord(
                            span_id=doc["id"],
                            trace_id=doc["trace_id"],
                            direction=d,
                            position=position,
                            role=msg_role,
                            text=text,
                            tool_name=tool_name,
                            message=message,
                        )
                    )
                    if len(out) >= limit:
                        return out
        return out

    def get_contract_results(self, trace_id: str) -> list[ContractResult]:
        cur = self._db.contract_results.find({"trace_id": trace_id}).sort("created_at", 1)
        results = []
        for d in cur:
            results.append(
                ContractResult(
                    contract_name=d["contract_name"],
                    passed=d["passed"],
                    failure_reason=d.get("failure_reason"),
                    span_id=d.get("span_id"),
                )
            )
        return results

    def get_ledger_findings(self, trace_id: str) -> list[LedgerFinding]:
        cur = self._db.ledger_findings.find({"trace_id": trace_id}).sort("created_at", 1)
        findings = []
        for d in cur:
            d = dict(d)
            d.pop("_id", None)
            d.pop("trace_id", None)
            d.pop("agent_id", None)  # denormalized aggregate key, not a model field
            d.pop("created_at", None)
            findings.append(LedgerFinding(**d))
        return findings

    # ------------------------------------------------------------------ #
    # aggregates (spec 05 §3.4) — $group pipelines, not client-side folding
    # ------------------------------------------------------------------ #
    @staticmethod
    def _window(
        agent_id: str | None,
        since: datetime | None,
        until: datetime | None,
        *,
        time_field: str = "created_at",
    ) -> dict:
        """Shared agent/time predicate. created_at is stored as an ISO-8601 string
        whose lexicographic order matches chronological order, so range operators
        work directly — the same property SQLite relies on."""
        match: dict[str, Any] = {}
        if agent_id is not None:
            match["agent_id"] = agent_id
        bounds: dict[str, Any] = {}
        if since is not None:
            bounds["$gte"] = since.isoformat()
        if until is not None:
            bounds["$lt"] = until.isoformat()
        if bounds:
            match[time_field] = bounds
        return match

    # severity has no natural ordering, so rank it numerically and map back —
    # the same ladder SQLite uses, so both report the same severity per kind.
    _SEV_RANK = {
        "$switch": {
            "branches": [
                {"case": {"$eq": ["$severity", "error"]}, "then": 2},
                {"case": {"$eq": ["$severity", "warn"]}, "then": 1},
            ],
            "default": 0,
        }
    }
    _SEV_BY_RANK = {2: "error", 1: "warn", 0: "info"}

    def finding_stats(
        self,
        *,
        agent_id: str | None = None,
        kind_prefix: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[FindingStat]:
        import re

        match = self._window(agent_id, since, until)
        if kind_prefix:
            match["kind"] = {"$regex": f"^{re.escape(kind_prefix)}"}
        pipeline = [
            {"$match": match},
            {
                "$group": {
                    "_id": "$kind",
                    # $sum ignores missing/null fields, which is what SQLite's
                    # SUM(COALESCE(col, 0)) does — a kind with no priced impact
                    # yields 0.0 on both, not null on one and 0 on the other.
                    "sev_rank": {"$max": self._SEV_RANK},
                    "count": {"$sum": 1},
                    "traces": {"$addToSet": "$trace_id"},
                    "cost_usd": {"$sum": "$impact.cost_usd"},
                    "duration_ms": {"$sum": "$impact.duration_ms"},
                    "tokens": {"$sum": "$impact.tokens"},
                }
            },
            {
                "$project": {
                    "sev_rank": 1,
                    "count": 1,
                    "cost_usd": 1,
                    "duration_ms": 1,
                    "tokens": 1,
                    # $addToSet + $size is COUNT(DISTINCT trace_id). The set is
                    # held per group (16 MB cap) — fine at single-machine scale.
                    "traces_affected": {"$size": "$traces"},
                }
            },
            {"$sort": {"cost_usd": -1, "count": -1, "_id": 1}},
            {"$limit": limit},
        ]
        return [
            FindingStat(
                kind=d["_id"],
                severity=self._SEV_BY_RANK.get(d.get("sev_rank", 1), "warn"),
                count=d["count"],
                traces_affected=d["traces_affected"],
                cost_usd=float(d.get("cost_usd") or 0.0),
                duration_ms=float(d.get("duration_ms") or 0.0),
                tokens=int(d.get("tokens") or 0),
            )
            for d in self._db.ledger_findings.aggregate(pipeline)
        ]

    def contract_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ContractStat]:
        pipeline = [
            {"$match": self._window(agent_id, since, until)},
            {
                "$group": {
                    "_id": "$contract_name",
                    "runs": {"$sum": 1},
                    "failures": {
                        "$sum": {"$cond": [{"$eq": ["$passed", False]}, 1, 0]}
                    },
                }
            },
            {"$sort": {"failures": -1, "runs": -1, "_id": 1}},
            {"$limit": limit},
        ]
        return [
            ContractStat(
                contract_name=d["_id"], runs=d["runs"], failures=d.get("failures", 0)
            )
            for d in self._db.contract_results.aggregate(pipeline)
        ]

    def trace_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> TraceStats:
        # traces hold agent_id natively; the window predicate is the same shape.
        pipeline = [
            {"$match": self._window(agent_id, since, until)},
            {
                "$group": {
                    "_id": "$status",
                    "traces": {"$sum": 1},
                    "cost_usd": {"$sum": "$total_cost_usd"},
                    "tokens": {"$sum": "$total_tokens"},
                    "duration_ms": {"$sum": "$total_duration_ms"},
                }
            },
        ]
        stats = TraceStats()
        for d in self._db.traces.aggregate(pipeline):
            stats.traces += d["traces"]
            stats.by_status[d["_id"]] = d["traces"]
            stats.cost_usd += float(d.get("cost_usd") or 0.0)
            stats.tokens += int(d.get("tokens") or 0)
            stats.duration_ms += float(d.get("duration_ms") or 0.0)
        return stats

    def model_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ModelStat]:
        # Spans carry no agent_id (D17 — hot path), so filtering by agent needs a
        # $lookup against the traces _id index. Added only when asked for, so the
        # common unfiltered rollup stays a plain single-collection aggregate.
        match = self._window(None, since, until, time_field="start_time")
        match["$or"] = [{"model": {"$ne": None}}, {"provider": {"$ne": None}}]
        pipeline: list[dict] = [{"$match": match}]
        if agent_id is not None:
            pipeline += [
                {
                    "$lookup": {
                        "from": "traces",
                        "localField": "trace_id",
                        "foreignField": "_id",
                        "as": "_trace",
                    }
                },
                {"$match": {"_trace.agent_id": agent_id}},
            ]
        pipeline += [
            {
                "$group": {
                    "_id": {"provider": "$provider", "model": "$model"},
                    "spans": {"$sum": 1},
                    "input_tokens": {"$sum": "$tokens.input_tokens"},
                    "output_tokens": {"$sum": "$tokens.output_tokens"},
                    "reasoning_tokens": {"$sum": "$tokens.reasoning_tokens"},
                    "cache_read_tokens": {"$sum": "$tokens.cache_read_tokens"},
                    "cache_write_tokens": {"$sum": "$tokens.cache_write_tokens"},
                    "cost_usd": {"$sum": "$cost_usd"},
                    "duration_ms": {"$sum": "$duration_ms"},
                }
            },
            {"$sort": {"cost_usd": -1, "spans": -1, "_id.model": 1}},
            {"$limit": limit},
        ]
        return [
            ModelStat(
                provider=d["_id"].get("provider"),
                model=d["_id"].get("model"),
                spans=d["spans"],
                input_tokens=int(d.get("input_tokens") or 0),
                output_tokens=int(d.get("output_tokens") or 0),
                reasoning_tokens=int(d.get("reasoning_tokens") or 0),
                cache_read_tokens=int(d.get("cache_read_tokens") or 0),
                cache_write_tokens=int(d.get("cache_write_tokens") or 0),
                cost_usd=float(d.get("cost_usd") or 0.0),
                duration_ms=float(d.get("duration_ms") or 0.0),
            )
            for d in self._db.spans.aggregate(pipeline)
        ]

    def list_agents(self) -> list[str]:
        return sorted(self._db.traces.distinct("agent_id"))

    def close(self) -> None:
        self._client.close()
