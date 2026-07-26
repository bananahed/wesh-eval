"""SQLite repository backend (spec 01 §3.1) — the default, zero-infra store.

Relational, one file. WAL mode so the writer (agent process) and readers
(FastAPI) don't block each other — important given incremental writes (01 §2).

Content layout (migration 004): prompts and responses are normalized into
`span_messages` (one row per message) and `span_content` (system instructions,
parsed output, offload pointer) rather than packed into one JSON blob, so they are
queryable by role/tool/text. Rows written before 004 are read back from the legacy
`spans.content` blob, which is still there and simply no longer written.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from ..models import (
    ContractResult,
    ContractStat,
    FindingImpact,
    FindingStat,
    LedgerFinding,
    MessageRecord,
    ModelStat,
    Span,
    SpanStatus,
    SpanType,
    TokenUsage,
    Trace,
    TraceStats,
    TraceStatus,
    Verdict,
)
from .._util import new_ulid, utcnow
from ._content import describe_message
from .migrations import apply_pending

# spans joined to their content row. `spans.*` first, content columns aliased
# `c_*` so nothing collides with the span's own trace_id/reasoning.
_SPAN_SELECT = """
SELECT s.*,
       c.span_id             AS c_span_id,
       c.system_instructions AS c_system_instructions,
       c.output_parsed       AS c_output_parsed,
       c.offload_path        AS c_offload_path
  FROM spans s LEFT JOIN span_content c ON c.span_id = s.id
"""

# SQLite's default SQLITE_MAX_VARIABLE_NUMBER is 999 on older builds; chunk the
# message lookup so a long trace can't blow past it.
_ID_CHUNK = 400

# Severity has no natural SQL ordering, so aggregates rank it numerically and map
# back. Both backends use this same ladder (spec 05 §3.4).
_SEVERITY_BY_RANK = {2: "error", 1: "warn", 0: "info"}


def _dumps(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, default=str)


def _loads(value: str | None) -> Any:
    if value is None:
        return None
    return json.loads(value)


def _loads_or_empty(value: str | None) -> dict:
    """Decode a JSON object, tolerating anything unparseable as empty."""
    try:
        decoded = _loads(value)
    except ValueError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _escape_like(value: str) -> str:
    """Escape LIKE wildcards so a search for "100%" doesn't match everything."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


class SQLiteRepository:
    """Implements the Repository Protocol (storage/base.py)."""

    def __init__(
        self,
        path: str = "./wesh.db",
        *,
        content_offload: bool = False,
        offload_dir: str | None = None,
    ) -> None:
        self.path = path
        # Large content payloads may optionally be offloaded to disk as JSON files
        # (traces/<trace_id>/<span_id>.json) with the row holding a pointer, to
        # keep the DB lean when content capture is on (spec 01 §3.1).
        self.content_offload = content_offload
        self.offload_dir = Path(offload_dir or "./traces")
        # check_same_thread=False: FastAPI may read from a different thread than
        # the agent writer. WAL keeps them from blocking each other.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        apply_pending(self._conn)

    # ------------------------------------------------------------------ #
    # writes
    # ------------------------------------------------------------------ #
    def insert_trace(self, trace: Trace) -> None:
        self._conn.execute(
            """INSERT INTO traces (id, agent_id, status, schema_version, input, output,
                   total_cost_usd, total_tokens, total_duration_ms, span_count,
                   created_at, ended_at, metadata, source)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                trace.id,
                trace.agent_id,
                trace.status.value,
                trace.schema_version,
                _dumps(trace.input),
                _dumps(trace.output),
                trace.total_cost_usd,
                trace.total_tokens,
                trace.total_duration_ms,
                trace.span_count,
                _iso(trace.created_at),
                _iso(trace.ended_at),
                _dumps(trace.metadata),
                trace.source,
            ),
        )
        self._conn.commit()

    def insert_span(self, span: Span) -> None:
        self._conn.execute(
            """INSERT INTO spans (id, trace_id, parent_id, name, type, status, sequence,
                   start_time, end_time, duration_ms, model, provider, input_tokens,
                   output_tokens, reasoning_tokens, cache_read_tokens, cache_write_tokens,
                   cost_usd, finish_reason, tool_name, tool_args,
                   tool_result, retrieved, reasoning, error, attributes)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                span.id,
                span.trace_id,
                span.parent_id,
                span.name,
                span.type.value,
                span.status.value,
                span.sequence,
                _iso(span.start_time),
                _iso(span.end_time),
                span.duration_ms,
                span.model,
                span.provider,
                span.tokens.input_tokens if span.tokens else None,
                span.tokens.output_tokens if span.tokens else None,
                span.tokens.reasoning_tokens if span.tokens else None,
                span.tokens.cache_read_tokens if span.tokens else None,
                span.tokens.cache_write_tokens if span.tokens else None,
                span.cost_usd,
                span.finish_reason,
                span.tool_name,
                _dumps(span.tool_args),
                _dumps(span.tool_result),
                _dumps(span.retrieved),
                span.reasoning,  # dedicated queryable column (migration 003)
                _dumps(span.error),
                _dumps(span.attributes),
            ),
        )
        self._write_content(span)
        # One commit for the span and its content — the whole artefact lands
        # atomically, and the hot write path pays a single fsync, not three.
        self._conn.commit()

    def _write_content(self, span: Span) -> None:
        """Persist the span's prompt/response payloads (migration 004).

        Messages go to `span_messages` one row per message — verbatim object plus
        the derived role/text/tool_name index fields — and the non-message
        payloads to `span_content`. Row ids are deterministic so a re-inserted
        span replaces its content instead of duplicating it.
        """
        offload_path: str | None = None
        if self.content_offload and (
            span.input_messages is not None
            or span.output_messages is not None
            or span.system_instructions is not None
            or span.reasoning is not None
            or span.output_parsed is not None
        ):
            # Write the payload to traces/<trace_id>/<span_id>.json; the DB holds
            # a pointer instead (spec 01 §3.1). Offload exists to keep payloads
            # OUT of the DB, so the message rows below keep only structure (role,
            # tool_name, order) and omit the text/verbatim message — offload
            # trades text search for a lean DB. Reads resolve the file, so span
            # round-trips are unaffected either way.
            dest = self.offload_dir / span.trace_id
            dest.mkdir(parents=True, exist_ok=True)
            file_path = dest / f"{span.id}.json"
            file_path.write_text(
                _dumps(
                    {
                        "input_messages": span.input_messages,
                        "output_messages": span.output_messages,
                        "system_instructions": span.system_instructions,
                        # audit + segmentation views, kept beside the messages
                        "reasoning": span.reasoning,
                        "output_parsed": span.output_parsed,
                    }
                )
            )
            offload_path = str(file_path)

        if (
            offload_path is not None
            or span.system_instructions is not None
            or span.output_parsed is not None
        ):
            self._conn.execute(
                """INSERT OR REPLACE INTO span_content
                       (span_id, trace_id, system_instructions, output_parsed, offload_path)
                   VALUES (?,?,?,?,?)""",
                (
                    span.id,
                    span.trace_id,
                    None if offload_path else span.system_instructions,
                    None if offload_path else _dumps(span.output_parsed),
                    offload_path,
                ),
            )

        rows = []
        for direction, messages in (
            ("input", span.input_messages),
            ("output", span.output_messages),
        ):
            for position, message in enumerate(messages or []):
                role, text, tool_name = describe_message(message)
                rows.append(
                    (
                        f"{span.id}:{direction}:{position}",
                        span.id,
                        span.trace_id,
                        direction,
                        position,
                        role,
                        None if offload_path else text,
                        tool_name,
                        None if offload_path else _dumps(message),
                    )
                )
        if rows:
            self._conn.executemany(
                """INSERT OR REPLACE INTO span_messages
                       (id, span_id, trace_id, direction, position, role, text,
                        tool_name, message)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                rows,
            )

    def bump_trace_rollups(
        self, trace_id: str, *, cost: float, tokens: int, spans: int
    ) -> None:
        self._conn.execute(
            """UPDATE traces
                  SET total_cost_usd = total_cost_usd + ?,
                      total_tokens   = total_tokens + ?,
                      span_count     = span_count + ?
                WHERE id = ?""",
            (cost, tokens, spans, trace_id),
        )
        self._conn.commit()

    def finalize_trace(
        self,
        trace_id: str,
        *,
        status: TraceStatus,
        output: Any,
        total_duration_ms: float,
        ended_at: datetime,
    ) -> None:
        self._conn.execute(
            """UPDATE traces
                  SET status = ?, output = ?, total_duration_ms = ?, ended_at = ?
                WHERE id = ?""",
            (status.value, _dumps(output), total_duration_ms, _iso(ended_at), trace_id),
        )
        self._conn.commit()

    def finalize_status(self, trace_id: str, status: TraceStatus) -> None:
        self._conn.execute(
            "UPDATE traces SET status = ? WHERE id = ?", (status.value, trace_id)
        )
        self._conn.commit()

    def _agent_of(self, trace_id: str) -> str | None:
        """Resolve a trace's agent for the denormalized aggregate key (D17).

        One indexed read per *trace*, in the finalize path — not per artefact on
        the caller's hot path, which is why spans are excluded from this rule.
        """
        row = self._conn.execute(
            "SELECT agent_id FROM traces WHERE id = ?", (trace_id,)
        ).fetchone()
        return row["agent_id"] if row else None

    def save_contract_results(
        self, trace_id: str, results: list[ContractResult]
    ) -> None:
        now = _iso(utcnow())
        agent_id = self._agent_of(trace_id)
        self._conn.executemany(
            """INSERT INTO contract_results
                   (id, trace_id, agent_id, contract_name, passed, failure_reason,
                    span_id, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            [
                (
                    new_ulid(),
                    trace_id,
                    agent_id,
                    r.contract_name,
                    1 if r.passed else 0,
                    r.failure_reason,
                    r.span_id,
                    now,
                )
                for r in results
            ],
        )
        self._conn.commit()

    def save_ledger_findings(
        self, trace_id: str, findings: list[LedgerFinding]
    ) -> None:
        now = _iso(utcnow())
        agent_id = self._agent_of(trace_id)
        self._conn.executemany(
            """INSERT INTO ledger_findings
                   (id, trace_id, agent_id, kind, span_id, detail, severity, verdict,
                    impact_cost_usd, impact_duration_ms, impact_tokens, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    new_ulid(),
                    trace_id,
                    agent_id,
                    f.kind,
                    f.span_id,
                    _dumps(f.detail),
                    f.severity,
                    _dumps(f.verdict.model_dump() if f.verdict else None),
                    f.impact.cost_usd if f.impact else None,
                    f.impact.duration_ms if f.impact else None,
                    f.impact.tokens if f.impact else None,
                    now,
                )
                for f in findings
            ],
        )
        self._conn.commit()

    # ------------------------------------------------------------------ #
    # reads
    # ------------------------------------------------------------------ #
    def _row_to_trace(self, row: sqlite3.Row) -> Trace:
        return Trace(
            id=row["id"],
            agent_id=row["agent_id"],
            status=TraceStatus(row["status"]),
            schema_version=row["schema_version"],
            input=_loads(row["input"]),
            output=_loads(row["output"]),
            total_cost_usd=row["total_cost_usd"],
            total_tokens=row["total_tokens"],
            total_duration_ms=row["total_duration_ms"],
            span_count=row["span_count"],
            created_at=_dt(row["created_at"]),
            ended_at=_dt(row["ended_at"]),
            metadata=_loads(row["metadata"]) or {},
            source=row["source"],
            contract_results=self.get_contract_results(row["id"]),
            ledger_findings=self.get_ledger_findings(row["id"]),
        )

    @staticmethod
    def _read_offload(path: str) -> dict:
        """Load an offloaded content payload; a missing/corrupt file degrades to
        empty rather than failing the whole read."""
        try:
            return _loads(Path(path).read_text()) or {}
        except (OSError, ValueError):
            return {}

    def _load_messages(self, span_ids: list[str]) -> dict[str, dict[str, list]]:
        """Fetch every message for these spans in one pass, grouped
        span_id -> direction -> ordered messages (avoids a query per span)."""
        grouped: dict[str, dict[str, list]] = {}
        for start in range(0, len(span_ids), _ID_CHUNK):
            chunk = span_ids[start : start + _ID_CHUNK]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"""SELECT span_id, direction, message FROM span_messages
                     WHERE span_id IN ({placeholders})
                     ORDER BY span_id, direction, position""",
                chunk,
            ).fetchall()
            for r in rows:
                by_direction = grouped.setdefault(r["span_id"], {})
                by_direction.setdefault(r["direction"], []).append(_loads(r["message"]))
        return grouped

    def _row_to_span(
        self, row: sqlite3.Row, messages: dict[str, list] | None = None
    ) -> Span:
        keys = row.keys()
        messages = messages or {}
        content: dict = {}
        has_content_row = "c_span_id" in keys and row["c_span_id"] is not None

        if has_content_row or messages:
            # Post-004 layout: messages come from span_messages, the rest from
            # span_content (or from the offload file when the payload is on disk).
            offload_path = row["c_offload_path"] if "c_offload_path" in keys else None
            if offload_path:
                content = self._read_offload(offload_path)
            else:
                content = {
                    "input_messages": messages.get("input"),
                    "output_messages": messages.get("output"),
                    "system_instructions": row["c_system_instructions"],
                    "output_parsed": _loads(row["c_output_parsed"]),
                }
        elif "content" in keys and row["content"] is not None:
            # Pre-004 row the backfill did not reach — read the legacy blob. It is
            # decoded defensively: migration 005 skips a corrupt blob rather than
            # failing the upgrade, so a read must not be the thing that explodes on
            # one either. A bad blob costs that span its content, nothing more.
            content = _loads_or_empty(row["content"])
            if "_offload" in content:
                content = self._read_offload(content["_offload"])

        tokens = None
        if any(
            row[k] is not None
            for k in (
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
            )
        ):
            tokens = TokenUsage(
                input_tokens=row["input_tokens"] or 0,
                output_tokens=row["output_tokens"] or 0,
                reasoning_tokens=row["reasoning_tokens"],
                cache_read_tokens=row["cache_read_tokens"],
                cache_write_tokens=row["cache_write_tokens"],
            )
        return Span(
            id=row["id"],
            trace_id=row["trace_id"],
            parent_id=row["parent_id"],
            name=row["name"],
            type=SpanType(row["type"]),
            status=SpanStatus(row["status"]),
            sequence=row["sequence"],
            start_time=_dt(row["start_time"]),
            end_time=_dt(row["end_time"]),
            duration_ms=row["duration_ms"],
            model=row["model"],
            provider=row["provider"],
            tokens=tokens,
            cost_usd=row["cost_usd"],
            finish_reason=row["finish_reason"],
            tool_name=row["tool_name"],
            tool_args=_loads(row["tool_args"]),
            tool_result=_loads(row["tool_result"]),
            retrieved=_loads(row["retrieved"]),
            input_messages=content.get("input_messages"),
            output_messages=content.get("output_messages"),
            system_instructions=content.get("system_instructions"),
            # Prefer the dedicated column; fall back to the payload for rows
            # written before migration 003. Column key exists once 003 is applied.
            reasoning=(
                row["reasoning"]
                if "reasoning" in row.keys() and row["reasoning"] is not None
                else content.get("reasoning")
            ),
            output_parsed=content.get("output_parsed"),
            error=_loads(row["error"]),
            attributes=_loads(row["attributes"]) or {},
        )

    def get_trace(self, trace_id: str) -> Trace | None:
        row = self._conn.execute(
            "SELECT * FROM traces WHERE id = ?", (trace_id,)
        ).fetchone()
        return self._row_to_trace(row) if row else None

    def _rows_to_spans(self, rows: list[sqlite3.Row]) -> list[Span]:
        by_span = self._load_messages([r["id"] for r in rows])
        return [self._row_to_span(r, by_span.get(r["id"])) for r in rows]

    def get_spans(self, trace_id: str) -> list[Span]:
        rows = self._conn.execute(
            f"{_SPAN_SELECT} WHERE s.trace_id = ? ORDER BY s.sequence", (trace_id,)
        ).fetchall()
        return self._rows_to_spans(rows)

    def list_traces(
        self,
        *,
        agent_id: str | None = None,
        status: TraceStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Trace]:
        clauses: list[str] = []
        params: list[Any] = []
        if agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        rows = self._conn.execute(
            f"SELECT * FROM traces {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params,
        ).fetchall()
        return [self._row_to_trace(r) for r in rows]

    def query_spans(
        self,
        *,
        tool_name: str | None = None,
        type: SpanType | None = None,
    ) -> list[Span]:
        clauses: list[str] = []
        params: list[Any] = []
        if tool_name is not None:
            clauses.append("s.tool_name = ?")
            params.append(tool_name)
        if type is not None:
            clauses.append("s.type = ?")
            params.append(type.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"{_SPAN_SELECT} {where} ORDER BY s.trace_id, s.sequence", params
        ).fetchall()
        return self._rows_to_spans(rows)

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
        """Search captured prompts/responses (migration 004).

        `contains` is a case-insensitive substring match over the flattened text
        of each message — enough for "which calls mentioned REF-9" without
        needing full-text search infrastructure.
        """
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("trace_id", trace_id),
            ("span_id", span_id),
            ("direction", direction),
            ("role", role),
        ):
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)
        if contains:
            clauses.append("text LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(contains)}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self._conn.execute(
            f"""SELECT * FROM span_messages {where}
                 ORDER BY trace_id, span_id, direction, position
                 LIMIT ?""",
            params,
        ).fetchall()
        return [
            MessageRecord(
                span_id=r["span_id"],
                trace_id=r["trace_id"],
                direction=r["direction"],
                position=r["position"],
                role=r["role"],
                text=r["text"],
                tool_name=r["tool_name"],
                message=_loads(r["message"]),
            )
            for r in rows
        ]

    def get_contract_results(self, trace_id: str) -> list[ContractResult]:
        rows = self._conn.execute(
            "SELECT * FROM contract_results WHERE trace_id = ? ORDER BY created_at",
            (trace_id,),
        ).fetchall()
        return [
            ContractResult(
                contract_name=r["contract_name"],
                passed=bool(r["passed"]),
                failure_reason=r["failure_reason"],
                span_id=r["span_id"],
            )
            for r in rows
        ]

    def get_ledger_findings(self, trace_id: str) -> list[LedgerFinding]:
        rows = self._conn.execute(
            "SELECT * FROM ledger_findings WHERE trace_id = ? ORDER BY created_at",
            (trace_id,),
        ).fetchall()
        findings: list[LedgerFinding] = []
        for r in rows:
            verdict_data = _loads(r["verdict"])
            keys = r.keys()
            impact = None
            if "impact_cost_usd" in keys and any(
                r[k] is not None
                for k in ("impact_cost_usd", "impact_duration_ms", "impact_tokens")
            ):
                impact = FindingImpact(
                    cost_usd=r["impact_cost_usd"],
                    duration_ms=r["impact_duration_ms"],
                    tokens=r["impact_tokens"],
                )
            findings.append(
                LedgerFinding(
                    kind=r["kind"],
                    span_id=r["span_id"],
                    detail=_loads(r["detail"]) or {},
                    severity=r["severity"] or "warn",
                    verdict=Verdict(**verdict_data) if verdict_data else None,
                    impact=impact,
                )
            )
        return findings

    # ------------------------------------------------------------------ #
    # aggregates (spec 05 §3.3) — GROUP BY over the denormalized keys
    # ------------------------------------------------------------------ #
    @staticmethod
    def _window(
        agent_id: str | None, since: datetime | None, until: datetime | None
    ) -> tuple[str, list[Any]]:
        """Shared agent/time predicate. Timestamps are ISO-8601 text, which sorts
        lexicographically in the same order it sorts chronologically, so plain
        comparison works without a date function."""
        clauses: list[str] = []
        params: list[Any] = []
        if agent_id is not None:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(_iso(since))
        if until is not None:
            clauses.append("created_at < ?")
            params.append(_iso(until))
        return (f"WHERE {' AND '.join(clauses)}" if clauses else ""), params

    def finding_stats(
        self,
        *,
        agent_id: str | None = None,
        kind_prefix: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[FindingStat]:
        where, params = self._window(agent_id, since, until)
        if kind_prefix:
            joiner = "AND" if where else "WHERE"
            where = f"{where} {joiner} kind LIKE ? ESCAPE '\\'"
            params.append(f"{_escape_like(kind_prefix)}%")
        params.append(limit)
        rows = self._conn.execute(
            f"""SELECT kind,
                       MAX(CASE severity WHEN 'error' THEN 2 WHEN 'warn' THEN 1
                                         ELSE 0 END)      AS sev_rank,
                       COUNT(*)                            AS count,
                       COUNT(DISTINCT trace_id)            AS traces_affected,
                       SUM(COALESCE(impact_cost_usd, 0))   AS cost_usd,
                       SUM(COALESCE(impact_duration_ms, 0)) AS duration_ms,
                       SUM(COALESCE(impact_tokens, 0))     AS tokens
                  FROM ledger_findings {where}
                 GROUP BY kind
                 ORDER BY cost_usd DESC, count DESC, kind ASC
                 LIMIT ?""",
            params,
        ).fetchall()
        return [
            FindingStat(
                kind=r["kind"],
                severity=_SEVERITY_BY_RANK.get(r["sev_rank"], "warn"),
                count=r["count"],
                traces_affected=r["traces_affected"],
                cost_usd=r["cost_usd"] or 0.0,
                duration_ms=r["duration_ms"] or 0.0,
                tokens=r["tokens"] or 0,
            )
            for r in rows
        ]

    def contract_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ContractStat]:
        where, params = self._window(agent_id, since, until)
        params.append(limit)
        rows = self._conn.execute(
            f"""SELECT contract_name,
                       COUNT(*)                         AS runs,
                       SUM(CASE WHEN passed = 0 THEN 1 ELSE 0 END) AS failures
                  FROM contract_results {where}
                 GROUP BY contract_name
                 ORDER BY failures DESC, runs DESC, contract_name ASC
                 LIMIT ?""",
            params,
        ).fetchall()
        return [
            ContractStat(
                contract_name=r["contract_name"],
                runs=r["runs"],
                failures=r["failures"] or 0,
            )
            for r in rows
        ]

    def trace_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> TraceStats:
        where, params = self._window(agent_id, since, until)
        rows = self._conn.execute(
            f"""SELECT status,
                       COUNT(*)                              AS traces,
                       SUM(COALESCE(total_cost_usd, 0))      AS cost_usd,
                       SUM(COALESCE(total_tokens, 0))        AS tokens,
                       SUM(COALESCE(total_duration_ms, 0))   AS duration_ms
                  FROM traces {where}
                 GROUP BY status""",
            params,
        ).fetchall()
        stats = TraceStats()
        for r in rows:
            stats.traces += r["traces"]
            stats.by_status[r["status"]] = r["traces"]
            stats.cost_usd += r["cost_usd"] or 0.0
            stats.tokens += r["tokens"] or 0
            stats.duration_ms += r["duration_ms"] or 0.0
        return stats

    def model_stats(
        self,
        *,
        agent_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 50,
    ) -> list[ModelStat]:
        # Spans carry no agent_id (D17 — they are hot-path), so the agent filter
        # joins to traces on its primary key. The join is added only when asked
        # for, so the common unfiltered rollup stays a single-table scan.
        clauses: list[str] = []
        params: list[Any] = []
        join = ""
        if agent_id is not None:
            join = "JOIN traces t ON t.id = s.trace_id"
            clauses.append("t.agent_id = ?")
            params.append(agent_id)
        if since is not None:
            clauses.append("s.start_time >= ?")
            params.append(_iso(since))
        if until is not None:
            clauses.append("s.start_time < ?")
            params.append(_iso(until))
        clauses.append("(s.model IS NOT NULL OR s.provider IS NOT NULL)")
        where = f"WHERE {' AND '.join(clauses)}"
        params.append(limit)
        rows = self._conn.execute(
            f"""SELECT s.provider, s.model,
                       COUNT(*)                                AS spans,
                       SUM(COALESCE(s.input_tokens, 0))        AS input_tokens,
                       SUM(COALESCE(s.output_tokens, 0))       AS output_tokens,
                       SUM(COALESCE(s.reasoning_tokens, 0))    AS reasoning_tokens,
                       SUM(COALESCE(s.cache_read_tokens, 0))   AS cache_read_tokens,
                       SUM(COALESCE(s.cache_write_tokens, 0))  AS cache_write_tokens,
                       SUM(COALESCE(s.cost_usd, 0))            AS cost_usd,
                       SUM(COALESCE(s.duration_ms, 0))         AS duration_ms
                  FROM spans s {join} {where}
                 GROUP BY s.provider, s.model
                 ORDER BY cost_usd DESC, spans DESC, s.model ASC
                 LIMIT ?""",
            params,
        ).fetchall()
        return [
            ModelStat(
                provider=r["provider"],
                model=r["model"],
                spans=r["spans"],
                input_tokens=r["input_tokens"] or 0,
                output_tokens=r["output_tokens"] or 0,
                reasoning_tokens=r["reasoning_tokens"] or 0,
                cache_read_tokens=r["cache_read_tokens"] or 0,
                cache_write_tokens=r["cache_write_tokens"] or 0,
                cost_usd=r["cost_usd"] or 0.0,
                duration_ms=r["duration_ms"] or 0.0,
            )
            for r in rows
        ]

    def list_agents(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT agent_id FROM traces ORDER BY agent_id"
        ).fetchall()
        return [r["agent_id"] for r in rows]

    def close(self) -> None:
        self._conn.close()
