"""Normalized Trace/Span data model — the pivot (spec 01, 03).

Every ingestion surface produces these; every downstream component consumes only
these. Representation is Pydantic v2 for validation + JSON (de)serialization +
FastAPI reuse (spec 01 §1).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from ._util import new_ulid, utcnow

# Current storage schema version (spec 01 §4). Migrations bump this.
SCHEMA_VERSION = 3


# --------------------------------------------------------------------------- #
# Enums (spec 01 §1.1)
# --------------------------------------------------------------------------- #
class SpanType(str, Enum):
    INVOKE_AGENT = "invoke_agent"  # root of a trajectory
    CHAT = "chat"  # one LLM call
    EXECUTE_TOOL = "execute_tool"  # one tool invocation
    RETRIEVAL = "retrieval"  # vector/db fetch (evidence source)
    DECISION = "decision"  # branch/plan step (optional)


class SpanStatus(str, Enum):
    OK = "ok"
    ERROR = "error"


class TraceStatus(str, Enum):
    RUNNING = "running"  # created, not yet ended (D3)
    OK = "ok"
    ERROR = "error"
    CONTRACT_VIOLATION = "contract_violation"


# --------------------------------------------------------------------------- #
# Span (spec 01 §1.2)
# --------------------------------------------------------------------------- #
class TokenUsage(BaseModel):
    input_tokens: int = 0  # gen_ai.usage.input_tokens
    output_tokens: int = 0  # gen_ai.usage.output_tokens

    # Per-call breakdown (spec-extension). All nullable — not every provider
    # supplies each field:
    #   reasoning_tokens  — OpenAI completion_tokens_details.reasoning_tokens.
    #                       Anthropic/Bedrock do NOT expose a count (thinking is
    #                       folded into output_tokens), so it stays None there.
    #   cache_read_tokens — OpenAI prompt_tokens_details.cached_tokens /
    #                       Anthropic cache_read_input_tokens /
    #                       Bedrock usage.cacheReadInputTokens.
    #   cache_write_tokens— Anthropic cache_creation_input_tokens /
    #                       Bedrock usage.cacheWriteInputTokens (OpenAI: None).
    reasoning_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class Span(BaseModel):
    id: str = Field(default_factory=new_ulid)  # stable id (ULID)
    trace_id: str
    parent_id: str | None = None  # None for root
    name: str
    type: SpanType
    status: SpanStatus = SpanStatus.OK

    start_time: datetime = Field(default_factory=utcnow)
    end_time: datetime | None = None
    duration_ms: float | None = None  # derived on completion

    # chat (LLM) spans
    model: str | None = None  # gen_ai.request.model
    provider: str | None = None
    tokens: TokenUsage | None = None
    cost_usd: float | None = None  # computed from price table (02 §4)
    finish_reason: str | None = None  # gen_ai.response.finish_reasons

    # execute_tool spans
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_result: Any | None = None

    # content (capture ON by default; disable via config — 02 §5)
    input_messages: list[dict] | None = None  # gen_ai.input.messages
    output_messages: list[dict] | None = None  # gen_ai.output.messages
    system_instructions: str | None = None  # gen_ai.system_instructions

    # per-call audit + mixed-content segmentation (spec-extension):
    #   reasoning      — verbatim chain-of-thought / thinking text the model
    #                    returned (Anthropic thinking blocks, Bedrock
    #                    reasoningContent, or text stripped from <thinking> tags).
    #   output_parsed  — the parsed final answer when structured (dict/list from
    #                    JSON in the response); None when the answer is prose.
    # We keep the raw response verbatim (output_messages / attributes.raw_response)
    # AND these derived views side by side — never destructively transformed.
    reasoning: str | None = None
    output_parsed: Any | None = None

    # retrieval spans (evidence sources for the ledger, 03)
    retrieved: list[dict] | None = None  # [{id, text, score, source}]

    error: dict | None = None  # {type, message, stack?}
    attributes: dict[str, Any] = Field(default_factory=dict)  # passthrough raw attrs
    sequence: int = 0  # monotonic order within a trace

    def finalize(self) -> None:
        """Derive end_time/duration on completion if not already set."""
        if self.end_time is None:
            self.end_time = utcnow()
        if self.duration_ms is None:
            delta = self.end_time - self.start_time
            self.duration_ms = delta.total_seconds() * 1000.0


# --------------------------------------------------------------------------- #
# Message record (spec 01 §3.1 — content is stored normalized, one row per
# message, so prompts/responses are a queryable dimension and not an opaque blob)
# --------------------------------------------------------------------------- #
class MessageRecord(BaseModel):
    """One captured prompt or response message, as stored and searched.

    `message` is the verbatim object exactly as captured; `role`/`text`/`tool_name`
    are derived views over it for filtering. When content is offloaded to disk
    (storage.content_offload) `message` and `text` are None — offload deliberately
    keeps payloads out of the DB, so structure stays searchable but text does not.
    Reading the span itself still returns the full payload either way.
    """

    span_id: str
    trace_id: str
    direction: str  # "input" (prompt) | "output" (response)
    position: int  # order within that direction
    role: str | None = None
    text: str | None = None  # flattened, searchable
    tool_name: str | None = None  # tool called or answered, when any
    message: dict[str, Any] | None = None  # verbatim


# --------------------------------------------------------------------------- #
# Trace (spec 01 §1.3)
# --------------------------------------------------------------------------- #
class Trace(BaseModel):
    id: str = Field(default_factory=new_ulid)  # ULID
    agent_id: str
    status: TraceStatus = TraceStatus.RUNNING
    schema_version: int = SCHEMA_VERSION

    input: Any | None = None
    output: Any | None = None

    # rollups — updated incrementally as spans land, finalized on end
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    total_duration_ms: float | None = None
    span_count: int = 0

    created_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime | None = None

    # populated on end_trace (D4)
    contract_results: list["ContractResult"] = Field(default_factory=list)
    ledger_findings: list["LedgerFinding"] = Field(default_factory=list)

    metadata: dict[str, Any] = Field(default_factory=dict)  # git sha, env, run label
    source: str = "inline"  # "inline" | "ingest:otel" | "ingest:openinference" | "live"


# --------------------------------------------------------------------------- #
# Contract results (spec 03 §1.2)
# --------------------------------------------------------------------------- #
class ContractResult(BaseModel):
    contract_name: str
    passed: bool
    failure_reason: str | None = None  # human-readable: what & where
    span_id: str | None = None  # the span that violated it (debugger hook)


class ContractReport(BaseModel):
    trace_id: str
    results: list[ContractResult] = Field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(not r.passed for r in self.results)

    @property
    def violations(self) -> list[ContractResult]:
        return [r for r in self.results if not r.passed]

    def render(self) -> str:
        """CLI/CI-friendly text summary."""
        lines = [f"Contract report for trace {self.trace_id}:"]
        for r in self.results:
            mark = "PASS" if r.passed else "FAIL"
            line = f"  [{mark}] {r.contract_name}"
            if not r.passed and r.failure_reason:
                line += f" — {r.failure_reason}"
                if r.span_id:
                    line += f" (span {r.span_id})"
            lines.append(line)
        n_fail = len(self.violations)
        lines.append(
            f"{len(self.results)} contracts, {n_fail} failed."
            if self.results
            else "No contracts evaluated."
        )
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Evidence ledger findings & verdicts (spec 03 §2.7)
# --------------------------------------------------------------------------- #
class Verdict(BaseModel):
    label: str  # "supported" | "contradicted" | "unsupported" (NLI)
    source: str  # "invariant" | "provenance" | "nli"
    authority: str  # "verdict" (structured/invariant) | "suggestion" (nli)
    confidence: float | None = None  # None for deterministic; score for NLI


class FindingImpact(BaseModel):
    """What fixing a finding would have returned on this run (spec 05 §2).

    Set only for waste-class findings — the efficiency/harness kinds where the
    wasted resources are identifiable. Correctness findings (invariant violations,
    fabricated values) leave this None: pricing a correctness bug would be an
    invented number, and they are ranked by `severity` instead.
    """

    cost_usd: float | None = None
    duration_ms: float | None = None
    tokens: int | None = None


class LedgerFinding(BaseModel):
    kind: str  # "invariant_violation" | "fabricated_value" | "nli_unsupported"
    #            | "efficiency:*" | "unused_retrieval" | "harness:*" | ...
    span_id: str | None = None
    detail: dict = Field(default_factory=dict)
    severity: str = "warn"  # findings inform; invariant violations may gate via contracts
    verdict: Verdict | None = None
    impact: FindingImpact | None = None  # spec 05 §2 — recoverable resources


# --------------------------------------------------------------------------- #
# Regression report (spec 03 §5)
# --------------------------------------------------------------------------- #
class RegressionReport(BaseModel):
    baseline_id: str
    current_id: str
    new_contract_failures: list[ContractResult] = Field(default_factory=list)
    fixed: list[str] = Field(default_factory=list)
    cost_delta_usd: float = 0.0
    duration_delta_ms: float = 0.0
    token_delta: int = 0
    new_findings: list[LedgerFinding] = Field(default_factory=list)
    span_diff: list[dict] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Aggregates (spec 05 §3) — cross-trace rollups. Every field is a count or a sum
# over data already captured; nothing here is scored, inferred, or judged.
# --------------------------------------------------------------------------- #
class FindingStat(BaseModel):
    """One finding kind, aggregated over a window: how often, and what it costs."""

    kind: str
    severity: str = "warn"  # most severe occurrence seen for this kind
    count: int = 0
    traces_affected: int = 0
    cost_usd: float = 0.0  # summed impact
    duration_ms: float = 0.0
    tokens: int = 0


class ContractStat(BaseModel):
    """One contract, aggregated: how often it ran and how often it failed."""

    contract_name: str
    runs: int = 0
    failures: int = 0

    @property
    def failure_rate(self) -> float:
        return self.failures / self.runs if self.runs else 0.0


class TraceStats(BaseModel):
    """Fleet-level rollup for an agent/window.

    Totals and means only — no percentiles, because SQLite has no native
    percentile function and emulating it client-side for one backend but not the
    other would break parity (spec 05 §3.4, D19).
    """

    traces: int = 0
    by_status: dict[str, int] = Field(default_factory=dict)
    cost_usd: float = 0.0
    tokens: int = 0
    duration_ms: float = 0.0  # total

    @property
    def mean_cost_usd(self) -> float:
        return self.cost_usd / self.traces if self.traces else 0.0

    @property
    def mean_duration_ms(self) -> float:
        return self.duration_ms / self.traces if self.traces else 0.0


class ModelStat(BaseModel):
    """Per-model token/cost rollup — the input to cache and spend analysis."""

    provider: str | None = None
    model: str | None = None
    spans: int = 0
    input_tokens: int = 0  # uncached input (D20)
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: float = 0.0

    @property
    def prompt_tokens(self) -> int:
        """Total prompt size. `input_tokens` excludes cache reads on every
        provider (D20), so the whole prompt is the two added."""
        return self.input_tokens + self.cache_read_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        """Share of prompt tokens served from cache; None when nothing was sent."""
        total = self.prompt_tokens
        return self.cache_read_tokens / total if total else None


# Resolve forward references (Trace references ContractResult/LedgerFinding).
Trace.model_rebuild()
