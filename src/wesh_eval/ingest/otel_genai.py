"""OTel GenAI adapter (spec 02 §2, §2.2).

Consumes OTel GenAI semantic-convention spans. Covers any OTel-instrumented
framework/agent (LangGraph, CrewAI, OpenAI Agents SDK, AutoGen, MS Agent
Framework, VS Code Copilot, Codex, Claude Code).

Normative attribute mapping (spec 02 §2.2):
    gen_ai.request.model             -> Span.model
    gen_ai.usage.input_tokens        -> Span.tokens.input_tokens
    gen_ai.usage.output_tokens       -> Span.tokens.output_tokens
    gen_ai.response.finish_reasons   -> Span.finish_reason
    gen_ai.system_instructions       -> Span.system_instructions
    gen_ai.input.messages            -> Span.input_messages
    gen_ai.output.messages           -> Span.output_messages
    span parent_span_id              -> Span.parent_id
    span start/end                   -> Span.start_time/end_time (+duration_ms)
    unmapped attrs                   -> Span.attributes (lossless passthrough)
"""

from __future__ import annotations

from typing import Any

from .._util import new_ulid
from ..models import Span, TokenUsage, Trace, TraceStatus
from ._normalize import (
    compute_duration_ms,
    first_present,
    parse_time,
    span_type_from_name,
    status_from,
)

# Attribute keys we explicitly map — everything else is passthrough.
_MAPPED_KEYS = {
    "gen_ai.request.model",
    "gen_ai.usage.input_tokens",
    "gen_ai.usage.output_tokens",
    "gen_ai.usage.prompt_tokens",
    "gen_ai.usage.completion_tokens",
    "gen_ai.usage.reasoning_tokens",
    "gen_ai.usage.output_tokens.reasoning",
    "gen_ai.usage.cache_read_input_tokens",
    "gen_ai.usage.cached_tokens",
    "gen_ai.usage.cache_read_tokens",
    "gen_ai.usage.cache_creation_input_tokens",
    "gen_ai.usage.cache_write_tokens",
    "gen_ai.response.finish_reasons",
    "gen_ai.response.finish_reason",
    "gen_ai.system_instructions",
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system",
    "gen_ai.provider.name",
    "gen_ai.tool.name",
    "gen_ai.tool.arguments",
    "gen_ai.tool.result",
}


def _span_list(payload: Any) -> list[dict] | None:
    """Extract a list of raw span dicts from common OTel export envelopes."""
    if isinstance(payload, list):
        return payload if all(isinstance(x, dict) for x in payload) else None
    if isinstance(payload, dict):
        for key in ("spans", "resourceSpans", "batch", "data"):
            if key in payload and isinstance(payload[key], list):
                return _flatten_spans(payload[key])
        # a single span dict
        if "name" in payload and ("attributes" in payload or "context" in payload):
            return [payload]
    return None


def _flatten_spans(items: list) -> list[dict]:
    """Handle nested resourceSpans -> scopeSpans -> spans, or a flat list."""
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if "name" in item and "attributes" in item:
            out.append(item)
            continue
        for scope in item.get("scopeSpans", []) or item.get("instrumentationLibrarySpans", []):
            out.extend(scope.get("spans", []))
    return out


def _attrs(raw: dict) -> dict:
    """OTel attributes may be a flat dict or a list of {key, value} pairs."""
    attributes = raw.get("attributes", {})
    if isinstance(attributes, dict):
        return dict(attributes)
    result: dict = {}
    if isinstance(attributes, list):
        for kv in attributes:
            if isinstance(kv, dict) and "key" in kv:
                val = kv.get("value")
                if isinstance(val, dict):
                    # OTLP AnyValue: {"stringValue": ...} etc — take first present.
                    val = next(iter(val.values()), None)
                result[kv["key"]] = val
    return result


def _span_ids(raw: dict) -> tuple[str, str | None]:
    ctx = raw.get("context") or {}
    span_id = (
        raw.get("span_id")
        or raw.get("spanId")
        or ctx.get("span_id")
        or ctx.get("spanId")
        or new_ulid()
    )
    parent = (
        raw.get("parent_id")
        or raw.get("parent_span_id")
        or raw.get("parentSpanId")
        or None
    )
    return str(span_id), (str(parent) if parent else None)


class OTelGenAIAdapter:
    source_name = "ingest:otel"

    def detect(self, payload: Any) -> bool:
        spans = _span_list(payload)
        if not spans:
            return False
        # OTel GenAI is identified by gen_ai.* attributes on at least one span.
        for raw in spans:
            attrs = _attrs(raw)
            if any(str(k).startswith("gen_ai.") for k in attrs):
                return True
        return False

    def to_trace(self, payload: Any) -> tuple[Trace, list[Span]]:
        raw_spans = _span_list(payload) or []
        spans: list[Span] = []
        trace_id_src = None

        for i, raw in enumerate(sorted(raw_spans, key=_start_key)):
            attrs = _attrs(raw)
            name = raw.get("name", "span")
            span_id, parent_id = _span_ids(raw)
            trace_id_src = trace_id_src or raw.get("trace_id") or raw.get("traceId")

            start = parse_time(first_present(raw, "start_time", "startTimeUnixNano", "start"))
            end = parse_time(first_present(raw, "end_time", "endTimeUnixNano", "end"))

            in_tok = first_present(
                attrs, "gen_ai.usage.input_tokens", "gen_ai.usage.prompt_tokens", default=0
            )
            out_tok = first_present(
                attrs, "gen_ai.usage.output_tokens", "gen_ai.usage.completion_tokens", default=0
            )
            # Per-call breakdown — best-effort across the conventions emitters use
            # (no single stable OTel key yet). Preserved when present.
            reasoning_tok = first_present(
                attrs,
                "gen_ai.usage.reasoning_tokens",
                "gen_ai.usage.output_tokens.reasoning",
            )
            cache_read = first_present(
                attrs,
                "gen_ai.usage.cache_read_input_tokens",
                "gen_ai.usage.cached_tokens",
                "gen_ai.usage.cache_read_tokens",
            )
            cache_write = first_present(
                attrs,
                "gen_ai.usage.cache_creation_input_tokens",
                "gen_ai.usage.cache_write_tokens",
            )
            # Taken as emitted. The live adapters normalize input_tokens to mean
            # *uncached* input (D20), but here we cannot: the OTel GenAI convention
            # does not state whether cache reads are counted inside
            # gen_ai.usage.input_tokens, and the attribute names alone are too weak
            # a discriminator to guess from. Ingested spans therefore inherit
            # whatever convention their emitter used — a known limit (spec 05 §4.1),
            # preferable to silently mangling someone else's counts.
            tokens = None
            if in_tok or out_tok or reasoning_tok or cache_read or cache_write:
                tokens = TokenUsage(
                    input_tokens=int(in_tok or 0),
                    output_tokens=int(out_tok or 0),
                    reasoning_tokens=int(reasoning_tok) if reasoning_tok is not None else None,
                    cache_read_tokens=int(cache_read) if cache_read is not None else None,
                    cache_write_tokens=int(cache_write) if cache_write is not None else None,
                )

            finish = first_present(
                attrs, "gen_ai.response.finish_reasons", "gen_ai.response.finish_reason"
            )
            if isinstance(finish, list):
                finish = finish[0] if finish else None

            passthrough = {k: v for k, v in attrs.items() if k not in _MAPPED_KEYS}

            status_val = (
                (raw.get("status") or {}).get("code")
                if isinstance(raw.get("status"), dict)
                else raw.get("status")
            )
            span_kwargs: dict[str, Any] = dict(
                id=span_id,
                trace_id="",  # set after trace id is known
                parent_id=parent_id,
                name=name,
                type=span_type_from_name(name, attrs),
                status=status_from(status_val),
                end_time=end,
                duration_ms=compute_duration_ms(start, end),
                model=attrs.get("gen_ai.request.model"),
                provider=first_present(attrs, "gen_ai.provider.name", "gen_ai.system"),
                tokens=tokens,
                finish_reason=finish,
                tool_name=attrs.get("gen_ai.tool.name"),
                tool_args=_maybe(attrs.get("gen_ai.tool.arguments")),
                tool_result=_maybe(attrs.get("gen_ai.tool.result")),
                input_messages=_as_messages(attrs.get("gen_ai.input.messages")),
                output_messages=_as_messages(attrs.get("gen_ai.output.messages")),
                system_instructions=attrs.get("gen_ai.system_instructions"),
                attributes=passthrough,
                sequence=i,
            )
            if start is not None:
                span_kwargs["start_time"] = start
            span = Span(**span_kwargs)
            spans.append(span)

        trace_id = str(trace_id_src or new_ulid())
        for s in spans:
            s.trace_id = trace_id

        root = next((s for s in spans if s.parent_id is None), None)
        trace = Trace(
            id=trace_id,
            agent_id=(root.name if root else "otel-agent"),
            status=TraceStatus.OK,
            source=self.source_name,
        )
        return trace, spans


def _start_key(raw: dict):
    t = parse_time(first_present(raw, "start_time", "startTimeUnixNano", "start"))
    return t.timestamp() if t else 0.0


def _maybe(value: Any) -> Any:
    """Parse a JSON string into a dict/list if it looks like one; else return as-is."""
    if isinstance(value, str):
        import json

        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _as_messages(value: Any) -> list[dict] | None:
    value = _maybe(value)
    if value is None:
        return None
    if isinstance(value, list):
        return [m for m in value if isinstance(m, dict)] or None
    if isinstance(value, dict):
        return [value]
    return None
