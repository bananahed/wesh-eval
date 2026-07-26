"""OpenInference adapter (spec 02 §2).

Consumes OpenInference spans (Arize's spec). OpenInference uses its own attribute
namespace (openinference.span.kind, llm.*, tool.*, retrieval.*, input.value,
output.value). We map those into the same normalized Span; unmapped attrs are
preserved in Span.attributes (lossless).
"""

from __future__ import annotations

import json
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
from .otel_genai import _attrs, _span_ids, _span_list, _start_key

_MAPPED_PREFIXES = ("llm.", "tool.", "retrieval.", "input.", "output.", "openinference.")
_MAPPED_KEYS = {
    "llm.model_name",
    "llm.token_count.prompt",
    "llm.token_count.completion",
    "llm.provider",
    "tool.name",
    "tool.parameters",
    "input.value",
    "output.value",
    "openinference.span.kind",
}


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _messages(value: Any) -> list[dict] | None:
    value = _maybe_json(value)
    if isinstance(value, list):
        return [m for m in value if isinstance(m, dict)] or None
    if isinstance(value, dict):
        return [value]
    if isinstance(value, str) and value:
        return [{"role": "user", "content": value}]
    return None


class OpenInferenceAdapter:
    source_name = "ingest:openinference"

    def detect(self, payload: Any) -> bool:
        spans = _span_list(payload)
        if not spans:
            return False
        for raw in spans:
            attrs = _attrs(raw)
            if "openinference.span.kind" in attrs:
                return True
            if any(str(k).startswith(("llm.", "retrieval.")) for k in attrs):
                # OpenInference (not gen_ai.*) — only claim if not OTel GenAI
                if not any(str(k).startswith("gen_ai.") for k in attrs):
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

            in_tok = attrs.get("llm.token_count.prompt") or 0
            out_tok = attrs.get("llm.token_count.completion") or 0
            tokens = None
            if in_tok or out_tok:
                tokens = TokenUsage(input_tokens=int(in_tok), output_tokens=int(out_tok))

            retrieved = None
            docs = _maybe_json(attrs.get("retrieval.documents"))
            if isinstance(docs, list):
                retrieved = [d for d in docs if isinstance(d, dict)] or None

            passthrough = {
                k: v
                for k, v in attrs.items()
                if k not in _MAPPED_KEYS
                and not (k.startswith("retrieval.") and k == "retrieval.documents")
            }

            status_val = (
                (raw.get("status") or {}).get("code")
                if isinstance(raw.get("status"), dict)
                else raw.get("status")
            )
            span_kwargs: dict[str, Any] = dict(
                id=span_id,
                trace_id="",
                parent_id=parent_id,
                name=name,
                type=span_type_from_name(name, attrs),
                status=status_from(status_val),
                end_time=end,
                duration_ms=compute_duration_ms(start, end),
                model=attrs.get("llm.model_name"),
                provider=attrs.get("llm.provider"),
                tokens=tokens,
                tool_name=attrs.get("tool.name"),
                tool_args=_maybe_json(attrs.get("tool.parameters")),
                tool_result=_maybe_json(attrs.get("output.value"))
                if attrs.get("openinference.span.kind", "").lower() == "tool"
                else None,
                retrieved=retrieved,
                input_messages=_messages(
                    first_present(attrs, "llm.input_messages", "input.value")
                ),
                output_messages=_messages(
                    first_present(attrs, "llm.output_messages", "output.value")
                ),
                system_instructions=attrs.get("llm.system"),
                attributes=passthrough,
                sequence=i,
            )
            if start is not None:
                span_kwargs["start_time"] = start
            spans.append(Span(**span_kwargs))

        trace_id = str(trace_id_src or new_ulid())
        for s in spans:
            s.trace_id = trace_id

        root = next((s for s in spans if s.parent_id is None), None)
        trace = Trace(
            id=trace_id,
            agent_id=(root.name if root else "openinference-agent"),
            status=TraceStatus.OK,
            source=self.source_name,
        )
        return trace, spans
