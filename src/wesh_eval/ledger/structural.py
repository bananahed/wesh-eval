"""Efficiency & structural findings — metadata-only, no content needed (spec 03 §3).

Pure arithmetic over the span tree — the TRACE "efficiency" dimension without a
model. These run ALWAYS (content-independent).

    efficiency:redundant_tool_call — same tool_name + identical args called >=2x
    efficiency:repeated_query      — same normalized query issued multiple times
    efficiency:excess_steps        — span_count exceeds a soft threshold
    unused_retrieval               — retrieval whose entities never appear later
    error_no_recovery              — an ERROR span with no later successful equivalent
    dangling_tool                  — tool call whose result is never referenced downstream
"""

from __future__ import annotations

import json
from typing import Any

from ..models import LedgerFinding, Span, SpanStatus, SpanType


def _finding(kind: str, span_id: str | None, detail: dict, severity: str = "warn") -> LedgerFinding:
    return LedgerFinding(kind=kind, span_id=span_id, detail=detail, severity=severity)


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except TypeError:
        return str(value)


def _iter_scalars(value: Any):
    if isinstance(value, dict):
        for v in value.values():
            yield from _iter_scalars(v)
    elif isinstance(value, list):
        for v in value:
            yield from _iter_scalars(v)
    elif isinstance(value, (str, int, float, bool)):
        yield value


def _downstream_text(spans: list[Span], after_seq: int) -> str:
    """Concatenated searchable text of everything after a given sequence."""
    parts: list[str] = []
    for s in spans:
        if s.sequence <= after_seq:
            continue
        if s.tool_args:
            parts.append(_canonical(s.tool_args))
        if s.tool_result:
            parts.append(_canonical(s.tool_result))
        for msg in (s.output_messages or []) + (s.input_messages or []):
            parts.append(_canonical(msg))
    return " ".join(parts)


def find_structural(
    spans: list[Span], *, excess_step_threshold: int = 25
) -> list[LedgerFinding]:
    findings: list[LedgerFinding] = []
    ordered = sorted(spans, key=lambda s: s.sequence)
    tool_spans = [s for s in ordered if s.type == SpanType.EXECUTE_TOOL]

    # redundant tool calls: same name + identical args >=2x
    seen: dict[tuple[str, str], str] = {}
    for s in tool_spans:
        if not s.tool_name:
            continue
        sig = (s.tool_name, _canonical(s.tool_args))
        if sig in seen:
            findings.append(
                _finding(
                    "efficiency:redundant_tool_call",
                    s.id,
                    {"tool": s.tool_name, "args": s.tool_args, "first_span": seen[sig]},
                )
            )
        else:
            seen[sig] = s.id

    # repeated query: same normalized 'query' arg issued multiple times
    queries: dict[str, str] = {}
    for s in tool_spans:
        q = (s.tool_args or {}).get("query") if isinstance(s.tool_args, dict) else None
        if isinstance(q, str):
            norm = " ".join(q.lower().split())
            if norm in queries:
                findings.append(
                    _finding(
                        "efficiency:repeated_query",
                        s.id,
                        {"query": q, "first_span": queries[norm]},
                    )
                )
            else:
                queries[norm] = s.id

    # excess steps
    if len(ordered) > excess_step_threshold:
        findings.append(
            _finding(
                "efficiency:excess_steps",
                None,
                {"span_count": len(ordered), "threshold": excess_step_threshold},
            )
        )

    # error with no recovery: ERROR span with no later OK span of same kind/tool
    for i, s in enumerate(ordered):
        if s.status != SpanStatus.ERROR:
            continue
        recovered = any(
            later.status == SpanStatus.OK
            and later.type == s.type
            and later.tool_name == s.tool_name
            for later in ordered[i + 1 :]
        )
        if not recovered:
            findings.append(
                _finding(
                    "error_no_recovery",
                    s.id,
                    {"name": s.name, "tool": s.tool_name},
                    severity="error",
                )
            )

    # unused_retrieval: retrieval span whose entities never appear later
    for s in ordered:
        if s.type != SpanType.RETRIEVAL and not s.retrieved:
            continue
        entities = set()
        for item in s.retrieved or []:
            if isinstance(item, dict):
                for v in item.values():
                    if isinstance(v, (str, int, float)):
                        entities.add(str(v))
            elif isinstance(item, (str, int, float)):
                entities.add(str(item))
        if not entities:
            continue
        downstream = _downstream_text(ordered, s.sequence)
        if not any(str(e) in downstream for e in entities):
            findings.append(
                _finding("unused_retrieval", s.id, {"entities": list(entities)[:10]})
            )

    # dangling_tool: tool result never referenced downstream
    for s in tool_spans:
        if s.tool_result is None:
            continue
        scalars = {str(v) for v in _iter_scalars(s.tool_result)}
        if not scalars:
            continue
        downstream = _downstream_text(ordered, s.sequence)
        if not any(v in downstream for v in scalars):
            findings.append(
                _finding("dangling_tool", s.id, {"tool": s.tool_name})
            )

    return findings
