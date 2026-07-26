"""Provenance — value lineage over structured keys (spec 03 §2.3).

For a scoped key in the final output, trace which span first introduced its value.
If no tool/retrieval span ever produced it, it's fabricated. This is data-flow
lineage, not correctness judgment — it works because the values are structured (we
never extract them from prose).
"""

from __future__ import annotations

from typing import Any

from ..models import LedgerFinding, Span, SpanType, Verdict
from .state import _flatten


def _final_output_values(spans: list[Span], keys: list[str]) -> dict[str, Any]:
    """Collect the final structured output values for the scoped keys.

    Looks at the last structured output_messages content across the trace.
    """
    values: dict[str, Any] = {}
    for span in sorted(spans, key=lambda s: s.sequence):
        for msg in span.output_messages or []:
            if isinstance(msg, dict) and isinstance(msg.get("content"), dict):
                flat = _flatten(msg["content"])
                for k in keys:
                    if k in flat:
                        values[k] = flat[k]
    return values


def _source_values(spans: list[Span]) -> set:
    """All values produced by tool/retrieval spans (the legitimate sources)."""
    produced: set = set()
    for span in spans:
        if span.type in (SpanType.EXECUTE_TOOL, SpanType.RETRIEVAL):
            if isinstance(span.tool_result, dict):
                for v in _flatten(span.tool_result).values():
                    if isinstance(v, (str, int, float, bool)):
                        produced.add(v)
            for item in span.retrieved or []:
                if isinstance(item, dict):
                    for v in item.values():
                        if isinstance(v, (str, int, float, bool)):
                            produced.add(v)
                elif isinstance(item, (str, int, float, bool)):
                    produced.add(item)
    return produced


def check_provenance(spans: list[Span], scoped_keys: list[str]) -> list[LedgerFinding]:
    """Flag scoped final-output values that no source span ever produced."""
    if not scoped_keys:
        return []
    final_values = _final_output_values(spans, scoped_keys)
    if not final_values:
        return []
    produced = _source_values(spans)
    findings: list[LedgerFinding] = []
    for key, value in final_values.items():
        if not isinstance(value, (str, int, float, bool)):
            continue
        if value not in produced:
            findings.append(
                LedgerFinding(
                    kind="fabricated_value",
                    span_id=None,
                    detail={
                        "key": key,
                        "value": value,
                        "reason": "value not produced by any tool/retrieval span",
                    },
                    severity="error",
                    verdict=Verdict(
                        label="unsupported", source="provenance", authority="verdict"
                    ),
                )
            )
    return findings
