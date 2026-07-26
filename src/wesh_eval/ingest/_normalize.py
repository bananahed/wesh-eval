"""Shared normalization helpers for ingestion adapters (spec 02 §2).

Both the OTel GenAI and OpenInference adapters map a source span into our
normalized Span; anything unmapped is preserved in Span.attributes so no data is
lost and future conventions degrade gracefully (spec 02 §2.2).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..models import Span, SpanStatus, SpanType, TokenUsage


def parse_time(value: Any) -> datetime | None:
    """Parse an ISO string, epoch seconds, or epoch nanoseconds into a datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        # OTel commonly uses nanoseconds since epoch; heuristically downscale.
        v = float(value)
        if v > 1e17:  # nanoseconds
            v /= 1e9
        elif v > 1e14:  # microseconds
            v /= 1e6
        elif v > 1e11:  # milliseconds
            v /= 1e3
        return datetime.fromtimestamp(v, tz=timezone.utc)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def first_present(d: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def span_type_from_name(name: str, attributes: dict) -> SpanType:
    """Map an OTel/OpenInference span name (or kind) to our SpanType."""
    n = (name or "").lower()
    # OpenInference uses openinference.span.kind (LLM/TOOL/RETRIEVER/AGENT/CHAIN)
    kind = str(
        attributes.get("openinference.span.kind")
        or attributes.get("span.kind")
        or ""
    ).lower()

    if "invoke_agent" in n or kind == "agent":
        return SpanType.INVOKE_AGENT
    if "execute_tool" in n or "tool" in n or kind == "tool":
        return SpanType.EXECUTE_TOOL
    if "retriev" in n or kind in ("retriever", "retrieval"):
        return SpanType.RETRIEVAL
    if kind == "llm" or "chat" in n or "completion" in n:
        return SpanType.CHAT
    if kind == "chain":
        return SpanType.DECISION
    return SpanType.CHAT


def compute_duration_ms(start: datetime | None, end: datetime | None) -> float | None:
    if start and end:
        return (end - start).total_seconds() * 1000.0
    return None


def status_from(value: Any) -> SpanStatus:
    s = str(value or "").lower()
    if s in ("error", "status_code_error", "2"):
        return SpanStatus.ERROR
    return SpanStatus.OK
