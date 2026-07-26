"""Ingestion adapter contract (spec 02 §2.1).

ingest() tries registered adapters' detect() in order; first match wins. Users
register their own adapter for a bespoke format via the same Protocol.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..models import Span, Trace


@runtime_checkable
class TraceAdapter(Protocol):
    source_name: str  # -> Trace.source, e.g. "ingest:otel"

    def detect(self, payload: Any) -> bool:
        """Can I parse this payload?"""
        ...

    def to_trace(self, payload: Any) -> tuple[Trace, list[Span]]:
        """Normalize the payload into a Trace + its Spans."""
        ...
