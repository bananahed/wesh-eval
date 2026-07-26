"""Auto capture mode — in-process OTel/OpenInference subscription (spec 02 §1.1).

When an OTel/OpenInference instrumentor is active for the user's framework, we can
subscribe to its span export in-process and normalize on the fly — no manual
t.chat()/t.tool() calls needed.

Design: this hook does NOT re-implement normalization. It collects exported spans
into the dict shape the ingestion adapters already understand (spec 02 §2) and
feeds them through OTelGenAIAdapter/OpenInferenceAdapter. One normalization path,
reused — nothing duplicated.

The opentelemetry SDK is optional. If it is not installed, install_auto_capture()
returns None and the caller falls back to manual capture.
"""

from __future__ import annotations

from typing import Any

from ..ingest.openinference import OpenInferenceAdapter
from ..ingest.otel_genai import OTelGenAIAdapter


def _readable_span_to_dict(span: Any) -> dict:
    """Convert an opentelemetry ReadableSpan into the adapter's expected dict."""
    ctx = getattr(span, "context", None) or getattr(span, "get_span_context", lambda: None)()
    parent = getattr(span, "parent", None)
    attributes = dict(getattr(span, "attributes", {}) or {})
    status = getattr(span, "status", None)
    status_code = getattr(getattr(status, "status_code", None), "name", None)

    def _hex(v: Any) -> str | None:
        if v is None:
            return None
        try:
            return format(v, "032x") if v > 0xFFFFFFFFFFFFFFFF else format(v, "016x")
        except (TypeError, ValueError):
            return str(v)

    return {
        "name": getattr(span, "name", "span"),
        "trace_id": _hex(getattr(ctx, "trace_id", None)) if ctx else None,
        "span_id": _hex(getattr(ctx, "span_id", None)) if ctx else None,
        "parent_span_id": _hex(getattr(parent, "span_id", None)) if parent else None,
        "start_time": getattr(span, "start_time", None),  # ns since epoch
        "end_time": getattr(span, "end_time", None),
        "status": {"code": status_code} if status_code else None,
        "attributes": attributes,
    }


class _CollectorExporter:
    """A minimal OTel SpanExporter that buffers spans for later normalization."""

    def __init__(self) -> None:
        self._buffer: list[dict] = []

    def export(self, spans) -> Any:  # opentelemetry SpanExportResult.SUCCESS == 0
        for s in spans:
            self._buffer.append(_readable_span_to_dict(s))
        try:
            from opentelemetry.sdk.trace.export import SpanExportResult

            return SpanExportResult.SUCCESS
        except ImportError:  # pragma: no cover
            return None

    def shutdown(self) -> None:  # pragma: no cover - lifecycle noop
        pass

    def force_flush(self, timeout_millis: int = 30_000) -> bool:  # pragma: no cover
        return True

    def drain(self) -> list[dict]:
        buf, self._buffer = self._buffer, []
        return buf


def collected_spans_to_trace(raw_spans: list[dict]):
    """Normalize collected OTel/OpenInference span dicts via the ingest adapters.

    Returns (trace, spans) or None if nothing matched.
    """
    if not raw_spans:
        return None
    payload = {"spans": raw_spans}
    for adapter in (OTelGenAIAdapter(), OpenInferenceAdapter()):
        try:
            if adapter.detect(payload):
                return adapter.to_trace(payload)
        except Exception:
            continue
    return None


def install_auto_capture():
    """Attach a collector to the active OTel TracerProvider, if the SDK is present.

    Returns the collector exporter (call .drain() to get buffered span dicts, then
    collected_spans_to_trace() to normalize), or None if opentelemetry is absent.
    The inline trace() manager uses this when available; otherwise manual capture.
    """
    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    except ImportError:
        return None

    provider = otel_trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        # No SDK provider installed (only the API no-op) — cannot subscribe.
        return None

    collector = _CollectorExporter()
    provider.add_span_processor(SimpleSpanProcessor(collector))
    return collector
