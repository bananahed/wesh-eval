"""The unified live model function — Surface 3 (spec 02 §3).

One signature, any provider. We own request+response, so capture is native and
zero-wrapping. In v1 this RECORDS; replay-with-modification is v2 (D10). The `raw`
field and deterministic span capture are the hooks that make v2 replay possible.

    from wesh_eval import model
    resp = model.call(provider="anthropic", model="claude-sonnet-4",
                      messages=[...], trace=t)
"""

from __future__ import annotations

from typing import Any

from ..models import Span, SpanStatus, SpanType, TokenUsage
from .base import ModelRequest, ModelResponse, ProviderAdapter

__all__ = ["call", "ModelRequest", "ModelResponse", "register_provider"]

# provider name -> zero-arg factory returning a ProviderAdapter
_PROVIDERS: dict[str, Any] = {}


def _default_factory(provider: str):
    def factory() -> ProviderAdapter:
        if provider == "openai":
            from .openai import OpenAIAdapter

            return OpenAIAdapter()
        if provider == "anthropic":
            from .anthropic import AnthropicAdapter

            return AnthropicAdapter()
        if provider == "bedrock":
            from .bedrock import BedrockAdapter

            return BedrockAdapter()
        raise ValueError(f"Unknown provider {provider!r}")

    return factory


def register_provider(name: str, factory: Any) -> None:
    """Register a custom provider adapter factory (BYO provider)."""
    _PROVIDERS[name] = factory


def _get_adapter(provider: str) -> ProviderAdapter:
    factory = _PROVIDERS.get(provider) or _default_factory(provider)
    return factory()


def call(
    *,
    provider: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    trace: Any | None = None,
    extra: dict | None = None,
) -> ModelResponse:
    """Make a normalized model call. If `trace` (a TraceContext) is passed, a CHAT
    span is auto-emitted onto it with tokens/cost/finish_reason and content.
    """
    req = ModelRequest(
        provider=provider,
        model=model,
        messages=messages,
        tools=tools,
        temperature=temperature,
        max_tokens=max_tokens,
        extra=extra or {},
    )
    adapter = _get_adapter(provider)

    span: Span | None = None
    if trace is not None:
        span = Span(
            trace_id=trace.id,
            name="chat",
            type=SpanType.CHAT,
            model=model,
            provider=provider,
            input_messages=messages,
        )

    try:
        resp = adapter.call(req)
    except Exception as e:
        if span is not None and trace is not None:
            span.status = SpanStatus.ERROR
            span.error = {"type": type(e).__name__, "message": str(e)}
            trace.add_span(span)
        raise

    if span is not None and trace is not None:
        span.tokens = resp.usage
        span.cost_usd = resp.cost_usd
        span.finish_reason = resp.finish_reason
        # Segment the response for auditability: reasoning / parsed answer /
        # tool calls, kept beside the verbatim output (spec-extension).
        from .parsing import segment_response

        parsed = segment_response(
            resp.text,
            structured_reasoning=resp.reasoning,
            tool_calls=resp.tool_calls,
        )
        span.reasoning = parsed.reasoning
        span.output_parsed = parsed.answer_parsed
        if resp.text is not None or resp.tool_calls:
            span.output_messages = [
                {"role": "assistant", "content": resp.text, "tool_calls": resp.tool_calls}
            ]
        span.attributes["raw_response"] = resp.raw
        span.attributes["latency_ms"] = resp.latency_ms
        # Live-call latency is measured precisely; use it as the span duration.
        span.duration_ms = resp.latency_ms
        trace.add_span(span)

    return resp
