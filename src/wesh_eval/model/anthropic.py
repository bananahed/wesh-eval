"""Anthropic provider adapter — extra: [anthropic] (spec 02 §3.2)."""

from __future__ import annotations

import os
import time
from typing import Any

from ..models import TokenUsage
from .base import MissingExtraError, ModelRequest, ModelResponse
from .pricing import compute_cost


def _split_system(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Anthropic takes system as a top-level param, not a message."""
    system_parts: list[str] = []
    rest: list[dict] = []
    for m in messages:
        if m.get("role") == "system":
            content = m.get("content")
            if isinstance(content, str):
                system_parts.append(content)
        else:
            rest.append(m)
    return ("\n".join(system_parts) or None), rest


class AnthropicAdapter:
    name = "anthropic"

    def __init__(self, client: Any | None = None) -> None:
        if client is not None:
            self._client = client
            return
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise MissingExtraError("anthropic") from e
        self._client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def call(self, req: ModelRequest) -> ModelResponse:
        system, messages = _split_system(req.messages)
        kwargs: dict[str, Any] = {
            "model": req.model,
            "messages": messages,
            "max_tokens": req.max_tokens or 1024,
        }
        if system:
            kwargs["system"] = system
        if req.tools:
            kwargs["tools"] = req.tools
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        kwargs.update(req.extra)

        start = time.perf_counter()
        resp = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        raw = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)

        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict] = []
        for block in raw.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "thinking":
                # extended-thinking block: {type, thinking, signature}
                if block.get("thinking"):
                    reasoning_parts.append(block["thinking"])
            elif btype == "redacted_thinking":
                reasoning_parts.append("[redacted_thinking]")
            elif btype == "tool_use":
                tool_calls.append(block)

        usage_raw = raw.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("input_tokens", 0) or 0),
            output_tokens=int(usage_raw.get("output_tokens", 0) or 0),
            # Anthropic exposes cache read/write counts; thinking tokens are
            # folded into output_tokens (no separate reasoning count).
            cache_read_tokens=usage_raw.get("cache_read_input_tokens"),
            cache_write_tokens=usage_raw.get("cache_creation_input_tokens"),
        )
        return ModelResponse(
            text="".join(text_parts) or None,
            reasoning="\n\n".join(reasoning_parts) or None,
            tool_calls=tool_calls,
            finish_reason=raw.get("stop_reason"),
            usage=usage,
            cost_usd=compute_cost(usage, provider="anthropic", model=req.model),
            model=raw.get("model", req.model),
            provider="anthropic",
            raw=raw,
            latency_ms=latency_ms,
        )
