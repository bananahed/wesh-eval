"""OpenAI provider adapter — extra: [openai] (spec 02 §3.2)."""

from __future__ import annotations

import os
import time
from typing import Any

from ..models import TokenUsage
from .base import MissingExtraError, ModelRequest, ModelResponse
from .pricing import compute_cost


class OpenAIAdapter:
    name = "openai"

    def __init__(self, client: Any | None = None) -> None:
        if client is not None:
            self._client = client
            return
        try:
            from openai import OpenAI
        except ImportError as e:
            raise MissingExtraError("openai") from e
        self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def call(self, req: ModelRequest) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": req.model,
            "messages": req.messages,
        }
        if req.tools:
            kwargs["tools"] = req.tools
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        if req.max_tokens is not None:
            kwargs["max_tokens"] = req.max_tokens
        kwargs.update(req.extra)

        start = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        raw = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        choice = (raw.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        usage_raw = raw.get("usage") or {}
        completion_details = usage_raw.get("completion_tokens_details") or {}
        prompt_details = usage_raw.get("prompt_tokens_details") or {}
        # OpenAI reports cached_tokens as a SUBSET of prompt_tokens, while
        # Anthropic and Bedrock report cache reads separately from input tokens.
        # We normalize here to the disjoint convention (D20): input_tokens means
        # uncached input on every provider, so prompt size is always
        # input_tokens + cache_read_tokens and neither cost nor cache hit-rate
        # math needs to know which provider it is looking at.
        cached = prompt_details.get("cached_tokens")
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0) or 0)
        usage = TokenUsage(
            input_tokens=max(0, prompt_tokens - int(cached or 0)),
            output_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
            # OpenAI exposes a reasoning-token count and cached (read) prompt
            # tokens; it does not surface a cache-write count.
            reasoning_tokens=completion_details.get("reasoning_tokens"),
            cache_read_tokens=cached,
        )
        return ModelResponse(
            text=message.get("content"),
            tool_calls=message.get("tool_calls") or [],
            finish_reason=choice.get("finish_reason"),
            usage=usage,
            cost_usd=compute_cost(usage, provider="openai", model=req.model),
            model=raw.get("model", req.model),
            provider="openai",
            raw=raw,
            latency_ms=latency_ms,
        )
