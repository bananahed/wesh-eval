"""Bedrock provider adapter — extra: [bedrock] (spec 02 §3.2).

Uses the Bedrock Converse API, which normalizes messages/usage across the models
Bedrock hosts. Credentials come from the standard AWS_* env / profile chain (D6).
"""

from __future__ import annotations

import time
from typing import Any

from ..models import TokenUsage
from .base import MissingExtraError, ModelRequest, ModelResponse
from .pricing import compute_cost


def _to_converse_messages(messages: list[dict]) -> tuple[list[dict] | None, list[dict]]:
    """Split system + convert to Converse content-block shape."""
    system: list[dict] = []
    converse: list[dict] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            if isinstance(content, str):
                system.append({"text": content})
            continue
        blocks = [{"text": content}] if isinstance(content, str) else content
        converse.append({"role": role, "content": blocks})
    return (system or None), converse


class BedrockAdapter:
    name = "bedrock"

    def __init__(self, client: Any | None = None) -> None:
        if client is not None:
            self._client = client
            return
        try:
            import boto3
        except ImportError as e:
            raise MissingExtraError("bedrock") from e
        self._client = boto3.client("bedrock-runtime")

    def call(self, req: ModelRequest) -> ModelResponse:
        system, messages = _to_converse_messages(req.messages)
        inference_config: dict[str, Any] = {}
        if req.temperature is not None:
            inference_config["temperature"] = req.temperature
        if req.max_tokens is not None:
            inference_config["maxTokens"] = req.max_tokens

        kwargs: dict[str, Any] = {"modelId": req.model, "messages": messages}
        if system:
            kwargs["system"] = system
        if inference_config:
            kwargs["inferenceConfig"] = inference_config
        if req.tools:
            kwargs["toolConfig"] = {"tools": req.tools}
        kwargs.update(req.extra)

        start = time.perf_counter()
        raw = self._client.converse(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0

        output = (raw.get("output") or {}).get("message") or {}
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[dict] = []
        for block in output.get("content", []) or []:
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tool_calls.append(block["toolUse"])
            elif "reasoningContent" in block:
                # {reasoningContent: {reasoningText: {text, signature}}}
                #  or {reasoningContent: {redactedContent: b'...'}}
                rc = block["reasoningContent"] or {}
                rtext = (rc.get("reasoningText") or {}).get("text")
                if rtext:
                    reasoning_parts.append(rtext)
                elif rc.get("redactedContent") is not None:
                    reasoning_parts.append("[redacted_reasoning]")

        usage_raw = raw.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("inputTokens", 0) or 0),
            output_tokens=int(usage_raw.get("outputTokens", 0) or 0),
            # Bedrock exposes cache read/write counts; no reasoning-token count.
            cache_read_tokens=usage_raw.get("cacheReadInputTokens"),
            cache_write_tokens=usage_raw.get("cacheWriteInputTokens"),
        )
        # Prefer Bedrock's server-measured latency when present.
        server_latency = (raw.get("metrics") or {}).get("latencyMs")
        return ModelResponse(
            text="".join(text_parts) or None,
            reasoning="\n\n".join(reasoning_parts) or None,
            tool_calls=tool_calls,
            finish_reason=raw.get("stopReason"),
            usage=usage,
            cost_usd=compute_cost(usage, provider="bedrock", model=req.model),
            model=req.model,
            provider="bedrock",
            raw=raw,
            latency_ms=float(server_latency) if server_latency is not None else latency_ms,
        )
