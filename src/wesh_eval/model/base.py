"""Provider adapter contract + normalized request/response (spec 02 §3).

One signature, any provider. Adding a provider = one adapter file + a key in env
(D6, D9). Each adapter maps normalized -> provider SDK call -> normalized response.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from ..models import TokenUsage


class ModelRequest(BaseModel):
    provider: str
    model: str
    messages: list[dict]
    tools: list[dict] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    extra: dict = Field(default_factory=dict)  # provider-specific passthrough


class ModelResponse(BaseModel):
    text: str | None = None
    reasoning: str | None = None  # verbatim thinking/CoT, when the provider exposes it
    tool_calls: list[dict] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float | None = None  # computed (pricing.py)
    model: str
    provider: str
    raw: dict = Field(default_factory=dict)  # untouched provider response
    latency_ms: float = 0.0


@runtime_checkable
class ProviderAdapter(Protocol):
    name: str

    def call(self, req: ModelRequest) -> ModelResponse:
        """Map normalized request -> provider SDK call -> normalized response."""
        ...


class MissingExtraError(ImportError):
    """Raised when a provider adapter is used without its optional extra."""

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"The {provider!r} provider requires an extra: "
            f"pip install wesh-eval[{provider}]"
        )
