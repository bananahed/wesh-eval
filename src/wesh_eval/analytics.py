"""Waste analysis — turning stored telemetry into fixes (spec 05 §4).

The aggregates in the repository answer *what happened*. This module answers
*what to do about it*, for the two questions the captured data can settle
deterministically:

    cache_report()     — are you paying full price for a prompt you keep resending?
    uncached_repeats() — the specific spans where an identical system prompt never
                         hit cache, which is the fix, not just the symptom
    context_growth()   — is the agent re-sending its whole history every step?

Everything here composes Protocol reads, so it works on any backend — including a
BYO one — and adds no per-backend surface to keep in parity. This is the offline
batch layer of the three-layer model (`../docs/research/eval-observability-2026.md`
§4): run it on demand, never on the agent's path.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from .models import ModelStat, SpanType
from .model.pricing import cache_rates_known, rate_card
from .storage import Repository, get_repository


class ModelCacheLine(BaseModel):
    """Cache economics for one model over the window."""

    provider: str | None = None
    model: str | None = None
    spans: int = 0
    prompt_tokens: int = 0  # uncached input + cache reads (D20)
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    hit_rate: float | None = None  # None when nothing was sent
    cost_usd: float = 0.0
    savings_usd: float | None = None  # None when the table declares no cache rates
    rates_known: bool = True

    @property
    def note(self) -> str | None:
        if not self.rates_known:
            return (
                f"no cache rates in the price table for {self.model!r} — savings "
                "unknown, and cache tokens are billed at the full input rate"
            )
        if self.hit_rate == 0.0 and self.prompt_tokens:
            return "no prompt caching in effect"
        return None


class CacheReport(BaseModel):
    models: list[ModelCacheLine] = Field(default_factory=list)

    @property
    def savings_usd(self) -> float:
        return sum(m.savings_usd or 0.0 for m in self.models)

    @property
    def hit_rate(self) -> float | None:
        prompt = sum(m.prompt_tokens for m in self.models)
        if not prompt:
            return None
        return sum(m.cache_read_tokens for m in self.models) / prompt


class RepeatedPrompt(BaseModel):
    """An identical system prompt sent N times with no cache reads — the concrete
    case where enabling prompt caching pays."""

    system_hash: str
    preview: str
    spans: int
    traces: int
    approx_tokens: int  # mean uncached input on those spans
    provider: str | None = None
    model: str | None = None


class ContextStep(BaseModel):
    span_id: str
    sequence: int
    input_tokens: int
    cache_read_tokens: int = 0


class ContextGrowth(BaseModel):
    trace_id: str
    steps: list[ContextStep] = Field(default_factory=list)

    @property
    def growth_ratio(self) -> float | None:
        """Last prompt ÷ first prompt. >1 means the context is accumulating; an
        agent that re-sends its whole history grows roughly linearly in steps."""
        if len(self.steps) < 2:
            return None
        first = self.steps[0].input_tokens + self.steps[0].cache_read_tokens
        last = self.steps[-1].input_tokens + self.steps[-1].cache_read_tokens
        return last / first if first else None


def _line(stat: ModelStat) -> ModelCacheLine:
    known = cache_rates_known(stat.provider, stat.model)
    savings = None
    if known and stat.cache_read_tokens:
        entry = rate_card(stat.provider, stat.model) or {}
        full = entry.get("input_per_1k", 0.0)
        cached = entry.get("cache_read_per_1k", full)
        # What those tokens would have cost at the full input rate, minus what
        # they did cost. Reported only when the table declares real rates — with
        # the D21 fallback this difference is 0 for an undeclared model, and
        # "0 saved" would read as a measurement rather than an unknown.
        savings = stat.cache_read_tokens / 1000.0 * (full - cached)
    return ModelCacheLine(
        provider=stat.provider,
        model=stat.model,
        spans=stat.spans,
        prompt_tokens=stat.prompt_tokens,
        cache_read_tokens=stat.cache_read_tokens,
        cache_write_tokens=stat.cache_write_tokens,
        hit_rate=stat.cache_hit_rate,
        cost_usd=stat.cost_usd,
        savings_usd=savings,
        rates_known=known,
    )


def cache_report(
    *,
    agent_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    repo: Repository | None = None,
) -> CacheReport:
    """Per-model cache economics. One indexed aggregate — cheap to run often."""
    repo = repo or get_repository()
    stats = repo.model_stats(agent_id=agent_id, since=since, until=until)
    return CacheReport(models=[_line(s) for s in stats])


def uncached_repeats(
    *,
    agent_id: str | None = None,
    trace_limit: int = 100,
    min_spans: int = 2,
    repo: Repository | None = None,
) -> list[RepeatedPrompt]:
    """System prompts sent repeatedly that never hit cache.

    Unlike `cache_report`, this reads spans, so it samples the most recent
    `trace_limit` traces rather than scanning everything — the cost is in the
    signature on purpose. Groups by a hash of the system prompt, so it works
    whether or not content offload is on for the payload itself.
    """
    repo = repo or get_repository()
    traces = repo.list_traces(agent_id=agent_id, limit=trace_limit)

    groups: dict[str, dict[str, Any]] = {}
    for trace in traces:
        for span in repo.get_spans(trace.id):
            if span.type != SpanType.CHAT or not span.system_instructions:
                continue
            digest = hashlib.sha256(
                span.system_instructions.encode("utf-8")
            ).hexdigest()[:16]
            group = groups.setdefault(
                digest,
                {
                    "preview": span.system_instructions[:120],
                    "spans": 0,
                    "traces": set(),
                    "input_tokens": 0,
                    "cache_reads": 0,
                    "provider": span.provider,
                    "model": span.model,
                },
            )
            group["spans"] += 1
            group["traces"].add(trace.id)
            if span.tokens:
                group["input_tokens"] += span.tokens.input_tokens
                group["cache_reads"] += span.tokens.cache_read_tokens or 0

    out = [
        RepeatedPrompt(
            system_hash=digest,
            preview=g["preview"],
            spans=g["spans"],
            traces=len(g["traces"]),
            approx_tokens=g["input_tokens"] // g["spans"],
            provider=g["provider"],
            model=g["model"],
        )
        for digest, g in groups.items()
        if g["spans"] >= min_spans and g["cache_reads"] == 0
    ]
    out.sort(key=lambda r: (-r.spans * r.approx_tokens, r.system_hash))
    return out


def context_growth(
    trace_id: str, *, repo: Repository | None = None
) -> ContextGrowth:
    """Prompt size per LLM call, in order — flags an agent re-sending its history."""
    repo = repo or get_repository()
    steps = [
        ContextStep(
            span_id=s.id,
            sequence=s.sequence,
            input_tokens=s.tokens.input_tokens if s.tokens else 0,
            cache_read_tokens=(s.tokens.cache_read_tokens or 0) if s.tokens else 0,
        )
        for s in repo.get_spans(trace_id)
        if s.type == SpanType.CHAT
    ]
    return ContextGrowth(trace_id=trace_id, steps=steps)
