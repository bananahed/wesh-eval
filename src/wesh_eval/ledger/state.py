"""Structured-state tracking — keyed-value timeline (spec 03 §2.3a).

The deterministic observability core. For structured step outputs / tool args /
JSON tool results, we record each observed key's value at each step:
    total: 50 -> 45 -> 45,  order_id: ORD-9987 -> ORD-9987

This is a *timeline a human reads*, not a verdict. It makes drift VISIBLE without
claiming any value is right or wrong.

Governing principle (03 §2.1): we NEVER transform the agent's output. We only
track structure that ALREADY exists (dict tool_args, dict/JSON tool_result,
structured output). Free text is left to observability / the optional NLI layer.
"""

from __future__ import annotations

from typing import Any

from ..models import Span


# A single observation of a key at one step.
class Observation:
    __slots__ = ("key", "value", "span_id", "sequence", "origin")

    def __init__(self, key: str, value: Any, span_id: str, sequence: int, origin: str):
        self.key = key
        self.value = value
        self.span_id = span_id
        self.sequence = sequence
        self.origin = origin  # "tool_args" | "tool_result" | "output" | "retrieved"

    def as_dict(self) -> dict:
        return {
            "value": self.value,
            "span_id": self.span_id,
            "sequence": self.sequence,
            "origin": self.origin,
        }


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict into dotted keys. Lists are kept as whole values
    (we track the value, not positional drift). Only dicts are descended.
    """
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flatten(v, key))
            else:
                out[key] = v
    return out


def _collect_from_span(span: Span) -> list[tuple[str, Any, str]]:
    """Extract (key, value, origin) triples from the structured parts of a span."""
    triples: list[tuple[str, Any, str]] = []
    if isinstance(span.tool_args, dict):
        for k, v in _flatten(span.tool_args).items():
            triples.append((k, v, "tool_args"))
    if isinstance(span.tool_result, dict):
        for k, v in _flatten(span.tool_result).items():
            triples.append((k, v, "tool_result"))
    # structured output messages: only descend dict content
    for msg in span.output_messages or []:
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, dict):
                for k, v in _flatten(content).items():
                    triples.append((k, v, "output"))
    return triples


class StateTimeline:
    """Keyed-value timeline over a trace's structured data."""

    def __init__(self) -> None:
        # key -> ordered list of Observation
        self.timelines: dict[str, list[Observation]] = {}

    def observe(self, span: Span) -> None:
        for key, value, origin in _collect_from_span(span):
            self.timelines.setdefault(key, []).append(
                Observation(key, value, span.id, span.sequence, origin)
            )

    def keys(self) -> list[str]:
        return sorted(self.timelines)

    def values(self, key: str) -> list[Any]:
        return [o.value for o in self.timelines.get(key, [])]

    def as_dict(self) -> dict[str, list[dict]]:
        """Serializable timeline for findings/UI: {key: [observation, ...]}."""
        return {k: [o.as_dict() for o in obs] for k, obs in self.timelines.items()}


def build_timeline(spans: list[Span]) -> StateTimeline:
    """Build a keyed-value timeline from the (sequence-ordered) spans."""
    timeline = StateTimeline()
    for span in sorted(spans, key=lambda s: s.sequence):
        timeline.observe(span)
    return timeline
