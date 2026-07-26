"""Response segmentation for mixed-content model output (spec-extension).

A single LLM call in an agent run can return a mix of shapes:
  - reasoning / thinking wrapped in XML tags (<thinking>...</thinking>)
  - a structured JSON answer (bare or in a ```json fence)
  - plain prose
  - (tool calls are surfaced separately by the provider, not parsed from text)

Goal: make these auditable and analyzable WITHOUT destroying the original. We
keep the verbatim text and attach derived views (reasoning, parsed answer) beside
it. This mirrors the ledger's governing principle (03 §2.1): we only surface
structure that already exists; we never rewrite the model's output.

`segment_response` is deterministic and dependency-free.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# Tags commonly used by agents/models to demarcate chain-of-thought.
_REASONING_TAGS = ("thinking", "think", "reasoning", "scratchpad", "reflection")
_REASONING_RE = re.compile(
    r"<(?P<tag>%s)\s*>(?P<body>.*?)</(?P=tag)\s*>" % "|".join(_REASONING_TAGS),
    re.DOTALL | re.IGNORECASE,
)
# ```json ... ``` or ``` ... ``` fenced blocks.
_FENCE_RE = re.compile(r"```(?:json)?\s*(?P<body>.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class ParsedResponse:
    """Derived views over a response. The caller keeps the raw text too."""

    raw_text: str | None = None
    reasoning: str | None = None  # verbatim CoT extracted from tags/blocks
    answer_text: str | None = None  # prose answer with reasoning stripped out
    answer_parsed: Any | None = None  # dict/list if the answer is JSON, else None
    tool_calls: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "raw_text": self.raw_text,
            "reasoning": self.reasoning,
            "answer_text": self.answer_text,
            "answer_parsed": self.answer_parsed,
            "tool_calls": self.tool_calls,
        }


def _try_json(text: str) -> Any | None:
    """Parse `text` as JSON if it plausibly is; return None otherwise."""
    s = text.strip()
    if not s or s[0] not in "[{":
        return None
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return None


def _extract_reasoning(text: str) -> tuple[str | None, str]:
    """Pull reasoning out of XML tags. Returns (reasoning, remaining_text).

    The remaining text has the reasoning blocks removed so the leftover is the
    'answer' portion. Nothing is mutated beyond removing the demarcated blocks.
    """
    blocks: list[str] = []

    def _collect(m: re.Match) -> str:
        blocks.append(m.group("body").strip())
        return ""

    remaining = _REASONING_RE.sub(_collect, text)
    reasoning = "\n\n".join(b for b in blocks if b) or None
    return reasoning, remaining.strip()


def segment_response(
    text: str | None,
    *,
    structured_reasoning: str | None = None,
    tool_calls: list[dict] | None = None,
) -> ParsedResponse:
    """Segment a model response into reasoning / answer / tool calls.

    Args:
        text: the response text (may embed <thinking> tags and/or JSON).
        structured_reasoning: reasoning the provider already returned as a
            first-class field (Anthropic thinking blocks, Bedrock
            reasoningContent) — takes precedence over tag extraction.
        tool_calls: provider-native tool calls, passed through verbatim.

    Returns a ParsedResponse; the caller stores raw text separately for audit.
    """
    result = ParsedResponse(raw_text=text, tool_calls=list(tool_calls or []))

    if text is None:
        result.reasoning = structured_reasoning
        return result

    # 1) reasoning: prefer the provider's structured field; else strip XML tags.
    if structured_reasoning:
        result.reasoning = structured_reasoning
        answer_region = text
    else:
        reasoning, answer_region = _extract_reasoning(text)
        result.reasoning = reasoning

    # 2) answer: try a fenced JSON block first, then a bare JSON body, else prose.
    parsed = None
    fence = _FENCE_RE.search(answer_region)
    if fence:
        parsed = _try_json(fence.group("body"))
        if parsed is not None:
            result.answer_parsed = parsed
            # keep the surrounding prose (minus the fence) as answer_text if any
            stripped = _FENCE_RE.sub("", answer_region).strip()
            result.answer_text = stripped or None
            return result

    parsed = _try_json(answer_region)
    if parsed is not None:
        result.answer_parsed = parsed
        result.answer_text = None
    else:
        result.answer_text = answer_region or None

    return result
