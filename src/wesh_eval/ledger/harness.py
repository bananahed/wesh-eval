"""Prompt / harness hygiene — input-side observability (spec 03 §2.8).

Because content capture is on by default, we can check the INPUT side — catching
"the harness handed the model a broken prompt," a distinct failure class from "the
model was wrong." Deterministic, content-based, no verifier needed.

    harness:unfilled_template   — leftover {placeholder}/{{var}} tokens
    harness:empty_system_prompt — system instructions missing/blank when tools given
    harness:missing_tool_schema — a tool invoked that was never declared
    harness:oversized_context   — input tokens exceed a configurable window fraction
    harness:duplicate_messages  — identical consecutive messages (loop/glue bug)
"""

from __future__ import annotations

import re
from typing import Any

from ..models import LedgerFinding, Span, SpanType

# Matches {placeholder} or {{var}} but not JSON-ish {"a": 1} or {} .
_TEMPLATE_RE = re.compile(r"\{\{?\s*[A-Za-z_][A-Za-z0-9_.]*\s*\}?\}")


def _finding(kind: str, span_id: str | None, detail: dict) -> LedgerFinding:
    return LedgerFinding(kind=kind, span_id=span_id, detail=detail, severity="warn")


def _message_text(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return " ".join(parts)
    return ""


def _declared_tools(span: Span) -> set[str]:
    """Tool names declared in the request (span.attributes['tools'] or similar)."""
    declared: set[str] = set()
    tools = span.attributes.get("tools") if span.attributes else None
    for t in tools or []:
        if isinstance(t, dict):
            name = t.get("name") or (t.get("function") or {}).get("name")
            if name:
                declared.add(name)
    return declared


def check_harness(
    spans: list[Span], *, context_window_fraction: float = 0.9
) -> list[LedgerFinding]:
    findings: list[LedgerFinding] = []
    chat_spans = [s for s in spans if s.type == SpanType.CHAT]
    all_declared: set[str] = set()

    for span in chat_spans:
        all_declared |= _declared_tools(span)
        messages = span.input_messages or []

        # unfilled template tokens
        for msg in messages:
            text = _message_text(msg) if isinstance(msg, dict) else ""
            hits = _TEMPLATE_RE.findall(text)
            if hits:
                findings.append(
                    _finding(
                        "harness:unfilled_template",
                        span.id,
                        {"tokens": sorted(set(hits))[:10]},
                    )
                )
                break

        # empty system prompt when tools are provided
        if _declared_tools(span):
            sys = (span.system_instructions or "").strip()
            if not sys:
                sys_msgs = [
                    _message_text(m)
                    for m in messages
                    if isinstance(m, dict) and m.get("role") == "system"
                ]
                if not any(s.strip() for s in sys_msgs):
                    findings.append(
                        _finding("harness:empty_system_prompt", span.id, {})
                    )

        # oversized context
        if span.tokens and span.attributes.get("context_window"):
            window = span.attributes["context_window"]
            if window and span.tokens.input_tokens > window * context_window_fraction:
                findings.append(
                    _finding(
                        "harness:oversized_context",
                        span.id,
                        {
                            "input_tokens": span.tokens.input_tokens,
                            "window": window,
                            "fraction": context_window_fraction,
                        },
                    )
                )

        # duplicate consecutive messages
        prev: str | None = None
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            text = _message_text(msg)
            if text and text == prev:
                findings.append(
                    _finding(
                        "harness:duplicate_messages",
                        span.id,
                        {"message": text[:120]},
                    )
                )
                break
            prev = text

    # missing tool schema: a tool invoked that was never declared in any request
    if all_declared:
        for span in spans:
            if span.type == SpanType.EXECUTE_TOOL and span.tool_name:
                if span.tool_name not in all_declared:
                    findings.append(
                        _finding(
                            "harness:missing_tool_schema",
                            span.id,
                            {"tool": span.tool_name},
                        )
                    )
    return findings
