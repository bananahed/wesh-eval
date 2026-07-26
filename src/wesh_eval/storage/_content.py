"""Message decomposition helpers for the content tables (spec 01 §3.1).

Prompts and responses are stored **normalized** — one row per message in
`span_messages` — instead of packed into a single opaque JSON blob, so content is
a first-class queryable dimension ("every tool message in this trace", "which
calls mentioned REF-9") rather than something you have to unpack in Python first.

Each row keeps the *verbatim* message object alongside three derived, indexable
fields. Deriving them is the job of this module, shared by the SQLite write path
and the 005 backfill migration so old and new rows are indexed identically:

    role       — the message role, as the provider reported it
    text       — the message flattened to searchable text
    tool_name  — the tool a message calls or answers for, when there is one

Nothing here is destructive: the derived fields sit *beside* the original
message, never in place of it.
"""

from __future__ import annotations

import json
from typing import Any

# Keys that carry human/model text across the shapes we ingest: OpenAI-style
# ("content"), Anthropic/Bedrock blocks ("text", "thinking", "reasoningText"),
# and OTel GenAI parts ("content" inside "parts").
_TEXT_KEYS = (
    "content",
    "text",
    "thinking",
    "reasoning",
    "reasoningText",
    "refusal",
)

# Block types that denote a tool call or its result.
_TOOL_BLOCK_TYPES = {
    "tool_use",
    "tool_call",
    "tool_result",
    "tool_call_response",
    "toolUse",
    "toolResult",
}


def flatten_text(value: Any) -> str:
    """Flatten an arbitrary message/content value to searchable text.

    Strings pass through; lists join with newlines; dicts contribute their
    text-bearing keys. A dict with no recognized text key is serialized to JSON
    rather than dropped — an unfamiliar provider shape stays searchable instead
    of silently becoming empty.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        parts = [flatten_text(v) for v in value]
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        parts = [flatten_text(value[k]) for k in _TEXT_KEYS if k in value]
        parts = [p for p in parts if p]
        if parts:
            return "\n".join(parts)
        return json.dumps(value, default=str, sort_keys=True)
    return str(value)


def message_tool_name(message: Any) -> str | None:
    """The tool a message calls or returns for, if any.

    Covers OpenAI `tool_calls[].function.name`, the `{"role": "tool", "name":
    ...}` result shape, and Anthropic/Bedrock `tool_use`/`tool_result` content
    blocks. Returns the first name found (a message with several tool calls is
    still findable by any one of them via `span_messages.message`).
    """
    if not isinstance(message, dict):
        return None

    # `{"role": "tool", "name": "search_db", ...}` — note the role guard: on
    # user/system messages OpenAI's `name` is a speaker label, not a tool.
    if message.get("role") in ("tool", "function"):
        name = message.get("name")
        if isinstance(name, str) and name:
            return name

    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            fn = call.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                return fn["name"]
            if isinstance(call.get("name"), str):
                return call["name"]

    blocks = message.get("content") or message.get("parts")
    if isinstance(blocks, list):
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if block.get("type") in _TOOL_BLOCK_TYPES:
                for key in ("name", "toolName", "tool_name"):
                    if isinstance(block.get(key), str):
                        return block[key]
    return None


def describe_message(message: Any) -> tuple[str | None, str, str | None]:
    """Derive the indexable ``(role, text, tool_name)`` triple for a message."""
    role = message.get("role") if isinstance(message, dict) else None
    if not isinstance(role, str):
        role = None
    return role, flatten_text(message), message_tool_name(message)
