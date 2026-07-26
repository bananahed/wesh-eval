"""005_backfill_span_content.py (spec 01 §4 — data migration).

Moves already-stored content out of the legacy `spans.content` JSON blob into the
tables created by 004, so traces captured before this release become queryable
too instead of only new ones.

This is a *.py* migration (spec 01 §4 allows `NNN_description.{sql,py}`) rather
than SQL on purpose: the derived `role`/`text`/`tool_name` index fields come from
storage._content, the same helpers the live write path uses. Deriving them in SQL
would give backfilled rows a subtly different flattening than new rows, so a
search would return different results depending on when a trace was captured.

Non-destructive: it only INSERTs into the new tables and leaves `spans.content`
untouched. Re-running is safe (deterministic ids + INSERT OR REPLACE).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .._content import describe_message


def _loads(value: Any) -> Any:
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except ValueError:
        return None


def _read_offload(path: str) -> dict:
    """Load an offloaded payload. A file that moved or vanished since it was
    written yields {} — the pointer is still recorded, so reads behave exactly as
    they did before this migration; only the structural index is skipped."""
    try:
        blob = _loads(Path(path).read_text())
    except OSError:
        return {}
    return blob if isinstance(blob, dict) else {}


def upgrade(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT id, trace_id, content FROM spans WHERE content IS NOT NULL"
    ).fetchall()

    content_rows: list[tuple] = []
    message_rows: list[tuple] = []

    for span_id, trace_id, raw in rows:
        blob = _loads(raw)
        if not isinstance(blob, dict):
            continue  # unparseable legacy blob — leave it for the read fallback

        offloaded = bool(blob.get("_offload"))
        if offloaded:
            # Payload lives on disk. Record the pointer — the file is already in
            # the format reads expect, so it needs no rewriting — then index the
            # payload's *structure* from it, matching what a freshly offloaded
            # span writes (role/tool_name only, never the text).
            offload_path = str(blob["_offload"])
            content_rows.append((span_id, trace_id, None, None, offload_path))
            blob = _read_offload(offload_path)

        system_instructions = blob.get("system_instructions")
        output_parsed = blob.get("output_parsed")
        if not offloaded and (
            system_instructions is not None or output_parsed is not None
        ):
            content_rows.append(
                (
                    span_id,
                    trace_id,
                    system_instructions,
                    None if output_parsed is None else json.dumps(output_parsed, default=str),
                    None,
                )
            )

        for direction in ("input", "output"):
            messages = blob.get(f"{direction}_messages")
            if not isinstance(messages, list):
                continue
            for position, message in enumerate(messages):
                role, text, tool_name = describe_message(message)
                message_rows.append(
                    (
                        f"{span_id}:{direction}:{position}",
                        span_id,
                        trace_id,
                        direction,
                        position,
                        role,
                        None if offloaded else text,
                        tool_name,
                        None if offloaded else json.dumps(message, default=str),
                    )
                )

    if content_rows:
        conn.executemany(
            """INSERT OR REPLACE INTO span_content
                   (span_id, trace_id, system_instructions, output_parsed, offload_path)
               VALUES (?,?,?,?,?)""",
            content_rows,
        )
    if message_rows:
        conn.executemany(
            """INSERT OR REPLACE INTO span_messages
                   (id, span_id, trace_id, direction, position, role, text,
                    tool_name, message)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            message_rows,
        )
