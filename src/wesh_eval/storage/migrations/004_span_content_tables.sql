-- 004_span_content_tables.sql (spec 01 §4 — additive-first migration).
--
-- Prompts/responses used to be packed into a single opaque `spans.content` JSON
-- blob, which made them stored-but-not-analyzable: you could not ask "every tool
-- message in this trace" or "which calls mentioned REF-9" without unpacking every
-- blob in Python. This migration normalizes content into its own tables:
--
--   span_messages  one row per message (input or output), holding the VERBATIM
--                  message object plus derived, indexed role/text/tool_name.
--                  This is now the store for messages — not a duplicate index,
--                  so nothing is written twice.
--   span_content   the per-span payloads that are not messages
--                  (system_instructions, output_parsed) + the offload pointer.
--
-- Why separate tables rather than more columns on `spans`: content is the
-- heaviest and most optional payload we hold. SQLite keeps oversized column data
-- in overflow pages chained off each row, so fat content columns would tax every
-- span scan (the trace list, tool queries, the regression detector) even when the
-- query wants none of it. Off in their own tables, content costs nothing until
-- joined, and each field gets to be its own queryable column.
--
-- `spans.content` is deliberately LEFT IN PLACE and no longer written: additive-
-- first (spec 01 §4) means a DB that rolls back to older code still reads its own
-- rows. Migration 005 backfills the new tables from it, and reads fall back to it
-- for any row the backfill did not reach.
--
-- Reasoning stays on spans.reasoning (migration 003) — it is a single short-ish
-- string that callers filter on constantly, so it belongs on the hot row.

-- ON DELETE CASCADE on both tables: content is owned by its span and has no life
-- without it, so pruning a span must not trip a foreign-key error (spec 01 §5
-- reserves retention/rollup policy, and content is what makes storage grow).

CREATE TABLE IF NOT EXISTS span_content (
    span_id             TEXT PRIMARY KEY REFERENCES spans(id) ON DELETE CASCADE,
    trace_id            TEXT NOT NULL,
    system_instructions TEXT,
    output_parsed       JSON,
    offload_path        TEXT   -- set instead of the payloads when content is on disk
);
CREATE INDEX IF NOT EXISTS idx_span_content_trace ON span_content(trace_id);

CREATE TABLE IF NOT EXISTS span_messages (
    id        TEXT PRIMARY KEY,   -- '<span_id>:<direction>:<position>' (idempotent)
    span_id   TEXT NOT NULL REFERENCES spans(id) ON DELETE CASCADE,
    trace_id  TEXT NOT NULL,
    direction TEXT NOT NULL,      -- 'input' (prompt) | 'output' (response)
    position  INTEGER NOT NULL,   -- index within that direction, preserves order
    role      TEXT,               -- derived: message role
    text      TEXT,               -- derived: flattened searchable text
    tool_name TEXT,               -- derived: tool called/answered, when any
    message   JSON                -- verbatim message object
);
-- With storage.content_offload on, `text` and `message` are NULL and the payload
-- lives in the file named by span_content.offload_path: offload's whole point is
-- keeping payloads out of the DB, so it trades text search for a lean DB. Role,
-- tool_name and ordering are structure, not payload, so they are still indexed.
CREATE INDEX IF NOT EXISTS idx_span_messages_span  ON span_messages(span_id, direction, position);
CREATE INDEX IF NOT EXISTS idx_span_messages_trace ON span_messages(trace_id);
CREATE INDEX IF NOT EXISTS idx_span_messages_role  ON span_messages(role);
CREATE INDEX IF NOT EXISTS idx_span_messages_tool  ON span_messages(tool_name);
