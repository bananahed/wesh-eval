-- 003_reasoning_column.sql (spec 01 §4 — additive-first migration).
-- Promote parsed reasoning/chain-of-thought to a dedicated, queryable column so
-- callers can filter/aggregate on it (e.g. WHERE reasoning IS NOT NULL) without
-- unpacking the content JSON blob.
--
-- The full response is NEVER stripped: output_messages / raw_response keep the
-- complete verbatim text (including any inline <thinking> tags). This column is
-- an additional parsed view, also mirrored in the content blob so it travels
-- with on-disk content offload.

ALTER TABLE spans ADD COLUMN reasoning TEXT;
