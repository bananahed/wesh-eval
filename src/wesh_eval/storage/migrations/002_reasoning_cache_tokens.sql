-- 002_reasoning_cache_tokens.sql (spec 01 §4 — additive-first migration).
-- Per-call token breakdown: reasoning + cache read/write. All nullable, since
-- not every provider supplies each count (e.g. Anthropic/Bedrock expose cache
-- sizes but no reasoning-token count). Existing rows keep NULL.
--
-- Note: reasoning TEXT and output_parsed live inside the existing `content`
-- JSON blob (alongside input/output messages), so no column is needed for them.

ALTER TABLE spans ADD COLUMN reasoning_tokens   INTEGER;
ALTER TABLE spans ADD COLUMN cache_read_tokens  INTEGER;
ALTER TABLE spans ADD COLUMN cache_write_tokens INTEGER;
