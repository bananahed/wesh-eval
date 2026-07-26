-- 001_initial.sql — initial schema (spec 01 §3.1)
-- Additive-first migrations (spec 01 §4): new nullable columns/fields only.

CREATE TABLE IF NOT EXISTS traces (
    id                TEXT PRIMARY KEY,
    agent_id          TEXT NOT NULL,
    status            TEXT NOT NULL,
    schema_version    INTEGER NOT NULL,
    input             JSON,
    output            JSON,
    total_cost_usd    REAL NOT NULL DEFAULT 0,
    total_tokens      INTEGER NOT NULL DEFAULT 0,
    total_duration_ms REAL,
    span_count        INTEGER NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL,
    ended_at          TEXT,
    metadata          JSON,
    source            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_agent  ON traces(agent_id);
CREATE INDEX IF NOT EXISTS idx_traces_status ON traces(status);

CREATE TABLE IF NOT EXISTS spans (
    id            TEXT PRIMARY KEY,
    trace_id      TEXT NOT NULL REFERENCES traces(id),
    parent_id     TEXT,
    name          TEXT NOT NULL,
    type          TEXT NOT NULL,
    status        TEXT NOT NULL,
    sequence      INTEGER NOT NULL,
    start_time    TEXT NOT NULL,
    end_time      TEXT,
    duration_ms   REAL,
    model         TEXT,
    provider      TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    cost_usd      REAL,
    finish_reason TEXT,
    tool_name     TEXT,
    tool_args     JSON,
    tool_result   JSON,
    retrieved     JSON,
    content       JSON,        -- input/output messages + system instructions (opt-in)
    error         JSON,
    attributes    JSON
);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id, sequence);
CREATE INDEX IF NOT EXISTS idx_spans_tool  ON spans(tool_name);
CREATE INDEX IF NOT EXISTS idx_spans_type  ON spans(type);

CREATE TABLE IF NOT EXISTS contract_results (
    id             TEXT PRIMARY KEY,
    trace_id       TEXT NOT NULL REFERENCES traces(id),
    contract_name  TEXT NOT NULL,
    passed         INTEGER NOT NULL,
    failure_reason TEXT,
    span_id        TEXT,
    created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_cr_trace ON contract_results(trace_id);

CREATE TABLE IF NOT EXISTS ledger_findings (
    id         TEXT PRIMARY KEY,
    trace_id   TEXT NOT NULL REFERENCES traces(id),
    kind       TEXT NOT NULL,       -- "hallucination" | "efficiency" | ...
    span_id    TEXT,
    detail     JSON,
    severity   TEXT,
    verdict    JSON,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lf_trace ON ledger_findings(trace_id);

CREATE TABLE IF NOT EXISTS schema_meta (version INTEGER NOT NULL);
