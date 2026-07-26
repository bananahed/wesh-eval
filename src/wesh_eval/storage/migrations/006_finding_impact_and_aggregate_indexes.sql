-- 006_finding_impact_and_aggregate_indexes.sql (spec 05 §3.3 — additive-first).
--
-- Makes cross-trace aggregation possible and cheap. Three things:
--
-- 1. Finding impact (spec 05 §2). Efficiency findings carry what fixing them
--    would have returned, computed by the ledger at end_trace while the spans are
--    already in hand. FLAT columns, not JSON: the whole point is that a fleet
--    aggregate is `SUM(impact_cost_usd)` over an index, and a per-row JSON
--    extract in the aggregate would defeat that.
--
-- 2. Denormalized agent_id on findings and contract results (D17). Grouping "by
--    agent" needs the key on the rows being grouped. MongoDB has no cheap join,
--    so a join-based design would be fine here and degrade there — and these two
--    tables are written once per trace in the finalize path, where resolving the
--    agent costs one indexed read per *trace*, not per artefact. (Spans are
--    deliberately excluded: they are hot-path, once per artefact.) agent_id is
--    immutable for a trace, so the copy cannot drift.
--
-- 3. The indexes those aggregates need — plus idx_traces_created, which is an
--    old bug: list_traces has always ORDERed by created_at with no index on it,
--    i.e. a full scan and sort on every page of the trace list.

ALTER TABLE ledger_findings  ADD COLUMN agent_id           TEXT;
ALTER TABLE ledger_findings  ADD COLUMN impact_cost_usd    REAL;
ALTER TABLE ledger_findings  ADD COLUMN impact_duration_ms REAL;
ALTER TABLE ledger_findings  ADD COLUMN impact_tokens      INTEGER;
ALTER TABLE contract_results ADD COLUMN agent_id           TEXT;

-- Backfill from the parent trace. A correlated subquery rather than UPDATE ... FROM,
-- which needs SQLite >= 3.33 and would make the migration refuse to run on older builds.
UPDATE ledger_findings
   SET agent_id = (SELECT agent_id FROM traces WHERE traces.id = ledger_findings.trace_id)
 WHERE agent_id IS NULL;
UPDATE contract_results
   SET agent_id = (SELECT agent_id FROM traces WHERE traces.id = contract_results.trace_id)
 WHERE agent_id IS NULL;

CREATE INDEX IF NOT EXISTS idx_lf_agent      ON ledger_findings(agent_id, created_at);
CREATE INDEX IF NOT EXISTS idx_lf_kind       ON ledger_findings(kind);
CREATE INDEX IF NOT EXISTS idx_cr_agent      ON contract_results(agent_id, created_at);
CREATE INDEX IF NOT EXISTS idx_cr_name       ON contract_results(contract_name);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at);
