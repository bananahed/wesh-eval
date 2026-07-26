"""Tests for normalized content storage — migrations 004/005 (spec 01 §3.1).

Prompts and responses moved out of the single opaque `spans.content` JSON blob
into `span_messages` (one row per message) + `span_content`. What must hold:

  - content is queryable by SQL/role/tool/text, not just retrievable
  - nothing is stored twice, and nothing is stripped from the response
  - traces captured before the migration become queryable too (005 backfill)
  - a DB written by older code still reads correctly (legacy blob fallback)
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from wesh_eval.models import Span, SpanType, Trace


@pytest.fixture
def repo(tmp_path):
    from wesh_eval.storage.sqlite import SQLiteRepository

    r = SQLiteRepository(path=str(tmp_path / "content.db"))
    yield r
    r.close()


def _seed(repo, trace_id="T1"):
    """A chat span (messages + system instructions + parsed output) followed by a
    tool span, i.e. the shapes the capture surfaces actually produce."""
    chat_id, tool_id = f"{trace_id}-S1", f"{trace_id}-S2"
    repo.insert_trace(Trace(id=trace_id, agent_id="a", source="inline"))
    repo.insert_span(
        Span(
            id=chat_id,
            trace_id=trace_id,
            name="chat",
            type=SpanType.CHAT,
            input_messages=[
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "check order REF-9"},
            ],
            output_messages=[
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "looking it up"}],
                    "tool_calls": [{"function": {"name": "orders_db"}}],
                }
            ],
            system_instructions="be terse",
            output_parsed={"status": "pending"},
        )
    )
    repo.insert_span(
        Span(
            id=tool_id,
            trace_id=trace_id,
            name="orders_db",
            type=SpanType.EXECUTE_TOOL,
            sequence=1,
            tool_name="orders_db",
            output_messages=[
                {"role": "tool", "name": "orders_db", "content": "REF-9: shipped"}
            ],
        )
    )
    return chat_id, tool_id


class TestQueryableBySQL:
    """The point of the change: content answers SQL questions directly."""

    def test_messages_are_rows_with_derived_columns(self, repo):
        chat, tool = _seed(repo)
        rows = repo._conn.execute(
            "SELECT span_id, direction, position, role, tool_name, text "
            "FROM span_messages ORDER BY span_id, direction, position"
        ).fetchall()
        assert [(r["span_id"], r["direction"], r["position"], r["role"]) for r in rows] == [
            (chat, "input", 0, "system"),
            (chat, "input", 1, "user"),
            (chat, "output", 0, "assistant"),
            (tool, "output", 0, "tool"),
        ]
        # derived text is flattened from whatever shape the provider used
        by_id = {(r["span_id"], r["direction"], r["position"]): r for r in rows}
        assert by_id[(chat, "output", 0)]["text"] == "looking it up"
        assert by_id[(chat, "output", 0)]["tool_name"] == "orders_db"
        assert by_id[(tool, "output", 0)]["tool_name"] == "orders_db"

    def test_aggregate_across_traces_without_unpacking_json(self, repo):
        _seed(repo, trace_id="T1")
        _seed(repo, trace_id="T2")
        n = repo._conn.execute(
            "SELECT COUNT(*) FROM span_messages WHERE role = 'user' AND text LIKE '%REF-9%'"
        ).fetchone()[0]
        assert n == 2

    def test_non_message_payloads_have_their_own_columns(self, repo):
        chat, _ = _seed(repo)
        row = repo._conn.execute(
            "SELECT system_instructions, output_parsed, offload_path "
            "FROM span_content WHERE span_id=?",
            (chat,),
        ).fetchone()
        assert row["system_instructions"] == "be terse"
        assert json.loads(row["output_parsed"]) == {"status": "pending"}
        assert row["offload_path"] is None

    def test_span_content_row_only_when_there_is_something_to_store(self, repo):
        chat, _ = _seed(repo)
        # the tool span has messages but no system_instructions/output_parsed
        ids = [
            r[0] for r in repo._conn.execute("SELECT span_id FROM span_content").fetchall()
        ]
        assert ids == [chat]


class TestNoDuplicationOrLoss:
    def test_messages_stored_once(self, repo):
        """span_messages is the store for messages, not a second copy of them."""
        chat, _ = _seed(repo)
        legacy = repo._conn.execute(
            "SELECT content FROM spans WHERE id=?", (chat,)
        ).fetchone()
        assert legacy["content"] is None  # the old blob is no longer written
        content_row = repo._conn.execute(
            "SELECT * FROM span_content WHERE span_id=?", (chat,)
        ).fetchone()
        assert "input_messages" not in content_row.keys()

    def test_full_roundtrip_is_exact(self, repo):
        _seed(repo)
        s1, s2 = repo.get_spans("T1")
        assert s1.input_messages == [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "check order REF-9"},
        ]
        assert s1.output_messages == [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "looking it up"}],
                "tool_calls": [{"function": {"name": "orders_db"}}],
            }
        ]
        assert s1.system_instructions == "be terse"
        assert s1.output_parsed == {"status": "pending"}
        assert s2.output_messages[0]["content"] == "REF-9: shipped"
        assert s2.input_messages is None  # absent stays absent, not []

    def test_deleting_a_span_cascades_to_its_content(self, repo):
        """Content is owned by its span — pruning one must not hit an FK error."""
        chat, _ = _seed(repo)
        repo._conn.execute("DELETE FROM spans WHERE id=?", (chat,))
        repo._conn.commit()
        assert (
            repo._conn.execute(
                "SELECT COUNT(*) FROM span_messages WHERE span_id=?", (chat,)
            ).fetchone()[0]
            == 0
        )
        assert (
            repo._conn.execute(
                "SELECT COUNT(*) FROM span_content WHERE span_id=?", (chat,)
            ).fetchone()[0]
            == 0
        )

    def test_rewriting_content_replaces_rather_than_duplicates(self, repo):
        """Deterministic row ids keep a retried content write idempotent."""
        chat, _ = _seed(repo)
        span = repo.get_spans("T1")[0]
        repo._write_content(span)  # e.g. a retried write for the same span
        repo._conn.commit()
        n = repo._conn.execute(
            "SELECT COUNT(*) FROM span_messages WHERE span_id=?", (chat,)
        ).fetchone()[0]
        assert n == 3

    def test_one_query_for_all_messages_in_a_trace(self, repo):
        """get_spans must not go N+1 over spans to assemble content."""
        _seed(repo)
        seen: list[str] = []
        repo._conn.set_trace_callback(seen.append)
        try:
            repo.get_spans("T1")
        finally:
            repo._conn.set_trace_callback(None)
        assert sum("span_messages" in sql for sql in seen) == 1


class TestOffload:
    @pytest.fixture
    def offload_repo(self, tmp_path):
        from wesh_eval.storage.sqlite import SQLiteRepository

        r = SQLiteRepository(
            path=str(tmp_path / "off.db"),
            content_offload=True,
            offload_dir=str(tmp_path / "traces"),
        )
        yield r
        r.close()

    def test_structure_indexed_but_payload_stays_out_of_the_db(self, offload_repo):
        _seed(offload_repo)
        rows = offload_repo._conn.execute(
            "SELECT role, tool_name, text, message FROM span_messages ORDER BY id"
        ).fetchall()
        assert [r["role"] for r in rows] == ["system", "user", "assistant", "tool"]
        assert all(r["text"] is None and r["message"] is None for r in rows)
        # ...and the payload is still readable through the pointer
        s1 = offload_repo.get_spans("T1")[0]
        assert s1.input_messages[1] == {"role": "user", "content": "check order REF-9"}
        assert s1.output_parsed == {"status": "pending"}

    def test_missing_offload_file_degrades_instead_of_raising(self, offload_repo, tmp_path):
        _seed(offload_repo)
        for f in (tmp_path / "traces" / "T1").glob("*.json"):
            f.unlink()
        s1 = offload_repo.get_spans("T1")[0]
        assert s1.input_messages is None  # payload gone, but the read still works
        assert s1.name == "chat"


# --------------------------------------------------------------------------- #
# migration 004/005 against a database written by older code
# --------------------------------------------------------------------------- #
def _v3_database(path: Path) -> sqlite3.Connection:
    """A store as migration 003 left it: content packed in spans.content."""
    from wesh_eval.storage import migrations as M

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    for name in (
        "001_initial.sql",
        "002_reasoning_cache_tokens.sql",
        "003_reasoning_column.sql",
    ):
        conn.executescript((Path(M.__file__).parent / name).read_text())
    conn.execute("DELETE FROM schema_meta")
    conn.execute("INSERT INTO schema_meta (version) VALUES (3)")
    conn.execute(
        "INSERT INTO traces (id,agent_id,status,schema_version,total_cost_usd,"
        "total_tokens,span_count,created_at,source) "
        "VALUES ('T','a','ok',3,0,0,1,'2026-01-01T00:00:00','inline')"
    )
    return conn


def _insert_legacy_span(conn, span_id, content, reasoning=None):
    conn.execute(
        "INSERT INTO spans (id,trace_id,name,type,status,sequence,start_time,content,reasoning) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (
            span_id,
            "T",
            "chat",
            "chat",
            "ok",
            0,
            "2026-01-01T00:00:00",
            json.dumps(content),
            reasoning,
        ),
    )
    conn.commit()


def test_migration_is_additive(tmp_path):
    from wesh_eval.storage import migrations as M

    conn = _v3_database(tmp_path / "v3.db")
    _insert_legacy_span(conn, "S", {"system_instructions": "old"})
    version = M.apply_pending(conn)

    assert version >= 5
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"span_content", "span_messages"} <= tables
    # the legacy column is left in place, untouched — a rollback still reads
    assert "content" in {r[1] for r in conn.execute("PRAGMA table_info(spans)")}
    assert conn.execute("SELECT content FROM spans WHERE id='S'").fetchone()[0] is not None
    conn.close()


def test_backfill_makes_old_traces_queryable(tmp_path):
    from wesh_eval.storage import migrations as M
    from wesh_eval.storage.sqlite import SQLiteRepository

    path = tmp_path / "old.db"
    conn = _v3_database(path)
    _insert_legacy_span(
        conn,
        "S",
        {
            "input_messages": [{"role": "user", "content": "check order REF-9"}],
            "output_messages": [
                {"role": "tool", "name": "orders_db", "content": "shipped"}
            ],
            "system_instructions": "be terse",
            "reasoning": "look it up",
            "output_parsed": {"status": "pending"},
        },
        reasoning="look it up",
    )
    M.apply_pending(conn)
    conn.close()

    repo = SQLiteRepository(path=str(path))
    # the pre-migration trace is now searchable like any new one
    found = repo.query_messages(contains="REF-9")
    assert [(m.span_id, m.role, m.position) for m in found] == [("S", "user", 0)]
    assert found[0].message == {"role": "user", "content": "check order REF-9"}
    assert repo.query_messages(role="tool")[0].tool_name == "orders_db"
    # and still round-trips whole
    span = repo.get_spans("T")[0]
    assert span.system_instructions == "be terse"
    assert span.output_parsed == {"status": "pending"}
    assert span.reasoning == "look it up"
    repo.close()


def test_backfill_indexes_offloaded_legacy_content_without_copying_it(tmp_path):
    from wesh_eval.storage import migrations as M
    from wesh_eval.storage.sqlite import SQLiteRepository

    payload_file = tmp_path / "S.json"
    payload_file.write_text(
        json.dumps(
            {
                "input_messages": [{"role": "user", "content": "secret payload"}],
                "output_messages": None,
                "system_instructions": "be terse",
                "reasoning": None,
                "output_parsed": None,
            }
        )
    )
    path = tmp_path / "off.db"
    conn = _v3_database(path)
    _insert_legacy_span(conn, "S", {"_offload": str(payload_file)})
    M.apply_pending(conn)
    conn.close()

    repo = SQLiteRepository(path=str(path))
    row = repo._conn.execute(
        "SELECT role, text, message FROM span_messages WHERE span_id='S'"
    ).fetchone()
    assert row["role"] == "user"  # structure indexed
    assert row["text"] is None and row["message"] is None  # payload stayed on disk
    assert repo.get_spans("T")[0].input_messages == [
        {"role": "user", "content": "secret payload"}
    ]
    repo.close()


def test_read_falls_back_to_legacy_blob_when_backfill_did_not_run(tmp_path):
    """Defensive: a row the backfill never reached must still read correctly."""
    from wesh_eval.storage.sqlite import SQLiteRepository

    path = tmp_path / "partial.db"
    repo = SQLiteRepository(path=str(path))  # applies every migration
    repo.insert_trace(Trace(id="T", agent_id="a", source="inline"))
    repo._conn.execute(
        "INSERT INTO spans (id,trace_id,name,type,status,sequence,start_time,content) "
        "VALUES ('S','T','chat','chat','ok',0,'2026-01-01T00:00:00',?)",
        (json.dumps({"input_messages": [{"role": "user", "content": "legacy"}]}),),
    )
    repo._conn.commit()
    span = repo.get_spans("T")[0]
    assert span.input_messages == [{"role": "user", "content": "legacy"}]
    repo.close()


def test_unparseable_legacy_blob_does_not_break_the_migration(tmp_path):
    from wesh_eval.storage import migrations as M
    from wesh_eval.storage.sqlite import SQLiteRepository

    path = tmp_path / "junk.db"
    conn = _v3_database(path)
    conn.execute(
        "INSERT INTO spans (id,trace_id,name,type,status,sequence,start_time,content) "
        "VALUES ('S','T','chat','chat','ok',0,'2026-01-01T00:00:00','not json')"
    )
    conn.commit()
    assert M.apply_pending(conn) >= 5
    conn.close()

    repo = SQLiteRepository(path=str(path))
    assert repo.get_spans("T")[0].input_messages is None
    repo.close()


def test_migration_006_backfills_the_aggregate_key(tmp_path):
    """A v3 store's existing findings/contracts must become groupable by agent,
    not just newly written ones — otherwise the fleet view silently omits history."""
    from wesh_eval.storage import migrations as M
    from wesh_eval.storage.sqlite import SQLiteRepository

    path = tmp_path / "v3agg.db"
    conn = _v3_database(path)
    conn.execute(
        "INSERT INTO ledger_findings (id,trace_id,kind,detail,severity,created_at) "
        "VALUES ('F','T','efficiency:redundant_tool_call','{}','warn','2026-01-01T00:00:00')"
    )
    conn.execute(
        "INSERT INTO contract_results (id,trace_id,contract_name,passed,created_at) "
        "VALUES ('C','T','cited-source',0,'2026-01-01T00:00:00')"
    )
    conn.commit()
    assert M.apply_pending(conn) >= 6
    conn.close()

    repo = SQLiteRepository(path=str(path))
    # 'a' is the agent _v3_database gives its seeded trace
    assert [s.kind for s in repo.finding_stats(agent_id="a")] == [
        "efficiency:redundant_tool_call"
    ]
    assert [s.contract_name for s in repo.contract_stats(agent_id="a")] == [
        "cited-source"
    ]
    # impact is nullable and sums to zero for rows that predate attribution
    assert repo.finding_stats(agent_id="a")[0].cost_usd == 0.0
    repo.close()


def test_migration_006_adds_the_missing_traces_created_index(tmp_path):
    """list_traces has always ordered by created_at with no index — a full scan
    and sort on every page of the fleet view."""
    from wesh_eval.storage.sqlite import SQLiteRepository

    repo = SQLiteRepository(path=str(tmp_path / "idx.db"))
    plan = " | ".join(
        str(r[-1])
        for r in repo._conn.execute(
            "EXPLAIN QUERY PLAN SELECT * FROM traces ORDER BY created_at DESC LIMIT 50"
        )
    )
    assert "idx_traces_created" in plan, plan
    # without the index SQLite adds "USE TEMP B-TREE FOR ORDER BY" — sorting the
    # whole table to return one page
    assert "TEMP B-TREE" not in plan, plan
    repo.close()


def test_migration_005_is_rerunnable(tmp_path):
    from wesh_eval.storage import migrations as M

    conn = _v3_database(tmp_path / "twice.db")
    _insert_legacy_span(
        conn, "S", {"input_messages": [{"role": "user", "content": "hi"}]}
    )
    M.apply_pending(conn)
    module = __import__(
        "wesh_eval.storage.migrations.005_backfill_span_content",
        fromlist=["upgrade"],
    )
    module.upgrade(conn)  # apply the data migration a second time
    n = conn.execute("SELECT COUNT(*) FROM span_messages").fetchone()[0]
    assert n == 1
    conn.close()
