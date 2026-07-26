"""Phase A foundation tests: models, config, lifecycle, migrations."""

from __future__ import annotations

import pytest

from wesh_eval.models import (
    Span,
    SpanType,
    TokenUsage,
    Trace,
    TraceStatus,
    ContractReport,
    ContractResult,
)
from wesh_eval._util import new_ulid


def test_ulid_is_sortable_and_unique():
    ids = [new_ulid() for _ in range(100)]
    assert len(set(ids)) == 100
    assert all(len(i) == 26 for i in ids)


def test_span_finalize_derives_duration():
    s = Span(trace_id="t", name="chat", type=SpanType.CHAT)
    s.finalize()
    assert s.end_time is not None
    assert s.duration_ms is not None
    assert s.duration_ms >= 0


def test_token_usage_total():
    assert TokenUsage(input_tokens=3, output_tokens=4).total == 7


def test_trace_defaults():
    t = Trace(agent_id="a", source="inline")
    assert t.status == TraceStatus.RUNNING
    assert t.schema_version == 3
    assert t.total_cost_usd == 0.0


def test_contract_report_render_and_props():
    rep = ContractReport(
        trace_id="t1",
        results=[
            ContractResult(contract_name="ok", passed=True),
            ContractResult(
                contract_name="bad", passed=False, failure_reason="x", span_id="s1"
            ),
        ],
    )
    assert rep.failed is True
    assert len(rep.violations) == 1
    text = rep.render()
    assert "PASS" in text and "FAIL" in text
    assert "s1" in text


class TestConfig:
    def test_defaults(self, monkeypatch, tmp_path):
        from wesh_eval import config as cfgmod

        monkeypatch.delenv("WESH_EVAL_CAPTURE_CONTENT", raising=False)
        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cfg = cfgmod.load_config()
        assert cfg.storage.backend == "sqlite"
        assert cfg.capture.content is True
        assert cfg.server.host == "127.0.0.1"

    def test_env_overrides_content_flag(self, monkeypatch, tmp_path):
        from wesh_eval import config as cfgmod

        monkeypatch.setenv("WESH_EVAL_CAPTURE_CONTENT", "false")
        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cfg = cfgmod.load_config()
        assert cfg.capture.content is False

    def test_mongo_env_overrides(self, monkeypatch, tmp_path):
        from wesh_eval import config as cfgmod

        monkeypatch.setenv("WESH_EVAL_DB", "mongo")
        monkeypatch.setenv("WESH_EVAL_MONGO_URI", "mongodb://mongo:27017")
        monkeypatch.setenv("WESH_EVAL_MONGO_DB", "custom")
        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cfg = cfgmod.load_config()
        assert cfg.storage.backend == "mongo"
        assert cfg.storage.mongo_uri == "mongodb://mongo:27017"
        assert cfg.storage.mongo_db == "custom"
        cfgmod.reset_config()

    def test_yaml_loading(self, monkeypatch, tmp_path):
        from wesh_eval import config as cfgmod

        (tmp_path / "wesh-eval.yaml").write_text(
            "storage:\n  backend: sqlite\n  sqlite:\n    path: ./x.db\n"
            "server:\n  port: 9999\n"
            "agents:\n  support:\n    contracts: ./c.yaml\n"
        )
        monkeypatch.delenv("WESH_EVAL_CAPTURE_CONTENT", raising=False)
        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cfg = cfgmod.load_config()
        assert cfg.storage.sqlite_path == "./x.db"
        assert cfg.server.port == 9999
        assert cfg.agent("support").contracts == "./c.yaml"

    def test_configure_override(self, monkeypatch, tmp_path):
        from wesh_eval import config as cfgmod

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cfgmod.configure(capture={"content": False})
        assert cfgmod.get_config().capture.content is False
        cfgmod.reset_config()


class TestLifecycle:
    @pytest.fixture
    def repo(self, tmp_path):
        from wesh_eval.storage.sqlite import SQLiteRepository

        r = SQLiteRepository(path=str(tmp_path / "life.db"))
        yield r
        r.close()

    def test_full_lifecycle(self, repo, monkeypatch, tmp_path):
        from wesh_eval import lifecycle
        from wesh_eval import config as cfgmod

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()

        t = lifecycle.start_trace("agent-x", metadata={"git": "abc"}, repo=repo)
        assert repo.get_trace(t.id).status == TraceStatus.RUNNING

        s1 = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            tokens=TokenUsage(input_tokens=10, output_tokens=20),
            cost_usd=0.005,
        )
        lifecycle.on_span_complete(t, s1, repo=repo)
        s2 = Span(trace_id=t.id, name="tool", type=SpanType.EXECUTE_TOOL)
        lifecycle.on_span_complete(t, s2, repo=repo)

        assert t.span_count == 2
        # sequence assigned monotonically
        spans = repo.get_spans(t.id)
        assert [s.sequence for s in spans] == [0, 1]

        result = lifecycle.end_trace(t, output={"done": True}, repo=repo)
        assert result.status == TraceStatus.OK
        assert result.output == {"done": True}
        assert result.total_cost_usd == pytest.approx(0.005)
        assert result.total_tokens == 30
        assert result.total_duration_ms is not None
        cfgmod.reset_config()

    def test_content_capture_disabled_strips_content(self, repo, monkeypatch, tmp_path):
        from wesh_eval import lifecycle
        from wesh_eval import config as cfgmod

        monkeypatch.setenv("WESH_EVAL_CAPTURE_CONTENT", "false")
        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()

        t = lifecycle.start_trace("agent-x", repo=repo)
        s = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            input_messages=[{"role": "user", "content": "secret"}],
            system_instructions="hidden",
        )
        lifecycle.on_span_complete(t, s, repo=repo)
        got = repo.get_spans(t.id)[0]
        assert got.input_messages is None
        assert got.system_instructions is None
        cfgmod.reset_config()

def test_public_api_accessors_resolve():
    """Lazy __getattr__ in __init__ must resolve every public name without
    recursion (guards the model-submodule recursion regression)."""
    import wesh_eval as w

    for name in ["trace", "ingest", "model", "run_contracts", "detect_regression"]:
        assert getattr(w, name) is not None
    assert hasattr(w.model, "call")
    with pytest.raises(AttributeError):
        _ = w.does_not_exist



def test_migrations_apply(tmp_path):
    import sqlite3
    from wesh_eval.storage.migrations import apply_pending, current_version, target_version

    conn = sqlite3.connect(str(tmp_path / "m.db"))
    assert current_version(conn) == 0
    version = apply_pending(conn)
    assert version == target_version()
    assert version >= 1
    # idempotent: re-applying does nothing
    assert apply_pending(conn) == version
    # tables exist
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert {"traces", "spans", "contract_results", "ledger_findings"} <= tables
    conn.close()
