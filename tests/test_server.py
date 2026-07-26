"""Phase G tests — FastAPI read-only server + bind-security guard."""

from __future__ import annotations

import pytest

from wesh_eval.models import (
    ContractResult,
    LedgerFinding,
    Span,
    SpanType,
    TokenUsage,
    Trace,
    TraceStatus,
)

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from wesh_eval.storage.sqlite import SQLiteRepository
    from wesh_eval import config as cfgmod

    monkeypatch.chdir(tmp_path)
    cfgmod.reset_config()
    r = SQLiteRepository(path=str(tmp_path / "srv.db"))
    yield r
    r.close()
    cfgmod.reset_config()


@pytest.fixture
def client(repo):
    from wesh_eval.server.app import create_app

    # seed a trace with a root + child span, contracts, findings
    t = Trace(id="T1", agent_id="agent-a", source="inline", status=TraceStatus.OK)
    repo.insert_trace(t)
    root = Span(id="S0", trace_id="T1", name="invoke_agent", type=SpanType.INVOKE_AGENT, sequence=0)
    child = Span(
        id="S1",
        trace_id="T1",
        parent_id="S0",
        name="chat",
        type=SpanType.CHAT,
        sequence=1,
        input_messages=[{"role": "user", "content": "check order REF-9"}],
        output_messages=[
            {
                "role": "assistant",
                "content": "on it",
                "tool_calls": [{"function": {"name": "orders_db"}}],
            }
        ],
    )
    repo.insert_span(root)
    repo.insert_span(child)
    repo.save_contract_results("T1", [ContractResult(contract_name="c1", passed=True)])
    repo.save_ledger_findings("T1", [LedgerFinding(kind="efficiency:excess_steps", detail={})])
    return TestClient(create_app(repo=repo))


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_list_traces(client):
    r = client.get("/api/traces")
    assert r.status_code == 200
    data = r.json()
    assert len(data) == 1
    assert data[0]["id"] == "T1"


def test_list_traces_filter_by_agent(client):
    assert len(client.get("/api/traces", params={"agent_id": "agent-a"}).json()) == 1
    assert len(client.get("/api/traces", params={"agent_id": "nope"}).json()) == 0


def test_get_trace(client):
    r = client.get("/api/traces/T1")
    assert r.status_code == 200
    assert r.json()["agent_id"] == "agent-a"


def test_get_trace_404(client):
    assert client.get("/api/traces/missing").status_code == 404


def test_get_spans_tree(client):
    r = client.get("/api/traces/T1/spans")
    assert r.status_code == 200
    tree = r.json()
    assert len(tree) == 1  # one root
    assert tree[0]["id"] == "S0"
    assert tree[0]["children"][0]["id"] == "S1"


def test_get_spans_flat(client):
    r = client.get("/api/traces/T1/spans", params={"tree": "false"})
    assert len(r.json()) == 2


def test_get_contracts(client):
    r = client.get("/api/traces/T1/contracts")
    assert r.status_code == 200
    assert r.json()[0]["contract_name"] == "c1"


def test_get_findings(client):
    r = client.get("/api/traces/T1/findings")
    assert r.json()[0]["kind"] == "efficiency:excess_steps"


class TestMessageSearch:
    """Captured prompts/responses are searchable over the API, so the debugger can
    ask content questions without pulling whole traces client-side."""

    def test_trace_messages_ordered_prompt_then_response(self, client):
        r = client.get("/api/traces/T1/messages")
        assert r.status_code == 200
        data = r.json()
        assert [(m["direction"], m["role"]) for m in data] == [
            ("input", "user"),
            ("output", "assistant"),
        ]
        # the verbatim message travels with the record, not just the derived text
        assert data[0]["message"] == {"role": "user", "content": "check order REF-9"}
        assert data[1]["tool_name"] == "orders_db"

    def test_filters(self, client):
        assert len(client.get("/api/traces/T1/messages", params={"role": "user"}).json()) == 1
        assert (
            len(client.get("/api/traces/T1/messages", params={"direction": "output"}).json())
            == 1
        )
        found = client.get("/api/messages", params={"contains": "ref-9"}).json()
        assert [m["span_id"] for m in found] == ["S1"]
        assert client.get("/api/messages", params={"contains": "absent"}).json() == []

    def test_limit_and_cross_trace_scope(self, client):
        assert len(client.get("/api/messages").json()) == 2
        assert len(client.get("/api/messages", params={"limit": 1}).json()) == 1
        assert client.get("/api/messages", params={"trace_id": "nope"}).json() == []

    def test_rejects_unknown_direction(self, client):
        assert client.get("/api/messages", params={"direction": "sideways"}).status_code == 422

    def test_limit_ceiling_enforced(self, client):
        assert client.get("/api/messages", params={"limit": 100000}).status_code == 422


class TestStatsEndpoints:
    """Fleet analytics over HTTP (spec 05 §6) — cross-trace, not per-trace."""

    @pytest.fixture
    def stats_client(self, repo):
        from wesh_eval.models import FindingImpact
        from wesh_eval.server.app import create_app

        t = Trace(id="TS", agent_id="agent-a", source="inline", status=TraceStatus.OK)
        repo.insert_trace(t)
        repo.insert_span(
            Span(
                id="SS", trace_id="TS", name="chat", type=SpanType.CHAT, sequence=0,
                model="gpt-4o", provider="openai", cost_usd=0.02,
                tokens=TokenUsage(input_tokens=100, output_tokens=10,
                                  cache_read_tokens=300),
            )
        )
        repo.finalize_trace(
            t.id, status=TraceStatus.OK, output=None,
            total_duration_ms=250.0, ended_at=t.created_at,
        )
        repo.save_ledger_findings("TS", [
            LedgerFinding(
                kind="efficiency:redundant_tool_call",
                impact=FindingImpact(cost_usd=0.5, duration_ms=100.0, tokens=40),
            ),
        ])
        repo.save_contract_results("TS", [
            ContractResult(contract_name="cited-source", passed=False),
        ])
        return TestClient(create_app(repo=repo))

    def test_finding_stats_ranked(self, stats_client):
        r = stats_client.get("/api/stats/findings", params={"agent_id": "agent-a"})
        assert r.status_code == 200
        top = r.json()[0]
        assert top["kind"] == "efficiency:redundant_tool_call"
        assert top["cost_usd"] == 0.5
        assert top["traces_affected"] == 1

    def test_contract_stats_include_the_rate(self, stats_client):
        row = stats_client.get("/api/stats/contracts").json()[0]
        assert row["contract_name"] == "cited-source"
        assert row["failure_rate"] == 1.0

    def test_trace_stats_include_means(self, stats_client):
        data = stats_client.get("/api/stats/traces", params={"agent_id": "agent-a"}).json()
        assert data["traces"] == 1
        assert data["by_status"] == {"ok": 1}
        assert data["mean_duration_ms"] == 250.0

    def test_model_stats_expose_derived_cache_fields(self, stats_client):
        row = stats_client.get("/api/stats/models").json()[0]
        assert row["model"] == "gpt-4o"
        assert row["prompt_tokens"] == 400  # 100 uncached + 300 cached
        assert row["cache_hit_rate"] == 0.75

    def test_cache_report(self, stats_client):
        data = stats_client.get("/api/stats/cache").json()
        assert data["hit_rate"] == 0.75
        assert data["models"][0]["savings_usd"] > 0

    def test_bad_timestamp_is_a_400_not_a_silent_full_window(self, stats_client):
        r = stats_client.get("/api/stats/findings", params={"since": "yesterday"})
        assert r.status_code == 400
        assert "ISO-8601" in r.json()["detail"]

    def test_window_filters(self, stats_client):
        assert stats_client.get(
            "/api/stats/findings", params={"since": "2099-01-01T00:00:00"}
        ).json() == []
        assert stats_client.get(
            "/api/stats/findings", params={"until": "2099-01-01T00:00:00"}
        ).json() != []


def test_list_agents(client):
    r = client.get("/api/agents")
    assert r.status_code == 200
    assert r.json()[0]["agent_id"] == "agent-a"


class TestBindSecurity:
    def test_loopback_allowed(self):
        from wesh_eval.server.app import _check_bind_security

        assert _check_bind_security("127.0.0.1") is None  # no token needed
        assert _check_bind_security("localhost") is None

    def test_remote_refused_without_optin(self, monkeypatch):
        from wesh_eval.server.app import _check_bind_security

        monkeypatch.delenv("WESH_EVAL_ALLOW_REMOTE", raising=False)
        with pytest.raises(RuntimeError):
            _check_bind_security("0.0.0.0")

    def test_remote_requires_token(self, monkeypatch):
        from wesh_eval.server.app import _check_bind_security

        monkeypatch.setenv("WESH_EVAL_ALLOW_REMOTE", "true")
        monkeypatch.delenv("WESH_EVAL_TOKEN", raising=False)
        with pytest.raises(RuntimeError, match="WESH_EVAL_TOKEN"):
            _check_bind_security("0.0.0.0")

    def test_remote_allowed_with_optin_and_token(self, monkeypatch):
        from wesh_eval.server.app import _check_bind_security

        monkeypatch.setenv("WESH_EVAL_ALLOW_REMOTE", "true")
        monkeypatch.setenv("WESH_EVAL_TOKEN", "s3cret")
        assert _check_bind_security("0.0.0.0") == "s3cret"


class TestTokenAuth:
    def test_token_required_when_set(self, repo):
        from wesh_eval.server.app import create_app

        client = TestClient(create_app(repo=repo, require_token="s3cret"))
        # health is exempt
        assert client.get("/api/health").status_code == 200
        # protected endpoints require the token
        assert client.get("/api/traces").status_code == 401
        ok = client.get("/api/traces", headers={"Authorization": "Bearer s3cret"})
        assert ok.status_code == 200

    def test_wrong_token_rejected(self, repo):
        from wesh_eval.server.app import create_app

        client = TestClient(create_app(repo=repo, require_token="s3cret"))
        r = client.get("/api/traces", headers={"Authorization": "Bearer wrong"})
        assert r.status_code == 401
