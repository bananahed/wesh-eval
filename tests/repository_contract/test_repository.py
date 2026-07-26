"""Shared repository contract tests (spec 01 §3.3).

Both backends must pass this identical suite so behavior is provably identical and
the UI/API never need to know which backend is active. SQLite runs here by
default; the MongoDB backend (optional extra) plugs into the same cases via its
own fixture when available.

BackgroundRepository is parametrized here too: it is a Repository like any other,
so wrapping a backend must not change a single observable behavior — the async
adapter is only allowed to move *when* work happens, never *what* is stored.
"""

from __future__ import annotations

import pytest

from datetime import timedelta

from wesh_eval.models import (
    ContractResult,
    FindingImpact,
    LedgerFinding,
    Span,
    SpanType,
    TokenUsage,
    Trace,
    TraceStatus,
    Verdict,
)
from wesh_eval._util import utcnow

_MONGO_AVAILABLE: bool | None = None


def _mongo_available(uri: str) -> bool:
    """Probe MongoDB reachability once and cache the result (avoids repeated
    connection timeouts across the many parametrized cases)."""
    global _MONGO_AVAILABLE
    if _MONGO_AVAILABLE is None:
        try:
            import pymongo

            client = pymongo.MongoClient(uri, serverSelectionTimeoutMS=500)
            client.admin.command("ping")
            client.close()
            _MONGO_AVAILABLE = True
        except Exception:
            _MONGO_AVAILABLE = False
    return _MONGO_AVAILABLE


@pytest.fixture(params=["sqlite", "sqlite+background", "mongo"])
def repo(request, tmp_path):
    """Shared fixture — runs every case against BOTH backends (spec 01 §3.3),
    plus the non-blocking BackgroundRepository wrapper.

    The MongoDB backend requires pymongo + a reachable mongod; if either is
    absent the mongo parametrization is skipped, so the suite still proves SQLite
    locally and both in CI where Mongo is available.
    """
    backend = request.param
    if backend == "sqlite":
        from wesh_eval.storage.sqlite import SQLiteRepository

        r = SQLiteRepository(path=str(tmp_path / "test.db"))
        yield r
        r.close()
        return

    if backend == "sqlite+background":
        from wesh_eval.storage.background import BackgroundRepository
        from wesh_eval.storage.sqlite import SQLiteRepository

        # No flush() calls anywhere in the suite: reads are queued behind pending
        # writes, so every case below must pass unchanged. That is the contract.
        r = BackgroundRepository(SQLiteRepository(path=str(tmp_path / "bg.db")))
        yield r
        r.close()
        return

    # mongo
    pymongo = pytest.importorskip("pymongo")
    import os
    import uuid

    from wesh_eval.storage.mongo import MongoRepository

    uri = os.environ.get("WESH_EVAL_TEST_MONGO_URI", "mongodb://localhost:27017")
    if not _mongo_available(uri):
        pytest.skip("no reachable MongoDB for repository-contract parity test")

    import pymongo as _pm

    client = _pm.MongoClient(uri, serverSelectionTimeoutMS=500)
    dbname = f"wesh_eval_test_{uuid.uuid4().hex[:8]}"
    r = MongoRepository(db=dbname, client=client)
    yield r
    client.drop_database(dbname)
    r.close()


def _make_trace(agent_id="agent-1", **kw) -> Trace:
    return Trace(agent_id=agent_id, source="inline", **kw)


def _make_span(trace_id, seq=0, **kw) -> Span:
    kw.setdefault("name", "chat")
    kw.setdefault("type", SpanType.CHAT)
    return Span(trace_id=trace_id, sequence=seq, **kw)


def test_insert_and_get_trace(repo):
    t = _make_trace()
    repo.insert_trace(t)
    got = repo.get_trace(t.id)
    assert got is not None
    assert got.id == t.id
    assert got.agent_id == "agent-1"
    assert got.status == TraceStatus.RUNNING


def test_get_missing_trace_returns_none(repo):
    assert repo.get_trace("nonexistent") is None


def test_insert_and_get_spans_ordered(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.insert_span(_make_span(t.id, seq=2, name="c"))
    repo.insert_span(_make_span(t.id, seq=0, name="a"))
    repo.insert_span(_make_span(t.id, seq=1, name="b"))
    spans = repo.get_spans(t.id)
    assert [s.name for s in spans] == ["a", "b", "c"]


def test_span_content_roundtrip(repo):
    t = _make_trace()
    repo.insert_trace(t)
    s = _make_span(
        t.id,
        input_messages=[{"role": "user", "content": "hi"}],
        output_messages=[{"role": "assistant", "content": "yo"}],
        system_instructions="be nice",
        tokens=TokenUsage(input_tokens=10, output_tokens=5),
        cost_usd=0.001,
    )
    repo.insert_span(s)
    got = repo.get_spans(t.id)[0]
    assert got.input_messages == [{"role": "user", "content": "hi"}]
    assert got.output_messages == [{"role": "assistant", "content": "yo"}]
    assert got.system_instructions == "be nice"
    assert got.tokens.input_tokens == 10
    assert got.tokens.output_tokens == 5
    assert got.cost_usd == 0.001


def test_span_audit_fields_roundtrip(repo):
    """reasoning + output_parsed are stored beside the verbatim response, not
    carved out of it (spec 01 §3.1)."""
    t = _make_trace()
    repo.insert_trace(t)
    full = "<thinking>weigh A vs B</thinking>{\"choice\": \"A\"}"
    repo.insert_span(
        _make_span(
            t.id,
            output_messages=[{"role": "assistant", "content": full}],
            reasoning="weigh A vs B",
            output_parsed={"choice": "A"},
        )
    )
    got = repo.get_spans(t.id)[0]
    assert got.reasoning == "weigh A vs B"
    assert got.output_parsed == {"choice": "A"}
    assert got.output_messages[0]["content"] == full  # complete, nothing stripped


class TestQueryMessages:
    """Captured prompts/responses are a queryable dimension, identically on every
    backend (spec 01 §3.1/§3.3) — not an opaque blob callers have to unpack."""

    @staticmethod
    def _seed(repo):
        t = _make_trace()
        repo.insert_trace(t)
        repo.insert_span(
            _make_span(
                t.id,
                input_messages=[
                    {"role": "system", "content": "be terse"},
                    {"role": "user", "content": "look up REF-9"},
                ],
                output_messages=[
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "calling the tool"}],
                        "tool_calls": [{"function": {"name": "search_db"}}],
                    }
                ],
            )
        )
        return t

    def test_ordered_by_direction_then_position(self, repo):
        t = self._seed(repo)
        msgs = repo.query_messages(trace_id=t.id)
        assert [(m.direction, m.position, m.role) for m in msgs] == [
            ("input", 0, "system"),
            ("input", 1, "user"),
            ("output", 0, "assistant"),
        ]

    def test_verbatim_message_preserved(self, repo):
        t = self._seed(repo)
        msgs = repo.query_messages(trace_id=t.id, role="user")
        assert [m.message for m in msgs] == [
            {"role": "user", "content": "look up REF-9"}
        ]

    def test_derived_views(self, repo):
        t = self._seed(repo)
        out = repo.query_messages(trace_id=t.id, direction="output")[0]
        assert out.tool_name == "search_db"  # tool_calls[].function.name
        assert "calling the tool" in out.text  # flattened from content blocks

    def test_filters_and_limit(self, repo):
        t = self._seed(repo)
        assert len(repo.query_messages(trace_id=t.id, direction="input")) == 2
        assert [m.role for m in repo.query_messages(trace_id=t.id, role="system")] == [
            "system"
        ]
        assert repo.query_messages(trace_id="no-such-trace") == []
        assert len(repo.query_messages(trace_id=t.id, limit=2)) == 2

    def test_contains_is_case_insensitive_substring(self, repo):
        t = self._seed(repo)
        found = repo.query_messages(trace_id=t.id, contains="ref-9")
        assert [m.position for m in found] == [1]
        assert repo.query_messages(trace_id=t.id, contains="not in here") == []

    def test_contains_treats_wildcards_literally(self, repo):
        """A search for "100%" must not degenerate into a match-everything LIKE."""
        t = _make_trace()
        repo.insert_trace(t)
        repo.insert_span(
            _make_span(t.id, input_messages=[{"role": "user", "content": "cpu at 100%"}])
        )
        repo.insert_span(
            _make_span(
                t.id, seq=1, input_messages=[{"role": "user", "content": "1000 rows"}]
            )
        )
        found = repo.query_messages(trace_id=t.id, contains="100%")
        assert [m.text for m in found] == ["cpu at 100%"]

    def test_scoped_to_one_span(self, repo):
        t = _make_trace()
        repo.insert_trace(t)
        a = _make_span(t.id, input_messages=[{"role": "user", "content": "first"}])
        b = _make_span(t.id, seq=1, input_messages=[{"role": "user", "content": "second"}])
        repo.insert_span(a)
        repo.insert_span(b)
        assert [m.text for m in repo.query_messages(span_id=b.id)] == ["second"]

    def test_span_without_content_yields_nothing(self, repo):
        t = _make_trace()
        repo.insert_trace(t)
        repo.insert_span(_make_span(t.id, type=SpanType.EXECUTE_TOOL, tool_name="x"))
        assert repo.query_messages(trace_id=t.id) == []


def test_tool_span_roundtrip(repo):
    t = _make_trace()
    repo.insert_trace(t)
    s = _make_span(
        t.id,
        name="search",
        type=SpanType.EXECUTE_TOOL,
        tool_name="search_db",
        tool_args={"query": "abc"},
        tool_result={"hits": [1, 2, 3]},
    )
    repo.insert_span(s)
    got = repo.get_spans(t.id)[0]
    assert got.tool_name == "search_db"
    assert got.tool_args == {"query": "abc"}
    assert got.tool_result == {"hits": [1, 2, 3]}


def test_bump_rollups(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.bump_trace_rollups(t.id, cost=0.01, tokens=100, spans=1)
    repo.bump_trace_rollups(t.id, cost=0.02, tokens=50, spans=1)
    got = repo.get_trace(t.id)
    assert got.total_cost_usd == pytest.approx(0.03)
    assert got.total_tokens == 150
    assert got.span_count == 2


def test_finalize_trace(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.finalize_trace(
        t.id,
        status=TraceStatus.OK,
        output={"answer": 42},
        total_duration_ms=123.4,
        ended_at=utcnow(),
    )
    got = repo.get_trace(t.id)
    assert got.status == TraceStatus.OK
    assert got.output == {"answer": 42}
    assert got.total_duration_ms == pytest.approx(123.4)
    assert got.ended_at is not None


def test_finalize_status(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.finalize_status(t.id, TraceStatus.CONTRACT_VIOLATION)
    assert repo.get_trace(t.id).status == TraceStatus.CONTRACT_VIOLATION


def test_contract_results_roundtrip(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.save_contract_results(
        t.id,
        [
            ContractResult(contract_name="a", passed=True),
            ContractResult(
                contract_name="b", passed=False, failure_reason="nope", span_id="s1"
            ),
        ],
    )
    results = repo.get_contract_results(t.id)
    assert len(results) == 2
    b = next(r for r in results if r.contract_name == "b")
    assert b.passed is False
    assert b.failure_reason == "nope"
    assert b.span_id == "s1"


def test_ledger_findings_roundtrip(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.save_ledger_findings(
        t.id,
        [
            LedgerFinding(
                kind="invariant_violation",
                span_id="s2",
                detail={"key": "order_id", "timeline": ["A", "B"]},
                severity="error",
                verdict=Verdict(label="contradicted", source="invariant", authority="verdict"),
            ),
            LedgerFinding(kind="efficiency:redundant_tool_call", detail={"tool": "x"}),
        ],
    )
    findings = repo.get_ledger_findings(t.id)
    assert len(findings) == 2
    inv = next(f for f in findings if f.kind == "invariant_violation")
    assert inv.detail["key"] == "order_id"
    assert inv.severity == "error"
    assert inv.verdict.authority == "verdict"


def test_finding_impact_roundtrip(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.save_ledger_findings(
        t.id,
        [
            LedgerFinding(
                kind="efficiency:redundant_tool_call",
                impact=FindingImpact(cost_usd=0.002, duration_ms=310.0, tokens=140),
            ),
            LedgerFinding(kind="invariant_violation", severity="error"),
        ],
    )
    findings = {f.kind: f for f in repo.get_ledger_findings(t.id)}
    waste = findings["efficiency:redundant_tool_call"].impact
    assert waste.cost_usd == pytest.approx(0.002)
    assert waste.duration_ms == pytest.approx(310.0)
    assert waste.tokens == 140
    # correctness findings carry severity, never an invented dollar value
    assert findings["invariant_violation"].impact is None


class TestAggregates:
    """Cross-trace rollups (spec 05 §3). Every case runs on every backend — an
    aggregate that only matches on SQLite is not a shared feature."""

    @staticmethod
    def _seed(repo):
        """Two agents; agent-1 wastes money twice on the same kind."""
        t1 = _make_trace(agent_id="agent-1")
        t2 = _make_trace(agent_id="agent-1")
        t3 = _make_trace(agent_id="agent-2")
        for t in (t1, t2, t3):
            repo.insert_trace(t)

        repo.save_ledger_findings(
            t1.id,
            [
                LedgerFinding(
                    kind="efficiency:redundant_tool_call",
                    impact=FindingImpact(cost_usd=0.01, duration_ms=100.0, tokens=50),
                ),
                LedgerFinding(kind="harness:duplicate_messages"),  # unpriced
            ],
        )
        repo.save_ledger_findings(
            t2.id,
            [
                LedgerFinding(
                    kind="efficiency:redundant_tool_call",
                    impact=FindingImpact(cost_usd=0.02, duration_ms=200.0, tokens=70),
                ),
                LedgerFinding(kind="invariant_violation", severity="error"),
            ],
        )
        repo.save_ledger_findings(
            t3.id,
            [
                LedgerFinding(
                    kind="efficiency:redundant_tool_call",
                    impact=FindingImpact(cost_usd=1.0),
                )
            ],
        )
        return t1, t2, t3

    def test_finding_stats_ranks_by_cost_and_sums_impact(self, repo):
        self._seed(repo)
        stats = repo.finding_stats(agent_id="agent-1")
        assert [s.kind for s in stats][0] == "efficiency:redundant_tool_call"
        top = stats[0]
        assert top.count == 2
        assert top.traces_affected == 2
        assert top.cost_usd == pytest.approx(0.03)
        assert top.duration_ms == pytest.approx(300.0)
        assert top.tokens == 120

    def test_unpriced_kinds_aggregate_to_zero_not_null(self, repo):
        self._seed(repo)
        by_kind = {s.kind: s for s in repo.finding_stats(agent_id="agent-1")}
        dupes = by_kind["harness:duplicate_messages"]
        assert dupes.count == 1
        assert dupes.cost_usd == 0.0
        assert dupes.tokens == 0

    def test_severity_is_the_most_severe_seen(self, repo):
        self._seed(repo)
        by_kind = {s.kind: s for s in repo.finding_stats(agent_id="agent-1")}
        assert by_kind["invariant_violation"].severity == "error"
        assert by_kind["harness:duplicate_messages"].severity == "warn"

    def test_scoped_by_agent(self, repo):
        self._seed(repo)
        other = repo.finding_stats(agent_id="agent-2")
        assert [(s.kind, s.count) for s in other] == [
            ("efficiency:redundant_tool_call", 1)
        ]
        assert other[0].cost_usd == pytest.approx(1.0)
        assert repo.finding_stats(agent_id="nobody") == []

    def test_kind_prefix_and_limit(self, repo):
        self._seed(repo)
        eff = repo.finding_stats(kind_prefix="efficiency:")
        assert [s.kind for s in eff] == ["efficiency:redundant_tool_call"]
        assert len(repo.finding_stats(limit=1)) == 1

    def test_time_window_excludes_out_of_range(self, repo):
        self._seed(repo)
        future = utcnow() + timedelta(days=1)
        assert repo.finding_stats(since=future) == []
        assert repo.finding_stats(until=future) != []

    def test_contract_stats(self, repo):
        t1 = _make_trace(agent_id="agent-1")
        t2 = _make_trace(agent_id="agent-1")
        repo.insert_trace(t1)
        repo.insert_trace(t2)
        repo.save_contract_results(
            t1.id,
            [
                ContractResult(contract_name="cited-source", passed=False),
                ContractResult(contract_name="budget", passed=True),
            ],
        )
        repo.save_contract_results(
            t2.id, [ContractResult(contract_name="cited-source", passed=True)]
        )
        stats = {s.contract_name: s for s in repo.contract_stats(agent_id="agent-1")}
        assert stats["cited-source"].runs == 2
        assert stats["cited-source"].failures == 1
        assert stats["cited-source"].failure_rate == pytest.approx(0.5)
        assert stats["budget"].failure_rate == 0.0
        # failures first — the ranking that makes the table actionable
        assert repo.contract_stats(agent_id="agent-1")[0].contract_name == "cited-source"

    def test_trace_stats(self, repo):
        t1 = _make_trace(agent_id="agent-1")
        t2 = _make_trace(agent_id="agent-1")
        repo.insert_trace(t1)
        repo.insert_trace(t2)
        repo.bump_trace_rollups(t1.id, cost=0.30, tokens=1000, spans=2)
        repo.finalize_trace(
            t1.id,
            status=TraceStatus.OK,
            output=None,
            total_duration_ms=1000.0,
            ended_at=utcnow(),
        )
        repo.finalize_trace(
            t2.id,
            status=TraceStatus.CONTRACT_VIOLATION,
            output=None,
            total_duration_ms=500.0,
            ended_at=utcnow(),
        )
        stats = repo.trace_stats(agent_id="agent-1")
        assert stats.traces == 2
        assert stats.by_status == {"ok": 1, "contract_violation": 1}
        assert stats.cost_usd == pytest.approx(0.30)
        assert stats.tokens == 1000
        assert stats.duration_ms == pytest.approx(1500.0)
        assert stats.mean_duration_ms == pytest.approx(750.0)
        assert repo.trace_stats(agent_id="nobody").traces == 0

    def test_model_stats(self, repo):
        t = _make_trace(agent_id="agent-1")
        repo.insert_trace(t)
        repo.insert_span(
            _make_span(
                t.id,
                seq=0,
                model="gpt-4o",
                provider="openai",
                cost_usd=0.05,
                duration_ms=200.0,
                tokens=TokenUsage(
                    input_tokens=100,
                    output_tokens=20,
                    cache_read_tokens=300,
                    cache_write_tokens=10,
                    reasoning_tokens=5,
                ),
            )
        )
        repo.insert_span(
            _make_span(
                t.id,
                seq=1,
                model="gpt-4o",
                provider="openai",
                cost_usd=0.01,
                duration_ms=100.0,
                tokens=TokenUsage(input_tokens=100, output_tokens=10),
            )
        )
        repo.insert_span(_make_span(t.id, seq=2, type=SpanType.EXECUTE_TOOL, tool_name="t"))

        stats = repo.model_stats(agent_id="agent-1")
        assert len(stats) == 1  # the tool span has no model and is excluded
        m = stats[0]
        assert (m.provider, m.model, m.spans) == ("openai", "gpt-4o", 2)
        assert m.input_tokens == 200
        assert m.cache_read_tokens == 300
        assert m.cache_write_tokens == 10
        assert m.reasoning_tokens == 5
        assert m.cost_usd == pytest.approx(0.06)
        assert m.duration_ms == pytest.approx(300.0)
        # input_tokens excludes cache reads on every provider (D20)
        assert m.prompt_tokens == 500
        assert m.cache_hit_rate == pytest.approx(0.6)

    def test_model_stats_unfiltered_needs_no_agent(self, repo):
        t = _make_trace(agent_id="agent-1")
        repo.insert_trace(t)
        repo.insert_span(_make_span(t.id, model="gpt-4o", provider="openai", cost_usd=0.01))
        assert [m.model for m in repo.model_stats()] == ["gpt-4o"]
        assert repo.model_stats(agent_id="nobody") == []

    def test_empty_store_returns_empty_aggregates(self, repo):
        assert repo.finding_stats() == []
        assert repo.contract_stats() == []
        assert repo.model_stats() == []
        empty = repo.trace_stats()
        assert empty.traces == 0 and empty.by_status == {}
        assert empty.mean_cost_usd == 0.0  # no division by zero


def test_list_traces_filters(repo):
    repo.insert_trace(_make_trace(agent_id="a"))
    repo.insert_trace(_make_trace(agent_id="b"))
    t3 = _make_trace(agent_id="a")
    repo.insert_trace(t3)
    repo.finalize_status(t3.id, TraceStatus.OK)

    assert len(repo.list_traces(agent_id="a")) == 2
    assert len(repo.list_traces(agent_id="b")) == 1
    assert len(repo.list_traces(status=TraceStatus.OK)) == 1
    assert len(repo.list_traces(status=TraceStatus.RUNNING)) == 2


def test_query_spans_by_tool_and_type(repo):
    t = _make_trace()
    repo.insert_trace(t)
    repo.insert_span(
        _make_span(t.id, seq=0, type=SpanType.EXECUTE_TOOL, tool_name="search")
    )
    repo.insert_span(_make_span(t.id, seq=1, type=SpanType.CHAT))
    assert len(repo.query_spans(tool_name="search")) == 1
    assert len(repo.query_spans(type=SpanType.CHAT)) == 1


def test_list_agents(repo):
    repo.insert_trace(_make_trace(agent_id="alpha"))
    repo.insert_trace(_make_trace(agent_id="beta"))
    repo.insert_trace(_make_trace(agent_id="alpha"))
    assert repo.list_agents() == ["alpha", "beta"]


def test_repository_protocol_conformance(repo):
    from wesh_eval.storage.base import Repository

    assert isinstance(repo, Repository)
