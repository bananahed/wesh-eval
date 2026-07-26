"""Phase C tests — evidence ledger (state, invariants, provenance, harness,
structural) and the end_trace pipeline wiring."""

from __future__ import annotations

import pytest

from wesh_eval.models import (
    Span,
    SpanStatus,
    SpanType,
    Trace,
    TokenUsage,
)


def _trace(**kw) -> Trace:
    kw.setdefault("agent_id", "a")
    kw.setdefault("source", "inline")
    return Trace(**kw)


def _tool(tid, name, seq, args=None, result=None, status=SpanStatus.OK):
    return Span(
        trace_id=tid,
        name=name,
        type=SpanType.EXECUTE_TOOL,
        tool_name=name,
        tool_args=args,
        tool_result=result,
        sequence=seq,
        status=status,
    )


class TestStateTimeline:
    def test_keyed_timeline_records_drift(self):
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [
            _tool(t.id, "get", 0, result={"total": 50, "order_id": "ORD-1"}),
            _tool(t.id, "discount", 1, result={"total": 45, "order_id": "ORD-1"}),
        ]
        tl = build_timeline(spans)
        assert tl.values("total") == [50, 45]
        assert tl.values("order_id") == ["ORD-1", "ORD-1"]
        assert "total" in tl.keys()

    def test_nested_dicts_flattened(self):
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [_tool(t.id, "get", 0, result={"user": {"id": 7, "name": "x"}})]
        tl = build_timeline(spans)
        assert tl.values("user.id") == [7]
        assert tl.values("user.name") == ["x"]


class TestInvariants:
    def test_stable_once_set_violation(self):
        from wesh_eval.ledger.invariants import check_invariants
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [
            _tool(t.id, "a", 0, result={"order_id": "ORD-1"}),
            _tool(t.id, "b", 1, result={"order_id": "ORD-2"}),
        ]
        tl = build_timeline(spans)
        findings = check_invariants(
            tl, [{"key": "order_id", "rule": "stable_once_set"}], spans
        )
        assert len(findings) == 1
        assert findings[0].kind == "invariant_violation"
        assert findings[0].verdict.authority == "verdict"

    def test_stable_once_set_ok(self):
        from wesh_eval.ledger.invariants import check_invariants
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [
            _tool(t.id, "a", 0, result={"order_id": "ORD-1"}),
            _tool(t.id, "b", 1, result={"order_id": "ORD-1"}),
        ]
        tl = build_timeline(spans)
        assert check_invariants(tl, [{"key": "order_id", "rule": "stable_once_set"}], spans) == []

    def test_relational_bound(self):
        from wesh_eval.ledger.invariants import check_invariants
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [_tool(t.id, "a", 0, result={"refund": 100, "order_total": 50})]
        tl = build_timeline(spans)
        findings = check_invariants(tl, [{"rule": "refund <= order_total"}], spans)
        assert len(findings) == 1
        assert findings[0].detail["op"] == "<="

    def test_relational_bound_literal_ok(self):
        from wesh_eval.ledger.invariants import check_invariants
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [_tool(t.id, "a", 0, result={"score": 0.5})]
        tl = build_timeline(spans)
        assert check_invariants(tl, [{"rule": "score <= 1"}], spans) == []

    def test_member_of_retrieval(self):
        from wesh_eval.ledger.invariants import check_invariants
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        ret = Span(
            trace_id=t.id,
            name="search",
            type=SpanType.RETRIEVAL,
            sequence=0,
            retrieved=[{"id": "DOC-1"}, {"id": "DOC-2"}],
        )
        out = _tool(t.id, "answer", 1, result={"cited_doc_id": "DOC-9"})
        tl = build_timeline([ret, out])
        findings = check_invariants(
            tl,
            [{"key": "cited_doc_id", "rule": "member_of", "source": "retrieval"}],
            [ret, out],
        )
        assert len(findings) == 1
        assert findings[0].kind == "fabricated_value"

    def test_not_in_future(self):
        from wesh_eval.ledger.invariants import check_invariants
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [_tool(t.id, "a", 0, result={"delivery_date": "2999-01-01"})]
        tl = build_timeline(spans)
        findings = check_invariants(
            tl, [{"key": "delivery_date", "rule": "not_in_future"}], spans
        )
        assert len(findings) == 1

    def test_range(self):
        from wesh_eval.ledger.invariants import check_invariants
        from wesh_eval.ledger.state import build_timeline

        t = _trace()
        spans = [_tool(t.id, "a", 0, result={"score": 2.0})]
        tl = build_timeline(spans)
        findings = check_invariants(
            tl, [{"key": "score", "rule": "range", "min": 0, "max": 1}], spans
        )
        assert len(findings) == 1


class TestProvenance:
    def test_fabricated_value_flagged(self):
        from wesh_eval.ledger.provenance import check_provenance

        t = _trace()
        # output cites REF-9 but no tool/retrieval produced it
        out = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            sequence=1,
            output_messages=[{"role": "assistant", "content": {"ref": "REF-9"}}],
        )
        findings = check_provenance([out], ["ref"])
        assert len(findings) == 1
        assert findings[0].kind == "fabricated_value"
        assert findings[0].verdict.source == "provenance"

    def test_grounded_value_ok(self):
        from wesh_eval.ledger.provenance import check_provenance

        t = _trace()
        src = _tool(t.id, "lookup", 0, result={"ref": "REF-1"})
        out = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            sequence=1,
            output_messages=[{"role": "assistant", "content": {"ref": "REF-1"}}],
        )
        assert check_provenance([src, out], ["ref"]) == []


class TestHarness:
    def test_unfilled_template(self):
        from wesh_eval.ledger.harness import check_harness

        t = _trace()
        span = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            sequence=0,
            input_messages=[{"role": "user", "content": "Hello {name}, welcome"}],
        )
        findings = check_harness([span])
        assert any(f.kind == "harness:unfilled_template" for f in findings)

    def test_empty_system_prompt_with_tools(self):
        from wesh_eval.ledger.harness import check_harness

        t = _trace()
        span = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            sequence=0,
            input_messages=[{"role": "user", "content": "hi"}],
            attributes={"tools": [{"name": "search"}]},
        )
        findings = check_harness([span])
        assert any(f.kind == "harness:empty_system_prompt" for f in findings)

    def test_missing_tool_schema(self):
        from wesh_eval.ledger.harness import check_harness

        t = _trace()
        chat = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            sequence=0,
            system_instructions="be helpful",
            attributes={"tools": [{"name": "search"}]},
        )
        tool = _tool(t.id, "delete_thing", 1)
        findings = check_harness([chat, tool])
        assert any(f.kind == "harness:missing_tool_schema" for f in findings)

    def test_duplicate_messages(self):
        from wesh_eval.ledger.harness import check_harness

        t = _trace()
        span = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            sequence=0,
            input_messages=[
                {"role": "user", "content": "same"},
                {"role": "user", "content": "same"},
            ],
        )
        findings = check_harness([span])
        assert any(f.kind == "harness:duplicate_messages" for f in findings)


class TestStructural:
    def test_redundant_tool_call(self):
        from wesh_eval.ledger.structural import find_structural

        t = _trace()
        spans = [
            _tool(t.id, "search", 0, args={"q": "x"}),
            _tool(t.id, "search", 1, args={"q": "x"}),
        ]
        findings = find_structural(spans)
        assert any(f.kind == "efficiency:redundant_tool_call" for f in findings)

    def test_repeated_query(self):
        from wesh_eval.ledger.structural import find_structural

        t = _trace()
        spans = [
            _tool(t.id, "s1", 0, args={"query": "Hello  World"}),
            _tool(t.id, "s2", 1, args={"query": "hello world"}),
        ]
        findings = find_structural(spans)
        assert any(f.kind == "efficiency:repeated_query" for f in findings)

    def test_error_no_recovery(self):
        from wesh_eval.ledger.structural import find_structural

        t = _trace()
        spans = [_tool(t.id, "x", 0, status=SpanStatus.ERROR)]
        findings = find_structural(spans)
        assert any(f.kind == "error_no_recovery" for f in findings)

    def test_error_recovered_no_finding(self):
        from wesh_eval.ledger.structural import find_structural

        t = _trace()
        spans = [
            _tool(t.id, "x", 0, status=SpanStatus.ERROR),
            _tool(t.id, "x", 1, status=SpanStatus.OK, result={"ok": 1}),
        ]
        findings = find_structural(spans)
        assert not any(f.kind == "error_no_recovery" for f in findings)

    def test_unused_retrieval(self):
        from wesh_eval.ledger.structural import find_structural

        t = _trace()
        ret = Span(
            trace_id=t.id,
            name="search",
            type=SpanType.RETRIEVAL,
            sequence=0,
            retrieved=[{"id": "ENTITY-XYZ"}],
        )
        chat = Span(
            trace_id=t.id,
            name="chat",
            type=SpanType.CHAT,
            sequence=1,
            output_messages=[{"role": "assistant", "content": "unrelated answer"}],
        )
        findings = find_structural([ret, chat])
        assert any(f.kind == "unused_retrieval" for f in findings)


class TestPipeline:
    @pytest.fixture
    def repo(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository
        from wesh_eval import config as cfgmod

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        r = SQLiteRepository(path=str(tmp_path / "pipe.db"))
        yield r
        r.close()
        cfgmod.reset_config()

    def test_end_trace_runs_structural_ledger_always(self, repo):
        from wesh_eval import lifecycle

        t = lifecycle.start_trace("agent-x", repo=repo)
        s1 = _tool(t.id, "search", 0, args={"q": "x"})
        s2 = _tool(t.id, "search", 1, args={"q": "x"})  # redundant
        lifecycle.on_span_complete(t, s1, repo=repo)
        lifecycle.on_span_complete(t, s2, repo=repo)
        lifecycle.end_trace(t, output={"done": True}, repo=repo)

        findings = repo.get_ledger_findings(t.id)
        assert any(f.kind == "efficiency:redundant_tool_call" for f in findings)

    def test_end_trace_with_contracts_and_invariants(self, repo, tmp_path, monkeypatch):
        from wesh_eval import lifecycle
        from wesh_eval import config as cfgmod
        from wesh_eval.config import AgentConfig

        # contract file with an assertion + observed_keys + invariants
        cfile = tmp_path / "c.yaml"
        cfile.write_text(
            "contracts:\n"
            "  - name: no-del\n"
            "    type: tool_absence\n"
            "    forbidden: [delete_record]\n"
            "observed_keys: [order_id]\n"
            "invariants:\n"
            "  - key: order_id\n"
            "    rule: stable_once_set\n"
        )
        cfg = cfgmod.get_config()
        cfg.agents["agent-inv"] = AgentConfig(contracts=str(cfile))

        t = lifecycle.start_trace("agent-inv", repo=repo)
        lifecycle.on_span_complete(
            t, _tool(t.id, "a", 0, result={"order_id": "ORD-1"}), repo=repo
        )
        lifecycle.on_span_complete(
            t, _tool(t.id, "b", 1, result={"order_id": "ORD-2"}), repo=repo
        )
        lifecycle.end_trace(t, output={"ok": True}, repo=repo)

        findings = repo.get_ledger_findings(t.id)
        assert any(f.kind == "invariant_violation" for f in findings)
        # contract results persisted (tool_absence passed here)
        results = repo.get_contract_results(t.id)
        assert any(r.contract_name == "no-del" for r in results)
