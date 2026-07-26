"""Phase B tests — contracts engine (assertions, loader, runner)."""

from __future__ import annotations

import pytest

from wesh_eval.models import (
    Span,
    SpanStatus,
    SpanType,
    TokenUsage,
    Trace,
    TraceStatus,
)


def _trace(**kw) -> Trace:
    kw.setdefault("agent_id", "a")
    kw.setdefault("source", "inline")
    return Trace(**kw)


def _tool(trace_id, name, seq, args=None, result=None, status=SpanStatus.OK):
    return Span(
        trace_id=trace_id,
        name=name,
        type=SpanType.EXECUTE_TOOL,
        tool_name=name,
        tool_args=args,
        tool_result=result,
        sequence=seq,
        status=status,
    )


class TestAssertions:
    def test_tool_present_and_args_ok(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace()
        spans = [_tool(t.id, "search", 0, args={"query": "hello world"})]
        a = build_assertion(
            {
                "name": "valid-search",
                "type": "tool",
                "tool": "search",
                "args": {"query": {"type": "string", "min_length": 3}},
            }
        )
        assert a.evaluate(t, spans).passed

    def test_tool_missing(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace()
        a = build_assertion({"type": "tool", "tool": "search"})
        res = a.evaluate(t, [])
        assert not res.passed
        assert "never called" in res.failure_reason

    def test_tool_arg_too_short(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace()
        spans = [_tool(t.id, "search", 0, args={"query": "hi"})]
        a = build_assertion(
            {
                "type": "tool",
                "tool": "search",
                "args": {"query": {"type": "string", "min_length": 3}},
            }
        )
        res = a.evaluate(t, spans)
        assert not res.passed
        assert res.span_id == spans[0].id

    def test_tool_absence(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace()
        spans = [_tool(t.id, "delete_record", 0)]
        a = build_assertion({"type": "tool_absence", "forbidden": ["delete_record"]})
        res = a.evaluate(t, spans)
        assert not res.passed
        assert res.span_id == spans[0].id

    def test_sequence_ok_and_violation(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace()
        spans = [_tool(t.id, "search", 0), _tool(t.id, "respond", 1)]
        a = build_assertion(
            {
                "type": "sequence",
                "before": {"tool": "search"},
                "after": {"tool": "respond"},
            }
        )
        assert a.evaluate(t, spans).passed

        # reversed order violates
        spans_rev = [_tool(t.id, "respond", 0), _tool(t.id, "search", 1)]
        assert not a.evaluate(t, spans_rev).passed

    def test_resource_cost_budget(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace(total_cost_usd=0.2)
        a = build_assertion({"type": "resource", "max_cost_usd": 0.1})
        assert not a.evaluate(t, []).passed

        t2 = _trace(total_cost_usd=0.05)
        assert a.evaluate(t2, []).passed

    def test_resource_max_spans(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace(span_count=15)
        a = build_assertion({"type": "resource", "max_spans": 12})
        assert not a.evaluate(t, []).passed

    def test_output_fields_present(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace(output={"answer": "yes", "confidence": 0.9})
        a = build_assertion(
            {"type": "output", "fields_present": ["answer", "confidence"]}
        )
        assert a.evaluate(t, []).passed

        t2 = _trace(output={"answer": "yes"})
        assert not a.evaluate(t2, []).passed

    def test_output_schema(self):
        from wesh_eval.contracts.assertions import build_assertion

        schema = {
            "type": "object",
            "required": ["answer"],
            "properties": {"answer": {"type": "string"}},
        }
        t = _trace(output={"answer": "yes"})
        a = build_assertion({"type": "output", "schema": schema})
        assert a.evaluate(t, []).passed

        t_bad = _trace(output={"answer": 123})
        assert not a.evaluate(t_bad, []).passed

    def test_status_max_errors(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace()
        spans = [_tool(t.id, "x", 0, status=SpanStatus.ERROR)]
        a = build_assertion({"type": "status", "max_errors": 0})
        assert not a.evaluate(t, spans).passed

    def test_status_must_recover(self):
        from wesh_eval.contracts.assertions import build_assertion

        t = _trace()
        # error then a later OK of same tool = recovered
        spans = [
            _tool(t.id, "search", 0, status=SpanStatus.ERROR),
            _tool(t.id, "search", 1, status=SpanStatus.OK),
        ]
        a = build_assertion({"type": "status", "must_recover": True})
        assert a.evaluate(t, spans).passed

        spans_norecover = [_tool(t.id, "search", 0, status=SpanStatus.ERROR)]
        assert not a.evaluate(t, spans_norecover).passed

    def test_unknown_type_raises(self):
        from wesh_eval.contracts.assertions import build_assertion

        with pytest.raises(ValueError):
            build_assertion({"type": "nonsense"})


class TestLoader:
    def test_load_yaml_file(self, tmp_path):
        from wesh_eval.contracts.loader import load

        (tmp_path / "c.yaml").write_text(
            "version: 1\n"
            "contracts:\n"
            "  - name: no-destructive\n"
            "    type: tool_absence\n"
            "    forbidden: [delete_record]\n"
        )
        assertions = load(str(tmp_path / "c.yaml"))
        assert len(assertions) == 1
        assert assertions[0].name == "no-destructive"

    def test_load_inlines_schema_ref(self, tmp_path):
        from wesh_eval.contracts.loader import load

        (tmp_path / "response.json").write_text(
            '{"type": "object", "required": ["answer"]}'
        )
        (tmp_path / "c.yaml").write_text(
            "contracts:\n"
            "  - name: resp\n"
            "    type: output\n"
            "    schema: ./response.json\n"
        )
        assertions = load(str(tmp_path / "c.yaml"))
        assert assertions[0].spec["schema"]["required"] == ["answer"]


class TestRunner:
    @pytest.fixture
    def repo(self, tmp_path):
        from wesh_eval.storage.sqlite import SQLiteRepository

        r = SQLiteRepository(path=str(tmp_path / "run.db"))
        yield r
        r.close()

    def test_run_contracts_persists_and_flags_violation(self, repo):
        from wesh_eval.contracts.runner import run_contracts

        t = _trace()
        repo.insert_trace(t)
        repo.insert_span(_tool(t.id, "delete_record", 0))

        report = run_contracts(
            t.id,
            [{"name": "no-del", "type": "tool_absence", "forbidden": ["delete_record"]}],
            repo=repo,
        )
        assert report.failed
        assert len(report.violations) == 1
        # persisted
        assert len(repo.get_contract_results(t.id)) == 1
        # status flipped
        assert repo.get_trace(t.id).status == TraceStatus.CONTRACT_VIOLATION

    def test_run_contracts_all_pass(self, repo):
        from wesh_eval.contracts.runner import run_contracts

        t = _trace()
        repo.insert_trace(t)
        repo.insert_span(_tool(t.id, "search", 0, args={"query": "hello"}))

        report = run_contracts(
            t.id,
            [{"name": "has-search", "type": "tool", "tool": "search"}],
            repo=repo,
        )
        assert not report.failed
