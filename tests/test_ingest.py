"""Phase D tests — ingestion (Surface 2): OTel + OpenInference adapters, ingest()."""

from __future__ import annotations

import json

import pytest

from wesh_eval.models import SpanType, TraceStatus


# --------------------------------------------------------------------------- #
# sample payloads
# --------------------------------------------------------------------------- #
def _otel_payload():
    return {
        "spans": [
            {
                "name": "invoke_agent",
                "trace_id": "TRACE-1",
                "span_id": "S0",
                "start_time": "2026-01-01T00:00:00Z",
                "end_time": "2026-01-01T00:00:05Z",
                "attributes": {"gen_ai.system": "openai"},
            },
            {
                "name": "chat",
                "trace_id": "TRACE-1",
                "span_id": "S1",
                "parent_span_id": "S0",
                "start_time": "2026-01-01T00:00:01Z",
                "end_time": "2026-01-01T00:00:03Z",
                "attributes": {
                    "gen_ai.request.model": "gpt-4o",
                    "gen_ai.usage.input_tokens": 100,
                    "gen_ai.usage.output_tokens": 50,
                    "gen_ai.response.finish_reasons": ["stop"],
                    "custom.attr": "kept",
                },
            },
            {
                "name": "execute_tool",
                "trace_id": "TRACE-1",
                "span_id": "S2",
                "parent_span_id": "S0",
                "start_time": "2026-01-01T00:00:03Z",
                "end_time": "2026-01-01T00:00:04Z",
                "attributes": {
                    "gen_ai.tool.name": "search_db",
                    "gen_ai.tool.arguments": '{"query": "hello"}',
                },
            },
        ]
    }


def _openinference_payload():
    return {
        "spans": [
            {
                "name": "agent",
                "trace_id": "OI-1",
                "span_id": "A0",
                "start_time": "2026-01-01T00:00:00Z",
                "end_time": "2026-01-01T00:00:02Z",
                "attributes": {"openinference.span.kind": "AGENT"},
            },
            {
                "name": "llm-call",
                "trace_id": "OI-1",
                "span_id": "A1",
                "parent_span_id": "A0",
                "start_time": "2026-01-01T00:00:00Z",
                "end_time": "2026-01-01T00:00:01Z",
                "attributes": {
                    "openinference.span.kind": "LLM",
                    "llm.model_name": "claude-sonnet-4",
                    "llm.token_count.prompt": 20,
                    "llm.token_count.completion": 10,
                },
            },
        ]
    }


class TestOTelAdapter:
    def test_detect(self):
        from wesh_eval.ingest.otel_genai import OTelGenAIAdapter

        assert OTelGenAIAdapter().detect(_otel_payload())
        assert not OTelGenAIAdapter().detect({"spans": [{"name": "x", "attributes": {}}]})

    def test_to_trace_maps_fields(self):
        from wesh_eval.ingest.otel_genai import OTelGenAIAdapter

        trace, spans = OTelGenAIAdapter().to_trace(_otel_payload())
        assert trace.id == "TRACE-1"
        assert trace.source == "ingest:otel"
        assert len(spans) == 3

        chat = next(s for s in spans if s.name == "chat")
        assert chat.type == SpanType.CHAT
        assert chat.model == "gpt-4o"
        assert chat.tokens.input_tokens == 100
        assert chat.tokens.output_tokens == 50
        assert chat.finish_reason == "stop"
        assert chat.parent_id == "S0"
        # unmapped attr preserved
        assert chat.attributes.get("custom.attr") == "kept"

        tool = next(s for s in spans if s.name == "execute_tool")
        assert tool.type == SpanType.EXECUTE_TOOL
        assert tool.tool_name == "search_db"
        assert tool.tool_args == {"query": "hello"}

    def test_otlp_attribute_list_shape(self):
        from wesh_eval.ingest.otel_genai import OTelGenAIAdapter

        payload = {
            "spans": [
                {
                    "name": "chat",
                    "span_id": "X1",
                    "attributes": [
                        {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                        {"key": "gen_ai.usage.input_tokens", "value": {"intValue": 5}},
                    ],
                }
            ]
        }
        assert OTelGenAIAdapter().detect(payload)
        _, spans = OTelGenAIAdapter().to_trace(payload)
        assert spans[0].model == "gpt-4o"


class TestOpenInferenceAdapter:
    def test_detect_and_map(self):
        from wesh_eval.ingest.openinference import OpenInferenceAdapter

        adapter = OpenInferenceAdapter()
        assert adapter.detect(_openinference_payload())
        trace, spans = adapter.to_trace(_openinference_payload())
        assert trace.source == "ingest:openinference"
        llm = next(s for s in spans if s.name == "llm-call")
        assert llm.type == SpanType.CHAT
        assert llm.model == "claude-sonnet-4"
        assert llm.tokens.input_tokens == 20

    def test_otel_not_claimed_by_openinference(self):
        from wesh_eval.ingest.openinference import OpenInferenceAdapter

        # gen_ai.* payload should NOT be claimed by OpenInference
        assert not OpenInferenceAdapter().detect(_otel_payload())


class TestIngest:
    @pytest.fixture
    def repo(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository
        from wesh_eval import config as cfgmod

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        r = SQLiteRepository(path=str(tmp_path / "ing.db"))
        yield r
        r.close()
        cfgmod.reset_config()

    def test_ingest_dict_stores_trace_and_spans(self, repo):
        from wesh_eval.ingest import ingest

        ingest(_otel_payload(), repo=repo)
        trace = repo.get_trace("TRACE-1")
        assert trace is not None
        assert trace.span_count == 3
        assert trace.total_tokens == 150
        spans = repo.get_spans("TRACE-1")
        assert len(spans) == 3

    def test_ingest_with_contracts(self, repo):
        from wesh_eval.ingest import ingest

        report = ingest(
            _otel_payload(),
            contracts=[{"name": "has-search", "type": "tool", "tool": "search_db"}],
            repo=repo,
        )
        assert report is not None
        assert not report.failed

    def test_ingest_file(self, repo, tmp_path):
        from wesh_eval.ingest import ingest

        p = tmp_path / "run.json"
        p.write_text(json.dumps(_otel_payload()))
        ingest(str(p), repo=repo)
        assert repo.get_trace("TRACE-1") is not None

    def test_ingest_directory(self, repo, tmp_path):
        from wesh_eval.ingest import ingest

        d = tmp_path / "traces"
        d.mkdir()
        (d / "a.json").write_text(json.dumps(_otel_payload()))
        oi = _openinference_payload()
        (d / "b.json").write_text(json.dumps(oi))
        reports = ingest(str(d), repo=repo)
        assert isinstance(reports, list)
        assert len(reports) == 2
        assert repo.get_trace("TRACE-1") is not None
        assert repo.get_trace("OI-1") is not None

    def test_ingest_runs_ledger(self, repo):
        from wesh_eval.ingest import ingest

        # two identical tool calls -> redundant_tool_call finding
        payload = {
            "spans": [
                {
                    "name": "execute_tool",
                    "trace_id": "RED-1",
                    "span_id": "T1",
                    "attributes": {
                        "gen_ai.tool.name": "search",
                        "gen_ai.tool.arguments": '{"q": "x"}',
                    },
                },
                {
                    "name": "execute_tool",
                    "trace_id": "RED-1",
                    "span_id": "T2",
                    "attributes": {
                        "gen_ai.tool.name": "search",
                        "gen_ai.tool.arguments": '{"q": "x"}',
                    },
                },
            ]
        }
        ingest(payload, repo=repo)
        findings = repo.get_ledger_findings("RED-1")
        assert any(f.kind == "efficiency:redundant_tool_call" for f in findings)

    def test_unknown_payload_raises(self, repo):
        from wesh_eval.ingest import ingest

        with pytest.raises(ValueError):
            ingest({"totally": "unknown"}, repo=repo)


class TestOtelHookNormalization:
    def test_collected_spans_reuse_adapter(self):
        from wesh_eval.capture.otel_hook import collected_spans_to_trace

        result = collected_spans_to_trace(_otel_payload()["spans"])
        assert result is not None
        trace, spans = result
        assert trace.source == "ingest:otel"
        assert len(spans) == 3

    def test_empty_returns_none(self):
        from wesh_eval.capture.otel_hook import collected_spans_to_trace

        assert collected_spans_to_trace([]) is None
