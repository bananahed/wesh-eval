"""Tests for per-call reasoning + cache token breakdown and mixed-content audit
capture (spec-extension)."""

from __future__ import annotations

import pytest

from wesh_eval.models import Span, SpanType, TokenUsage, Trace


# --------------------------------------------------------------------------- #
# response segmentation
# --------------------------------------------------------------------------- #
class TestSegmentResponse:
    def test_plain_prose(self):
        from wesh_eval.model.parsing import segment_response

        p = segment_response("The answer is 42.")
        assert p.reasoning is None
        assert p.answer_text == "The answer is 42."
        assert p.answer_parsed is None

    def test_xml_thinking_stripped_to_reasoning(self):
        from wesh_eval.model.parsing import segment_response

        text = "<thinking>let me consider the options</thinking>Final: go with A."
        p = segment_response(text)
        assert p.reasoning == "let me consider the options"
        assert p.answer_text == "Final: go with A."
        assert p.raw_text == text  # verbatim preserved

    def test_bare_json_answer_parsed(self):
        from wesh_eval.model.parsing import segment_response

        p = segment_response('{"decision": "approve", "score": 0.9}')
        assert p.answer_parsed == {"decision": "approve", "score": 0.9}
        assert p.answer_text is None

    def test_fenced_json_answer(self):
        from wesh_eval.model.parsing import segment_response

        text = 'Here is the result:\n```json\n{"ok": true}\n```'
        p = segment_response(text)
        assert p.answer_parsed == {"ok": True}
        assert "Here is the result" in p.answer_text

    def test_mixed_reasoning_and_json(self):
        from wesh_eval.model.parsing import segment_response

        text = '<reasoning>weigh evidence</reasoning>{"verdict": "pass"}'
        p = segment_response(text)
        assert p.reasoning == "weigh evidence"
        assert p.answer_parsed == {"verdict": "pass"}

    def test_structured_reasoning_takes_precedence(self):
        from wesh_eval.model.parsing import segment_response

        # provider gave reasoning as a field; text has no tags
        p = segment_response("just the answer", structured_reasoning="provider CoT")
        assert p.reasoning == "provider CoT"
        assert p.answer_text == "just the answer"

    def test_tool_calls_passthrough(self):
        from wesh_eval.model.parsing import segment_response

        tc = [{"id": "t1", "name": "search"}]
        p = segment_response(None, tool_calls=tc)
        assert p.tool_calls == tc

    def test_none_text(self):
        from wesh_eval.model.parsing import segment_response

        p = segment_response(None, structured_reasoning="cot")
        assert p.reasoning == "cot"
        assert p.answer_text is None


# --------------------------------------------------------------------------- #
# TokenUsage model
# --------------------------------------------------------------------------- #
def test_token_usage_new_fields_default_none():
    u = TokenUsage(input_tokens=10, output_tokens=5)
    assert u.reasoning_tokens is None
    assert u.cache_read_tokens is None
    assert u.cache_write_tokens is None
    assert u.total == 15


# --------------------------------------------------------------------------- #
# provider adapters extract the new fields
# --------------------------------------------------------------------------- #
class TestAdapterExtraction:
    def test_openai_reasoning_and_cache(self):
        from wesh_eval.model.base import ModelRequest
        from wesh_eval.model.openai import OpenAIAdapter

        class _Resp:
            def model_dump(self):
                return {
                    "model": "gpt-4o",
                    "choices": [{"finish_reason": "stop", "message": {"content": "hi"}}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "completion_tokens_details": {"reasoning_tokens": 30},
                        "prompt_tokens_details": {"cached_tokens": 80},
                    },
                }

        class _C:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        return _Resp()

        out = OpenAIAdapter(client=_C()).call(
            ModelRequest(provider="openai", model="gpt-4o", messages=[])
        )
        assert out.usage.reasoning_tokens == 30
        assert out.usage.cache_read_tokens == 80
        assert out.usage.cache_write_tokens is None

    def test_anthropic_cache_and_thinking(self):
        from wesh_eval.model.anthropic import AnthropicAdapter
        from wesh_eval.model.base import ModelRequest

        class _Resp:
            def model_dump(self):
                return {
                    "model": "claude-sonnet-4",
                    "stop_reason": "end_turn",
                    "content": [
                        {"type": "thinking", "thinking": "step by step", "signature": "sig"},
                        {"type": "text", "text": "the answer"},
                    ],
                    "usage": {
                        "input_tokens": 20,
                        "output_tokens": 40,
                        "cache_read_input_tokens": 15,
                        "cache_creation_input_tokens": 5,
                    },
                }

        class _C:
            class messages:
                @staticmethod
                def create(**kw):
                    return _Resp()

        out = AnthropicAdapter(client=_C()).call(
            ModelRequest(provider="anthropic", model="claude-sonnet-4", messages=[])
        )
        assert out.text == "the answer"
        assert out.reasoning == "step by step"
        assert out.usage.cache_read_tokens == 15
        assert out.usage.cache_write_tokens == 5
        assert out.usage.reasoning_tokens is None  # anthropic has no count

    def test_bedrock_cache_reasoning_latency(self):
        from wesh_eval.model.base import ModelRequest
        from wesh_eval.model.bedrock import BedrockAdapter

        class _C:
            def converse(self, **kw):
                return {
                    "output": {
                        "message": {
                            "content": [
                                {"reasoningContent": {"reasoningText": {"text": "CoT", "signature": "s"}}},
                                {"text": "done"},
                            ]
                        }
                    },
                    "stopReason": "end_turn",
                    "usage": {
                        "inputTokens": 12,
                        "outputTokens": 6,
                        "cacheReadInputTokens": 9,
                        "cacheWriteInputTokens": 3,
                    },
                    "metrics": {"latencyMs": 321},
                }

        out = BedrockAdapter(client=_C()).call(
            ModelRequest(provider="bedrock", model="anthropic.claude-sonnet-4", messages=[])
        )
        assert out.text == "done"
        assert out.reasoning == "CoT"
        assert out.usage.cache_read_tokens == 9
        assert out.usage.cache_write_tokens == 3
        assert out.latency_ms == 321  # server-measured


# --------------------------------------------------------------------------- #
# migration 002 + round-trip
# --------------------------------------------------------------------------- #
def test_migration_002_present():
    from wesh_eval.storage.migrations import target_version

    assert target_version() >= 2


class TestReasoningColumn:
    """Reasoning is promoted to a dedicated, queryable column (migration 003)
    while the full response stays intact."""

    @pytest.fixture
    def repo(self, tmp_path):
        from wesh_eval.storage.sqlite import SQLiteRepository

        r = SQLiteRepository(path=str(tmp_path / "col.db"))
        yield r
        r.close()

    def test_reasoning_column_populated_and_queryable(self, repo):
        t = Trace(id="T1", agent_id="a", source="inline")
        repo.insert_trace(t)
        # a chat span whose response embeds inline thinking
        repo.insert_span(
            Span(
                id="S1", trace_id="T1", name="chat", type=SpanType.CHAT,
                reasoning="weigh the options",
                output_messages=[{"role": "assistant", "content": "<thinking>weigh the options</thinking>Final: A"}],
            )
        )
        # a span with no reasoning
        repo.insert_span(
            Span(id="S2", trace_id="T1", name="tool", type=SpanType.EXECUTE_TOOL, sequence=1)
        )

        # the dedicated column is directly queryable
        rows = repo._conn.execute(
            "SELECT id FROM spans WHERE reasoning IS NOT NULL"
        ).fetchall()
        assert [r["id"] for r in rows] == ["S1"]

        got = repo.get_spans("T1")[0]
        assert got.reasoning == "weigh the options"
        # the response is COMPLETE — reasoning was not stripped from it
        assert "<thinking>weigh the options</thinking>" in got.output_messages[0]["content"]
        assert "Final: A" in got.output_messages[0]["content"]

    def test_response_not_stripped_via_model_call(self, tmp_path, monkeypatch):
        from wesh_eval import model
        from wesh_eval import config as cfgmod
        from wesh_eval.capture.inline import trace
        from wesh_eval.model.base import ModelResponse
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        repo = SQLiteRepository(path=str(tmp_path / "mc.db"))

        full = "<thinking>deliberate</thinking>The answer is 42."
        resp = ModelResponse(
            text=full, finish_reason="stop",
            usage=TokenUsage(input_tokens=5, output_tokens=3),
            model="fake-1", provider="fake",
        )
        model.register_provider("fake", lambda: type("A", (), {"name": "fake", "call": lambda self, r: resp})())
        with trace("agent", repo=repo) as t:
            model.call(provider="fake", model="fake-1", messages=[{"role": "user", "content": "q"}], trace=t)
            tid = t.id

        span = repo.get_spans(tid)[0]
        assert span.reasoning == "deliberate"          # parsed into the column
        assert span.output_messages[0]["content"] == full  # response still complete
        # queryable via column
        n = repo._conn.execute(
            "SELECT COUNT(*) FROM spans WHERE reasoning = 'deliberate'"
        ).fetchone()[0]
        assert n == 1
        repo.close()
        cfgmod.reset_config()

    def test_reasoning_column_survives_offload(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        repo = SQLiteRepository(
            path=str(tmp_path / "off.db"),
            content_offload=True,
            offload_dir=str(tmp_path / "traces"),
        )
        t = Trace(id="T2", agent_id="a", source="inline")
        repo.insert_trace(t)
        repo.insert_span(
            Span(id="S1", trace_id="T2", name="chat", type=SpanType.CHAT, reasoning="offloaded cot")
        )
        # even with content offloaded to disk, the column holds reasoning inline
        col = repo._conn.execute("SELECT reasoning FROM spans WHERE id='S1'").fetchone()[0]
        assert col == "offloaded cot"
        assert repo.get_spans("T2")[0].reasoning == "offloaded cot"
        repo.close()


def test_migration_003_additive_on_v2_db(tmp_path):
    """Applying migration 003 to a v2 DB adds the column and preserves rows."""
    import sqlite3
    from pathlib import Path

    from wesh_eval.storage import migrations as M

    conn = sqlite3.connect(str(tmp_path / "v2.db"))
    # apply 001 + 002 only (simulate a v2 store)
    for name in ("001_initial.sql", "002_reasoning_cache_tokens.sql"):
        conn.executescript((Path(M.__file__).parent / name).read_text())
    conn.execute("DELETE FROM schema_meta")
    conn.execute("INSERT INTO schema_meta (version) VALUES (2)")
    conn.execute(
        "INSERT INTO traces (id,agent_id,status,schema_version,total_cost_usd,"
        "total_tokens,span_count,created_at,source) "
        "VALUES ('T','a','ok',2,0,0,0,'2026-01-01T00:00:00','inline')"
    )
    conn.execute(
        "INSERT INTO spans (id,trace_id,name,type,status,sequence,start_time) "
        "VALUES ('S','T','chat','chat','ok',0,'2026-01-01T00:00:00')"
    )
    conn.commit()
    assert "reasoning" not in {r[1] for r in conn.execute("PRAGMA table_info(spans)")}

    version = M.apply_pending(conn)
    assert version >= 3
    cols = {r[1] for r in conn.execute("PRAGMA table_info(spans)")}
    assert "reasoning" in cols
    # legacy row preserved, new column NULL
    row = conn.execute("SELECT reasoning FROM spans WHERE id='S'").fetchone()
    assert row[0] is None
    conn.close()



class TestRoundTrip:
    @pytest.fixture
    def repo(self, tmp_path):
        from wesh_eval.storage.sqlite import SQLiteRepository

        r = SQLiteRepository(path=str(tmp_path / "rt.db"))
        yield r
        r.close()

    def test_reasoning_cache_tokens_and_parsed_roundtrip(self, repo):
        t = Trace(id="T1", agent_id="a", source="inline")
        repo.insert_trace(t)
        span = Span(
            id="S1",
            trace_id="T1",
            name="chat",
            type=SpanType.CHAT,
            tokens=TokenUsage(
                input_tokens=100,
                output_tokens=50,
                reasoning_tokens=30,
                cache_read_tokens=80,
                cache_write_tokens=10,
            ),
            reasoning="internal chain of thought",
            output_parsed={"decision": "approve"},
            output_messages=[{"role": "assistant", "content": "approve"}],
        )
        repo.insert_span(span)
        got = repo.get_spans("T1")[0]
        assert got.tokens.reasoning_tokens == 30
        assert got.tokens.cache_read_tokens == 80
        assert got.tokens.cache_write_tokens == 10
        assert got.reasoning == "internal chain of thought"
        assert got.output_parsed == {"decision": "approve"}

    def test_reasoning_offloaded_roundtrip(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        repo = SQLiteRepository(
            path=str(tmp_path / "off.db"),
            content_offload=True,
            offload_dir=str(tmp_path / "traces"),
        )
        t = Trace(id="T2", agent_id="a", source="inline")
        repo.insert_trace(t)
        span = Span(
            id="S1", trace_id="T2", name="chat", type=SpanType.CHAT,
            reasoning="secret reasoning", output_parsed={"x": 1},
        )
        repo.insert_span(span)
        got = repo.get_spans("T2")[0]
        assert got.reasoning == "secret reasoning"
        assert got.output_parsed == {"x": 1}
        repo.close()


# --------------------------------------------------------------------------- #
# capture paths: live model.call + inline record
# --------------------------------------------------------------------------- #
class TestCapturePaths:
    @pytest.fixture
    def repo(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository
        from wesh_eval import config as cfgmod

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        r = SQLiteRepository(path=str(tmp_path / "cap.db"))
        yield r
        r.close()
        cfgmod.reset_config()

    def test_model_call_emits_reasoning_and_parsed(self, repo):
        from wesh_eval import model
        from wesh_eval.capture.inline import trace
        from wesh_eval.model.base import ModelResponse

        resp = ModelResponse(
            text='{"verdict": "pass"}',
            reasoning="deliberation",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=10, output_tokens=5, cache_read_tokens=8),
            model="fake-1",
            provider="fake",
            latency_ms=12.5,
        )

        class _A:
            name = "fake"

            def call(self, req):
                return resp

        model.register_provider("fake", lambda: _A())
        with trace("agent", repo=repo) as t:
            model.call(provider="fake", model="fake-1", messages=[{"role": "user", "content": "q"}], trace=t)
            tid = t.id

        span = repo.get_spans(tid)[0]
        assert span.reasoning == "deliberation"
        assert span.output_parsed == {"verdict": "pass"}
        assert span.tokens.cache_read_tokens == 8
        assert span.duration_ms == pytest.approx(12.5)

    def test_inline_record_extracts_openai_details(self, repo):
        from wesh_eval.capture.inline import trace

        with trace("agent", repo=repo) as t:
            with t.chat(model="gpt-4o", provider="openai") as s:
                s.record(
                    {
                        "model": "gpt-4o",
                        "choices": [
                            {"finish_reason": "stop", "message": {"content": '{"ok": 1}'}}
                        ],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "completion_tokens_details": {"reasoning_tokens": 3},
                            "prompt_tokens_details": {"cached_tokens": 4},
                        },
                    }
                )
            tid = t.id

        span = repo.get_spans(tid)[0]
        assert span.tokens.reasoning_tokens == 3
        assert span.tokens.cache_read_tokens == 4
        assert span.output_parsed == {"ok": 1}

    def test_inline_record_anthropic_thinking(self, repo):
        from wesh_eval.capture.inline import trace

        with trace("agent", repo=repo) as t:
            with t.chat(model="claude-sonnet-4", provider="anthropic") as s:
                s.record(
                    {
                        "model": "claude-sonnet-4",
                        "stop_reason": "end_turn",
                        "content": [
                            {"type": "thinking", "thinking": "hmm"},
                            {"type": "text", "text": "the answer"},
                        ],
                        "usage": {
                            "input_tokens": 20,
                            "output_tokens": 10,
                            "cache_read_input_tokens": 7,
                        },
                    }
                )
            tid = t.id

        span = repo.get_spans(tid)[0]
        assert span.reasoning == "hmm"
        assert span.tokens.cache_read_tokens == 7


# --------------------------------------------------------------------------- #
# ingest maps cache/reasoning token attrs
# --------------------------------------------------------------------------- #
def test_ingest_maps_cache_reasoning_tokens(tmp_path, monkeypatch):
    from wesh_eval.storage.sqlite import SQLiteRepository
    from wesh_eval import config as cfgmod
    from wesh_eval.ingest import ingest

    monkeypatch.chdir(tmp_path)
    cfgmod.reset_config()
    repo = SQLiteRepository(path=str(tmp_path / "ing.db"))
    payload = {
        "spans": [
            {
                "name": "chat",
                "trace_id": "IT1",
                "span_id": "s1",
                "attributes": {
                    "gen_ai.request.model": "gpt-4o",
                    "gen_ai.usage.input_tokens": 100,
                    "gen_ai.usage.output_tokens": 50,
                    "gen_ai.usage.reasoning_tokens": 20,
                    "gen_ai.usage.cached_tokens": 60,
                },
            }
        ]
    }
    ingest(payload, repo=repo)
    span = repo.get_spans("IT1")[0]
    assert span.tokens.reasoning_tokens == 20
    assert span.tokens.cache_read_tokens == 60
    # mapped keys should not leak into passthrough attributes
    assert "gen_ai.usage.reasoning_tokens" not in span.attributes
    repo.close()
    cfgmod.reset_config()
