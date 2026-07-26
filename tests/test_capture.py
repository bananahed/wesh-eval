"""Phase B tests — inline capture (Surface 1)."""

from __future__ import annotations

import pytest

from wesh_eval.models import SpanStatus, SpanType, TraceStatus


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from wesh_eval.storage.sqlite import SQLiteRepository
    from wesh_eval import config as cfgmod

    monkeypatch.chdir(tmp_path)
    cfgmod.reset_config()
    r = SQLiteRepository(path=str(tmp_path / "cap.db"))
    yield r
    r.close()
    cfgmod.reset_config()


def test_trace_context_manager_records_spans(repo):
    from wesh_eval.capture.inline import trace

    with trace("agent", metadata={"git": "x"}, repo=repo) as t:
        with t.chat(model="gpt-4o", provider="openai") as s:
            s.record(
                {
                    "model": "gpt-4o",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
                }
            )
        with t.tool("search_db") as s:
            s.args = {"query": "hello"}
            s.result = {"hits": [1, 2]}
        trace_id = t.id

    stored = repo.get_trace(trace_id)
    assert stored.status == TraceStatus.OK
    spans = repo.get_spans(trace_id)
    assert len(spans) == 2
    chat, tool = spans
    assert chat.type == SpanType.CHAT
    assert chat.tokens.input_tokens == 10
    assert chat.tokens.output_tokens == 5
    assert chat.finish_reason == "stop"
    assert tool.tool_name == "search_db"
    assert tool.tool_args == {"query": "hello"}


def test_rollups_accumulate(repo):
    from wesh_eval.capture.inline import trace
    from wesh_eval.models import TokenUsage

    with trace("agent", repo=repo) as t:
        with t.chat(model="gpt-4o") as s:
            s.span.tokens = TokenUsage(input_tokens=100, output_tokens=50)
            s.span.cost_usd = 0.01
        trace_id = t.id

    stored = repo.get_trace(trace_id)
    assert stored.total_tokens == 150
    assert stored.total_cost_usd == pytest.approx(0.01)
    assert stored.span_count == 1


def test_error_in_span_marks_error_status(repo):
    from wesh_eval.capture.inline import trace

    with pytest.raises(RuntimeError):
        with trace("agent", repo=repo) as t:
            trace_id = t.id
            with t.tool("boom"):
                raise RuntimeError("kaboom")

    spans = repo.get_spans(trace_id)
    assert spans[0].status == SpanStatus.ERROR
    assert spans[0].error["type"] == "RuntimeError"
    assert repo.get_trace(trace_id).status == TraceStatus.ERROR
