"""Phase E tests — live model function (Surface 3): pricing, dispatch, capture.

Provider SDK calls are exercised live by the user; here we test the normalization,
pricing, dispatch, and trace-span emission with fake clients/adapters.
"""

from __future__ import annotations

import pytest

from wesh_eval.models import SpanType, TokenUsage


class TestPricing:
    def test_compute_cost_known_model(self):
        from wesh_eval.model.pricing import compute_cost

        cost = compute_cost(
            TokenUsage(input_tokens=1000, output_tokens=1000),
            provider="openai",
            model="gpt-4o",
        )
        # 1*0.0025 + 1*0.010
        assert cost == pytest.approx(0.0125)

    def test_compute_cost_unknown_model_returns_none(self):
        from wesh_eval.model.pricing import compute_cost

        assert (
            compute_cost(
                TokenUsage(input_tokens=10, output_tokens=10),
                provider="openai",
                model="nonexistent-model",
            )
            is None
        )

    def test_compute_cost_no_tokens(self):
        from wesh_eval.model.pricing import compute_cost

        assert compute_cost(None, provider="openai", model="gpt-4o") is None

    def test_is_known_model(self):
        from wesh_eval.model.pricing import is_known_model

        assert is_known_model("anthropic", "claude-sonnet-4")
        assert not is_known_model("anthropic", "nope")


class _FakeAdapter:
    name = "fake"

    def __init__(self, response):
        self._response = response

    def call(self, req):
        return self._response


class TestModelCall:
    def test_call_dispatches_to_registered_provider(self):
        from wesh_eval import model
        from wesh_eval.model.base import ModelResponse

        resp = ModelResponse(
            text="hello",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=5, output_tokens=3),
            model="fake-1",
            provider="fake",
        )
        model.register_provider("fake", lambda: _FakeAdapter(resp))
        out = model.call(provider="fake", model="fake-1", messages=[{"role": "user", "content": "hi"}])
        assert out.text == "hello"
        assert out.usage.total == 8

    def test_call_emits_chat_span_on_trace(self, tmp_path, monkeypatch):
        from wesh_eval import model
        from wesh_eval import config as cfgmod
        from wesh_eval.capture.inline import trace
        from wesh_eval.model.base import ModelResponse
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        repo = SQLiteRepository(path=str(tmp_path / "m.db"))

        resp = ModelResponse(
            text="answer",
            finish_reason="stop",
            usage=TokenUsage(input_tokens=10, output_tokens=20),
            cost_usd=0.001,
            model="fake-1",
            provider="fake",
            latency_ms=42.0,
        )
        model.register_provider("fake", lambda: _FakeAdapter(resp))

        with trace("agent", repo=repo) as t:
            model.call(
                provider="fake",
                model="fake-1",
                messages=[{"role": "user", "content": "q"}],
                trace=t,
            )
            tid = t.id

        spans = repo.get_spans(tid)
        assert len(spans) == 1
        span = spans[0]
        assert span.type == SpanType.CHAT
        assert span.tokens.input_tokens == 10
        assert span.cost_usd == pytest.approx(0.001)
        assert span.finish_reason == "stop"
        repo.close()
        cfgmod.reset_config()

    def test_call_error_records_error_span(self, tmp_path, monkeypatch):
        from wesh_eval import model
        from wesh_eval import config as cfgmod
        from wesh_eval.capture.inline import trace
        from wesh_eval.models import SpanStatus
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        repo = SQLiteRepository(path=str(tmp_path / "m2.db"))

        class _Boom:
            name = "boom"

            def call(self, req):
                raise RuntimeError("api down")

        model.register_provider("boom", lambda: _Boom())

        with pytest.raises(RuntimeError):
            with trace("agent", repo=repo) as t:
                tid = t.id
                model.call(
                    provider="boom",
                    model="x",
                    messages=[{"role": "user", "content": "q"}],
                    trace=t,
                )

        spans = repo.get_spans(tid)
        assert spans[0].status == SpanStatus.ERROR
        repo.close()
        cfgmod.reset_config()


class TestProviderAdapters:
    def test_openai_missing_extra_raises_clear_error(self, monkeypatch):
        import builtins
        from wesh_eval.model.base import MissingExtraError

        real_import = builtins.__import__

        def fake_import(name, *a, **k):
            if name == "openai":
                raise ImportError("no openai")
            return real_import(name, *a, **k)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        from wesh_eval.model.openai import OpenAIAdapter

        with pytest.raises(MissingExtraError):
            OpenAIAdapter()

    def test_openai_adapter_with_fake_client(self):
        from wesh_eval.model.base import ModelRequest
        from wesh_eval.model.openai import OpenAIAdapter

        class _Resp:
            def model_dump(self):
                return {
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "hi"},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }

        class _Completions:
            def create(self, **kw):
                return _Resp()

        class _Chat:
            completions = _Completions()

        class _Client:
            chat = _Chat()

        adapter = OpenAIAdapter(client=_Client())
        out = adapter.call(
            ModelRequest(provider="openai", model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
        )
        assert out.text == "hi"
        assert out.usage.input_tokens == 10
        assert out.cost_usd == pytest.approx(10 / 1000 * 0.0025 + 5 / 1000 * 0.010)

    def test_anthropic_adapter_with_fake_client(self):
        from wesh_eval.model.anthropic import AnthropicAdapter
        from wesh_eval.model.base import ModelRequest

        class _Resp:
            def model_dump(self):
                return {
                    "model": "claude-sonnet-4",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "hello"}],
                    "usage": {"input_tokens": 8, "output_tokens": 4},
                }

        class _Messages:
            def create(self, **kw):
                return _Resp()

        class _Client:
            messages = _Messages()

        adapter = AnthropicAdapter(client=_Client())
        out = adapter.call(
            ModelRequest(
                provider="anthropic",
                model="claude-sonnet-4",
                messages=[{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}],
            )
        )
        assert out.text == "hello"
        assert out.finish_reason == "end_turn"
        assert out.usage.input_tokens == 8

    def test_bedrock_adapter_with_fake_client(self):
        from wesh_eval.model.bedrock import BedrockAdapter
        from wesh_eval.model.base import ModelRequest

        class _Client:
            def converse(self, **kw):
                return {
                    "output": {"message": {"content": [{"text": "yo"}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 12, "outputTokens": 6},
                }

        adapter = BedrockAdapter(client=_Client())
        out = adapter.call(
            ModelRequest(
                provider="bedrock",
                model="anthropic.claude-sonnet-4",
                messages=[{"role": "user", "content": "hi"}],
            )
        )
        assert out.text == "yo"
        assert out.usage.input_tokens == 12
