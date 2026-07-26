"""AgentOps analytics — attribution, cache economics, waste hints (spec 05).

The point of this layer is that a finding list becomes a *ranked* work queue, so
these tests care about two things above all: that the weight attached to a finding
is the resources it actually accounts for, and that no number here is invented
where the data can't support one.
"""

from __future__ import annotations

import pytest

from wesh_eval.models import (
    ContractResult,
    FindingImpact,
    LedgerFinding,
    Span,
    SpanType,
    TokenUsage,
    Trace,
    TraceStatus,
)


def _span(span_id, seq=0, **kw):
    kw.setdefault("name", "chat")
    kw.setdefault("type", SpanType.CHAT)
    return Span(id=span_id, trace_id="T1", sequence=seq, **kw)


class TestAttribution:
    """spec 05 §2.2 — what would fixing this have returned on this run?"""

    def test_waste_kinds_take_their_span_s_resources(self):
        from wesh_eval.ledger.impact import attribute

        spans = [
            _span("S1", 0, type=SpanType.EXECUTE_TOOL, tool_name="x",
                  cost_usd=0.004, duration_ms=250.0,
                  tokens=TokenUsage(input_tokens=80, output_tokens=20)),
        ]
        findings = [
            LedgerFinding(kind="efficiency:redundant_tool_call", span_id="S1"),
        ]
        attribute(findings, spans)
        impact = findings[0].impact
        assert impact.cost_usd == pytest.approx(0.004)
        assert impact.duration_ms == pytest.approx(250.0)
        assert impact.tokens == 100

    @pytest.mark.parametrize(
        "kind",
        [
            "efficiency:redundant_tool_call",
            "efficiency:repeated_query",
            "unused_retrieval",
            "dangling_tool",
            "error_no_recovery",
        ],
    )
    def test_every_span_cost_kind_is_priced(self, kind):
        from wesh_eval.ledger.impact import attribute

        spans = [_span("S1", cost_usd=0.01, duration_ms=100.0)]
        findings = [LedgerFinding(kind=kind, span_id="S1")]
        attribute(findings, spans)
        assert findings[0].impact.cost_usd == pytest.approx(0.01)

    def test_correctness_findings_are_never_priced(self):
        """Pricing a correctness bug would rank real defects against rounding
        error — they carry severity instead (spec 05 §1.3)."""
        from wesh_eval.ledger.impact import attribute

        spans = [_span("S1", cost_usd=5.0, duration_ms=900.0)]
        findings = [
            LedgerFinding(kind="invariant_violation", span_id="S1", severity="error"),
            LedgerFinding(kind="fabricated_value", span_id="S1"),
            LedgerFinding(kind="nli_unsupported", span_id="S1"),
            LedgerFinding(kind="harness:duplicate_messages", span_id="S1"),
        ]
        attribute(findings, spans)
        assert all(f.impact is None for f in findings)

    def test_excess_steps_prices_only_the_overrun(self):
        from wesh_eval.ledger.impact import attribute

        spans = [_span(f"S{i}", i, cost_usd=1.0, duration_ms=10.0) for i in range(5)]
        findings = [
            LedgerFinding(
                kind="efficiency:excess_steps",
                detail={"span_count": 5, "threshold": 3},
            )
        ]
        attribute(findings, spans)
        # spans 3 and 4 are the overrun; 0-2 were within budget
        assert findings[0].impact.cost_usd == pytest.approx(2.0)
        assert findings[0].impact.duration_ms == pytest.approx(20.0)

    def test_excess_steps_threshold_comes_from_the_finding(self):
        """Attribution reads the threshold detection recorded, so the two cannot
        drift apart if the default changes."""
        from wesh_eval.ledger.impact import attribute

        spans = [_span(f"S{i}", i, cost_usd=1.0) for i in range(5)]
        findings = [LedgerFinding(kind="efficiency:excess_steps", detail={})]
        attribute(findings, spans)
        assert findings[0].impact is None  # no threshold recorded -> no guess

    def test_oversized_context_prices_only_the_excess_tokens(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.ledger.impact import attribute

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        span = _span(
            "S1",
            model="gpt-4o",
            provider="openai",
            tokens=TokenUsage(input_tokens=100_000, output_tokens=10),
        )
        findings = [
            LedgerFinding(
                kind="harness:oversized_context",
                span_id="S1",
                detail={"input_tokens": 100_000, "window": 100_000, "fraction": 0.9},
            )
        ]
        attribute(findings, [span])
        impact = findings[0].impact
        assert impact.tokens == 10_000  # 100k sent, 90k allowed
        assert impact.cost_usd == pytest.approx(10_000 / 1000 * 0.0025)
        assert impact.duration_ms is None  # trimming a prompt saves tokens, not a step
        cfgmod.reset_config()

    def test_no_excess_means_no_impact(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.ledger.impact import attribute

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        span = _span("S1", model="gpt-4o", provider="openai",
                     tokens=TokenUsage(input_tokens=1000, output_tokens=10))
        findings = [
            LedgerFinding(kind="harness:oversized_context", span_id="S1",
                          detail={"window": 100_000, "fraction": 0.9})
        ]
        attribute(findings, [span])
        assert findings[0].impact is None
        cfgmod.reset_config()

    def test_runs_as_part_of_the_ledger(self, tmp_path, monkeypatch):
        """Findings must arrive at storage already weighted — the aggregate sums a
        stored column, so anything unweighted at write time is invisible forever."""
        from wesh_eval import config as cfgmod
        from wesh_eval.ledger import run_ledger

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        trace = Trace(id="T1", agent_id="a", source="inline")
        spans = [
            Span(id="S1", trace_id="T1", name="t", type=SpanType.EXECUTE_TOOL,
                 sequence=0, tool_name="x", tool_args={"q": 1},
                 tool_result={"v": 1}, cost_usd=0.01, duration_ms=50.0),
            Span(id="S2", trace_id="T1", name="t", type=SpanType.EXECUTE_TOOL,
                 sequence=1, tool_name="x", tool_args={"q": 1},
                 tool_result={"v": 1}, cost_usd=0.02, duration_ms=70.0),
        ]
        findings, _ = run_ledger(trace, spans)
        dupes = [f for f in findings if f.kind == "efficiency:redundant_tool_call"]
        assert dupes and dupes[0].impact.cost_usd == pytest.approx(0.02)
        cfgmod.reset_config()


class TestCacheAwarePricing:
    """spec 05 §4.2 — cache tokens are real money in both directions."""

    def test_cache_read_billed_at_its_own_rate(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.model.pricing import compute_cost

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cost = compute_cost(
            TokenUsage(input_tokens=1000, output_tokens=0, cache_read_tokens=10_000),
            provider="anthropic",
            model="claude-sonnet-4",
        )
        # 1k at 0.003 + 10k at 0.0003 — cache reads are cheap, not free
        assert cost == pytest.approx(0.003 + 0.003)
        cfgmod.reset_config()

    def test_cache_write_surcharge_counted(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.model.pricing import compute_cost

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cost = compute_cost(
            TokenUsage(input_tokens=0, output_tokens=0, cache_write_tokens=1000),
            provider="anthropic",
            model="claude-sonnet-4",
        )
        assert cost == pytest.approx(0.00375)
        cfgmod.reset_config()

    def test_missing_cache_rate_falls_back_to_full_input_rate(self, tmp_path, monkeypatch):
        """D21: an undeclared rate must never make cache tokens look free."""
        from wesh_eval import config as cfgmod
        from wesh_eval.model.pricing import cache_rates_known, compute_cost

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        assert cache_rates_known("openai", "gpt-4-turbo") is False
        cost = compute_cost(
            TokenUsage(input_tokens=0, output_tokens=0, cache_read_tokens=1000),
            provider="openai",
            model="gpt-4-turbo",
        )
        assert cost == pytest.approx(0.010)  # the full input rate, not 0
        cfgmod.reset_config()

    def test_unknown_model_still_returns_none(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.model.pricing import compute_cost

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        assert compute_cost(TokenUsage(input_tokens=1), model="not-a-model") is None
        cfgmod.reset_config()


class TestUncachedInputNormalization:
    """D20 — input_tokens means uncached input on every provider."""

    def test_openai_cached_tokens_are_removed_from_input(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod, model
        from wesh_eval.model.base import ModelRequest

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()

        class _Resp:
            def model_dump(self):
                return {
                    "model": "gpt-4o",
                    "choices": [{"finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "hi"}}],
                    "usage": {
                        "prompt_tokens": 1000,       # OpenAI: INCLUDES the cached ones
                        "completion_tokens": 10,
                        "prompt_tokens_details": {"cached_tokens": 800},
                    },
                }

        class _Client:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        return _Resp()

        from wesh_eval.model.openai import OpenAIAdapter

        provider = OpenAIAdapter.__new__(OpenAIAdapter)
        provider._client = _Client()
        resp = provider.call(ModelRequest(provider="openai", model="gpt-4o",
                                          messages=[{"role": "user", "content": "hi"}]))
        assert resp.usage.input_tokens == 200      # 1000 total - 800 cached
        assert resp.usage.cache_read_tokens == 800
        # prompt size reconstructs exactly, with no double count
        assert resp.usage.input_tokens + resp.usage.cache_read_tokens == 1000
        cfgmod.reset_config()

    def test_inline_record_applies_the_same_correction(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.capture.inline import _extract_response

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        span = Span(trace_id="T", name="chat", type=SpanType.CHAT)
        _extract_response(span, {
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 400},
            }
        })
        assert span.tokens.input_tokens == 100
        assert span.tokens.cache_read_tokens == 400
        cfgmod.reset_config()

    def test_anthropic_shape_is_left_alone(self, tmp_path, monkeypatch):
        """Anthropic already reports cache reads separately — correcting it too
        would subtract the same tokens twice."""
        from wesh_eval import config as cfgmod
        from wesh_eval.capture.inline import _extract_response

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        span = Span(trace_id="T", name="chat", type=SpanType.CHAT)
        _extract_response(span, {
            "usage": {
                "input_tokens": 100,
                "output_tokens": 5,
                "cache_read_input_tokens": 400,
            }
        })
        assert span.tokens.input_tokens == 100
        assert span.tokens.cache_read_tokens == 400
        cfgmod.reset_config()


class TestWasteAnalyzer:
    @pytest.fixture
    def repo(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        r = SQLiteRepository(path=str(tmp_path / "an.db"))
        yield r
        r.close()
        cfgmod.reset_config()

    @staticmethod
    def _seed(repo, system="be terse", cache_read=0, calls=3):
        t = Trace(id="T1", agent_id="a", source="inline")
        repo.insert_trace(t)
        for i in range(calls):
            repo.insert_span(Span(
                id=f"S{i}", trace_id="T1", name="chat", type=SpanType.CHAT, sequence=i,
                model="claude-sonnet-4", provider="anthropic", cost_usd=0.01,
                system_instructions=system,
                tokens=TokenUsage(input_tokens=1000 * (i + 1), output_tokens=10,
                                  cache_read_tokens=cache_read or None),
            ))
        return t

    def test_cache_report_reports_hit_rate_and_savings(self, repo):
        from wesh_eval.analytics import cache_report

        self._seed(repo, cache_read=3000, calls=1)
        report = cache_report(agent_id="a", repo=repo)
        line = report.models[0]
        assert line.prompt_tokens == 4000  # 1000 uncached + 3000 cached
        assert line.hit_rate == pytest.approx(0.75)
        # saved = 3k tokens x (0.003 - 0.0003) per 1k
        assert line.savings_usd == pytest.approx(3 * 0.0027)
        assert report.hit_rate == pytest.approx(0.75)

    def test_zero_hit_rate_is_flagged(self, repo):
        from wesh_eval.analytics import cache_report

        self._seed(repo, calls=2)
        line = cache_report(agent_id="a", repo=repo).models[0]
        assert line.hit_rate == 0.0
        assert line.note == "no prompt caching in effect"

    def test_savings_unknown_when_the_table_has_no_cache_rates(self, repo):
        from wesh_eval.analytics import cache_report

        t = Trace(id="T2", agent_id="b", source="inline")
        repo.insert_trace(t)
        repo.insert_span(Span(
            trace_id="T2", name="chat", type=SpanType.CHAT,
            model="gpt-4-turbo", provider="openai",
            tokens=TokenUsage(input_tokens=100, output_tokens=1, cache_read_tokens=900),
        ))
        line = cache_report(agent_id="b", repo=repo).models[0]
        assert line.rates_known is False
        assert line.savings_usd is None  # unknown, not a confident zero
        assert "no cache rates" in line.note

    def test_uncached_repeats_finds_the_actionable_case(self, repo):
        from wesh_eval.analytics import uncached_repeats

        self._seed(repo, system="a stable system prefix", calls=3)
        repeats = uncached_repeats(agent_id="a", repo=repo)
        assert len(repeats) == 1
        assert repeats[0].spans == 3
        assert repeats[0].traces == 1
        assert repeats[0].preview.startswith("a stable system prefix")

    def test_uncached_repeats_ignores_prompts_that_do_hit_cache(self, repo):
        from wesh_eval.analytics import uncached_repeats

        self._seed(repo, cache_read=500, calls=3)
        assert uncached_repeats(agent_id="a", repo=repo) == []

    def test_uncached_repeats_ignores_one_offs(self, repo):
        from wesh_eval.analytics import uncached_repeats

        self._seed(repo, calls=1)
        assert uncached_repeats(agent_id="a", repo=repo) == []

    def test_context_growth(self, repo):
        from wesh_eval.analytics import context_growth

        self._seed(repo, calls=3)
        growth = context_growth("T1", repo=repo)
        assert [s.input_tokens for s in growth.steps] == [1000, 2000, 3000]
        assert growth.growth_ratio == pytest.approx(3.0)

    def test_context_growth_needs_two_steps_for_a_ratio(self, repo):
        from wesh_eval.analytics import context_growth

        self._seed(repo, calls=1)
        assert context_growth("T1", repo=repo).growth_ratio is None

    def test_empty_store_is_not_an_error(self, repo):
        from wesh_eval.analytics import cache_report, context_growth, uncached_repeats

        report = cache_report(repo=repo)
        assert report.models == []
        assert report.hit_rate is None
        assert report.savings_usd == 0.0
        assert uncached_repeats(repo=repo) == []
        assert context_growth("nope", repo=repo).steps == []


class TestStatsCLI:
    def test_stats_renders_the_ranked_table(self, tmp_path, monkeypatch, capsys):
        from wesh_eval import cli, config as cfgmod, storage
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        repo = SQLiteRepository(path=str(tmp_path / "cli.db"))
        monkeypatch.setattr(storage, "get_repository", lambda config=None: repo)

        t = Trace(id="T1", agent_id="a", source="inline")
        repo.insert_trace(t)
        repo.finalize_trace(
            t.id, status=TraceStatus.OK, output=None,
            total_duration_ms=10.0, ended_at=t.created_at,
        )
        repo.save_ledger_findings(t.id, [
            LedgerFinding(kind="efficiency:redundant_tool_call",
                          impact=FindingImpact(cost_usd=0.25, duration_ms=400.0)),
        ])
        repo.save_contract_results(
            t.id, [ContractResult(contract_name="cited-source", passed=False)]
        )

        rc = cli.main(["stats", "--agent", "a"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "efficiency:redundant_tool_call" in out
        assert "0.2500" in out           # ranked by recoverable cost
        assert "cited-source" in out     # failing contract surfaced
        repo.close()
        cfgmod.reset_config()

    def test_stats_rejects_a_bad_since(self, tmp_path, monkeypatch, capsys):
        from wesh_eval import cli, config as cfgmod

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        assert cli.main(["stats", "--since", "last tuesday"]) == 2
        assert "ISO-8601" in capsys.readouterr().err
        cfgmod.reset_config()

    def test_stats_on_an_empty_store(self, tmp_path, monkeypatch, capsys):
        from wesh_eval import cli, config as cfgmod, storage

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        storage.reset_repository()
        cfg = cfgmod.get_config()
        cfg.storage.sqlite_path = str(tmp_path / "empty.db")
        assert cli.main(["stats"]) == 0
        assert "no traces in range" in capsys.readouterr().out
        storage.reset_repository()
        cfgmod.reset_config()
