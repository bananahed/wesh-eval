"""Tests for v1 completeness fixes: ingest cost computation + content offload."""

from __future__ import annotations

import json

import pytest

from wesh_eval.models import Span, SpanType, TokenUsage, Trace, TraceStatus


class TestIngestCost:
    @pytest.fixture
    def repo(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository
        from wesh_eval import config as cfgmod

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        r = SQLiteRepository(path=str(tmp_path / "cost.db"))
        yield r
        r.close()
        cfgmod.reset_config()

    def test_cost_computed_on_ingest_for_known_model(self, repo):
        from wesh_eval.ingest import ingest

        payload = {
            "spans": [
                {
                    "name": "chat",
                    "trace_id": "C1",
                    "span_id": "s1",
                    "attributes": {
                        "gen_ai.request.model": "gpt-4o",
                        "gen_ai.provider.name": "openai",
                        "gen_ai.usage.input_tokens": 1000,
                        "gen_ai.usage.output_tokens": 1000,
                    },
                }
            ]
        }
        ingest(payload, repo=repo)
        trace = repo.get_trace("C1")
        # OTel carries no cost; we compute it: 1*0.0025 + 1*0.010 = 0.0125
        assert trace.total_cost_usd == pytest.approx(0.0125)
        span = repo.get_spans("C1")[0]
        assert span.cost_usd == pytest.approx(0.0125)

    def test_unknown_model_emits_warning_and_null_cost(self, repo):
        from wesh_eval.ingest import ingest

        payload = {
            "spans": [
                {
                    "name": "chat",
                    "trace_id": "C2",
                    "span_id": "s1",
                    "attributes": {
                        "gen_ai.request.model": "made-up-model-x",
                        "gen_ai.usage.input_tokens": 10,
                        "gen_ai.usage.output_tokens": 10,
                    },
                }
            ]
        }
        ingest(payload, repo=repo)
        trace = repo.get_trace("C2")
        assert trace.total_cost_usd == 0.0
        findings = repo.get_ledger_findings("C2")
        assert any(f.kind == "cost:unknown_model" for f in findings)

    def test_trace_duration_derived_from_spans(self, repo):
        from wesh_eval.ingest import ingest

        payload = {
            "spans": [
                {
                    "name": "chat",
                    "trace_id": "C3",
                    "span_id": "s1",
                    "start_time": "2026-01-01T00:00:00Z",
                    "end_time": "2026-01-01T00:00:04Z",
                    "attributes": {"gen_ai.request.model": "gpt-4o"},
                }
            ]
        }
        ingest(payload, repo=repo)
        trace = repo.get_trace("C3")
        assert trace.total_duration_ms == pytest.approx(4000.0)


class TestContentOffload:
    def test_offload_writes_file_and_reads_back(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        repo = SQLiteRepository(
            path=str(tmp_path / "off.db"),
            content_offload=True,
            offload_dir=str(tmp_path / "traces"),
        )
        t = Trace(id="T1", agent_id="a", source="inline")
        repo.insert_trace(t)
        span = Span(
            id="S1",
            trace_id="T1",
            name="chat",
            type=SpanType.CHAT,
            input_messages=[{"role": "user", "content": "secret payload"}],
            system_instructions="be nice",
        )
        repo.insert_span(span)

        # a JSON file exists on disk
        offload_file = tmp_path / "traces" / "T1" / "S1.json"
        assert offload_file.exists()
        on_disk = json.loads(offload_file.read_text())
        assert on_disk["system_instructions"] == "be nice"

        # the DB holds only a pointer, not the payload
        row = repo._conn.execute(
            "SELECT offload_path, system_instructions FROM span_content WHERE span_id='S1'"
        ).fetchone()
        assert row["offload_path"] == str(offload_file)
        assert row["system_instructions"] is None  # payload is on disk, not inline
        # the message index keeps structure only — no payload copy in the DB
        msg = repo._conn.execute(
            "SELECT role, text, message FROM span_messages WHERE span_id='S1'"
        ).fetchone()
        assert msg["role"] == "user"
        assert msg["text"] is None
        assert msg["message"] is None
        dumped = repo._conn.execute(
            "SELECT group_concat(text) FROM span_messages"
        ).fetchone()[0]
        assert dumped is None  # nothing anywhere in the index leaks the payload

        # reading the span resolves the pointer transparently
        got = repo.get_spans("T1")[0]
        assert got.input_messages == [{"role": "user", "content": "secret payload"}]
        assert got.system_instructions == "be nice"
        repo.close()

    def test_offload_disabled_stores_inline(self, tmp_path, monkeypatch):
        from wesh_eval.storage.sqlite import SQLiteRepository

        monkeypatch.chdir(tmp_path)
        repo = SQLiteRepository(path=str(tmp_path / "no_off.db"))
        t = Trace(id="T2", agent_id="a", source="inline")
        repo.insert_trace(t)
        span = Span(
            id="S1", trace_id="T2", name="chat", type=SpanType.CHAT,
            system_instructions="inline content",
        )
        repo.insert_span(span)
        raw = repo._conn.execute(
            "SELECT system_instructions FROM span_content WHERE span_id='S1'"
        ).fetchone()
        assert raw["system_instructions"] == "inline content"
        assert not (tmp_path / "traces").exists()
        repo.close()

    def test_factory_wires_offload_from_config(self, tmp_path, monkeypatch):
        from wesh_eval import config as cfgmod
        from wesh_eval.storage import get_repository

        monkeypatch.chdir(tmp_path)
        cfgmod.reset_config()
        cfg = cfgmod.get_config()
        cfg.storage.sqlite_path = str(tmp_path / "cfg.db")
        cfg.storage.content_offload = True
        repo = get_repository(cfg)
        assert repo.content_offload is True
        repo.close()
        cfgmod.reset_config()
