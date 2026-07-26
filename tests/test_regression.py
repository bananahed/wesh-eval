"""Phase F tests — regression detector + CLI."""

from __future__ import annotations

import json

import pytest

from wesh_eval.models import (
    ContractResult,
    LedgerFinding,
    Span,
    SpanType,
    Trace,
    TraceStatus,
)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    from wesh_eval.storage.sqlite import SQLiteRepository
    from wesh_eval import config as cfgmod

    monkeypatch.chdir(tmp_path)
    cfgmod.reset_config()
    r = SQLiteRepository(path=str(tmp_path / "reg.db"))
    yield r
    r.close()
    cfgmod.reset_config()


def _seed_trace(repo, tid, *, cost, tokens, duration, contracts, spans_spec, findings=None):
    t = Trace(id=tid, agent_id="a", source="inline", total_cost_usd=cost,
              total_tokens=tokens, total_duration_ms=duration)
    repo.insert_trace(t)
    repo.finalize_trace(
        tid, status=TraceStatus.OK, output=None, total_duration_ms=duration,
        ended_at=t.created_at,
    )
    for i, (name, tool) in enumerate(spans_spec):
        repo.insert_span(
            Span(trace_id=tid, name=name, type=SpanType.EXECUTE_TOOL, tool_name=tool, sequence=i)
        )
    repo.save_contract_results(tid, contracts)
    if findings:
        repo.save_ledger_findings(tid, findings)


class TestRegression:
    def test_new_failure_detected(self, repo):
        from wesh_eval.regression.detector import detect_regression

        _seed_trace(
            repo, "base", cost=0.01, tokens=100, duration=1000,
            contracts=[ContractResult(contract_name="c1", passed=True)],
            spans_spec=[("search", "search")],
        )
        _seed_trace(
            repo, "cur", cost=0.02, tokens=150, duration=1500,
            contracts=[ContractResult(contract_name="c1", passed=False, failure_reason="broke")],
            spans_spec=[("search", "search")],
        )
        report = detect_regression("cur", "base", repo=repo)
        assert len(report.new_contract_failures) == 1
        assert report.cost_delta_usd == pytest.approx(0.01)
        assert report.token_delta == 50
        assert report.duration_delta_ms == pytest.approx(500)

    def test_fixed_detected(self, repo):
        from wesh_eval.regression.detector import detect_regression

        _seed_trace(
            repo, "base", cost=0, tokens=0, duration=0,
            contracts=[ContractResult(contract_name="c1", passed=False)],
            spans_spec=[],
        )
        _seed_trace(
            repo, "cur", cost=0, tokens=0, duration=0,
            contracts=[ContractResult(contract_name="c1", passed=True)],
            spans_spec=[],
        )
        report = detect_regression("cur", "base", repo=repo)
        assert "c1" in report.fixed
        assert not report.new_contract_failures

    def test_span_diff(self, repo):
        from wesh_eval.regression.detector import detect_regression

        _seed_trace(
            repo, "base", cost=0, tokens=0, duration=0, contracts=[],
            spans_spec=[("a", "search"), ("b", "respond")],
        )
        _seed_trace(
            repo, "cur", cost=0, tokens=0, duration=0, contracts=[],
            spans_spec=[("a", "search"), ("b", "delete"), ("c", "extra")],
        )
        report = detect_regression("cur", "base", repo=repo)
        # position 1 changed respond->delete, position 2 added extra
        changes = {d["change"] for d in report.span_diff}
        assert "changed" in changes
        assert "added" in changes

    def test_new_findings(self, repo):
        from wesh_eval.regression.detector import detect_regression

        _seed_trace(
            repo, "base", cost=0, tokens=0, duration=0, contracts=[], spans_spec=[],
        )
        _seed_trace(
            repo, "cur", cost=0, tokens=0, duration=0, contracts=[], spans_spec=[],
            findings=[LedgerFinding(kind="efficiency:redundant_tool_call", detail={"tool": "x"})],
        )
        report = detect_regression("cur", "base", repo=repo)
        assert len(report.new_findings) == 1


class TestCLI:
    def test_check_exits_nonzero_on_violation(self, repo, monkeypatch):
        from wesh_eval import cli
        from wesh_eval import storage

        # patch get_repository so the CLI uses our temp repo
        monkeypatch.setattr(storage, "get_repository", lambda config=None: repo)
        monkeypatch.setattr("wesh_eval.contracts.runner.get_repository", lambda config=None: repo)

        t = Trace(id="t-cli", agent_id="a", source="inline")
        repo.insert_trace(t)
        repo.insert_span(
            Span(trace_id="t-cli", name="delete_record", type=SpanType.EXECUTE_TOOL,
                 tool_name="delete_record", sequence=0)
        )

        cfile = "c.yaml"
        import pathlib
        pathlib.Path(cfile).write_text(
            "contracts:\n  - name: no-del\n    type: tool_absence\n    forbidden: [delete_record]\n"
        )
        rc = cli.main(["check", "t-cli", "-c", cfile])
        assert rc == 1

    def test_migrate_reports_version(self, repo, monkeypatch, tmp_path):
        from wesh_eval import cli
        from wesh_eval import config as cfgmod

        cfg = cfgmod.get_config()
        cfg.storage.sqlite_path = str(tmp_path / "reg.db")
        rc = cli.main(["migrate"])
        assert rc == 0

    def test_parser_requires_command(self):
        from wesh_eval import cli

        with pytest.raises(SystemExit):
            cli.main([])
